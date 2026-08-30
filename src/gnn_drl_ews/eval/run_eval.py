"""Eval harness — runs a checkpoint (or an injected policy) on a window set.

Per AUTORESEARCH.md §1.4: this is the contract the autoresearch loop reads.
It is also what the paper sweeps use for tables. The top-level schema keys
(`primary`, `per_seed`, `mean`, `pooled_std`, `guardrail_return_ratio`,
`n_windows`, `n_seeds`, `n_rollouts_per_window`) are stable; reward-v2
(REWARD_V2_DESIGN.md §5) extends the metric set and adds `per_window`,
`per_episode` and `n_valid`.

Each call evaluates ONE policy over the windows in a CSV
(`data/eval/test.csv` by default — the reward-v2 TEST split from
scripts/build_split.py; cols: start_iso, peak_cm, bin[, event_peak_iso]),
with K env-stochasticity seeds and N rollouts per (window, seed). The env
is deterministic in named_event mode, so the defaults are K=1, N=1 — the
parameters are kept for API continuity. The legacy 20-window
`data/eval/lido_holdout.csv` stays on disk; pass it explicitly.

Per-episode metrics (all derived from `info["reward_components"]`; P =
`env.total_population`):

    return                  Σ_t r_t
    harm_ph                 Σ_t harm_t        harm_t = unsafe_pop_t / P   (population-hours exposed, normalised)
    displaced_ph            Σ_t displaced_t   displaced_t = evacuated_pop_t / P
    peak_unsafe             max_t harm_t
    harm_person_hours       harm_ph × P       (absolute person-hours of modeled exposure)
    displaced_person_hours  displaced_ph × P  (absolute person-hours displaced)
    peak_unsafe_pop         peak_unsafe × P   (absolute persons exposed at the worst hour)
    success                 1.0 iff harm_ph == 0 (zero modeled exposure at ANY hour)
    success_rate            alias of `success` (legacy key read by older scripts)
    success_final_step      1.0 iff unsafe_pop == 0 at the last step (the v1 definition, kept for continuity)
    plan_compliance         eval.plan_compliance.compliance on the trajectory (threshold-based
                            obligation detection when the installed `compliance` accepts
                            `trigger="threshold"`; mask-transition detection otherwise)
    mandates_auto           number of mandate effects the env auto-applied (plan.mandate_mode:
                            enforced), summed over the episode from `info["mandates_auto"]`;
                            None when the env does not report it
    first_flood_step        first step index t with harm_t > 0 (None if never)
    first_evac_step         first step index whose action is assisted_/full_evacuation (None if never)
    evac_lead_h             first_flood_step − first_evac_step when both exist (None otherwise)
    n_act_<action_id>       count of each action over the episode (flattened `action_counts`)
    resources_left          state["resources"] at episode end

Step index t counts actions 0..T-1; harm_t / displaced_t are the values
reported by the env AFTER action t is applied and the hazard advanced.
Each trajectory entry records the mask, the action AND the scalar
`forecast_tide` (plus `t`) of the state the agent acted on, so
plan_compliance can detect obligations from the plan thresholds.

Defensive on the env version: if `reward_components` lacks "harm" (v1 env),
harm_t = unsafe_pop / P where unsafe_pop = -safety, and P =
`env.total_population` if present else the sum of the residential
population column; displaced_t likewise falls back to the graph's
`evacuated` × `population` columns.

Checkpoint loading is STRICT by default (`strict=True`): a checkpoint path
that is missing, empty, a `.stub`, or fails to load raises — a sweep must
never report a random policy as PPO. `checkpoint_path=None` (and
`policy_fn=None`) is the explicit stub mode: random-masked with a one-shot
warning. `strict=False` restores the legacy silent fallback.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch

from ..config import load_config
from ..env import EWSEnv
from ..graph.schema import feature_index


REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_HOLDOUT_CSV = REPO_ROOT / "data" / "eval" / "test.csv"
LEGACY_HOLDOUT_CSV = REPO_ROOT / "data" / "eval" / "lido_holdout.csv"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "lido_eval_holdout.yaml"
DEFAULT_K_SEEDS = 1
DEFAULT_N_ROLLOUTS = 1

EVAC_ACTION_IDS: frozenset[str] = frozenset({"assisted_evacuation", "full_evacuation"})

# Metrics that are always present (before the per-plan action counts).
BASE_METRIC_KEYS: tuple[str, ...] = (
    "plan_compliance",
    "return",
    "success_rate",
    "success",
    "success_final_step",
    "harm_ph",
    "displaced_ph",
    "peak_unsafe",
    "harm_person_hours",
    "displaced_person_hours",
    "peak_unsafe_pop",
    "mandates_auto",
    "first_flood_step",
    "first_evac_step",
    "evac_lead_h",
    "resources_left",
)

# Absolute (person-hour / persons) metrics and the normalised metric each is
# derived from: absolute = normalised × P (P = env.total_population).
ABSOLUTE_METRICS: dict[str, str] = {
    "harm_person_hours": "harm_ph",
    "displaced_person_hours": "displaced_ph",
    "peak_unsafe_pop": "peak_unsafe",
}


class CheckpointLoadError(RuntimeError):
    """A checkpoint was requested but could not be loaded (strict mode)."""


PolicyFn = Callable[[Any, dict, "torch.Tensor", np.random.Generator], int]


def metric_keys_for_plan(plan) -> tuple[str, ...]:
    """Full metric key tuple for a plan: base keys + one `n_act_<id>` per action."""
    return BASE_METRIC_KEYS + tuple(f"n_act_{aid}" for aid in plan.action_ids)


def run_eval(
    checkpoint_path: str | Path | None,
    config: dict | None = None,
    *,
    config_path: str | Path | None = None,
    holdout_csv: str | Path | None = None,
    k_seeds: int = DEFAULT_K_SEEDS,
    n_rollouts: int = DEFAULT_N_ROLLOUTS,
    policy_fn: Optional[PolicyFn] = None,
    current_best_return: float | None = None,
    env_cache: dict[str, EWSEnv] | None = None,
    strict: bool = True,
) -> dict:
    """Evaluate a checkpoint (or policy_fn) on a window set.

    Args:
        checkpoint_path: torch checkpoint path. None = explicit stub mode
            (random-masked policy, one-shot warning). A path that is
            missing / empty / `.stub` / fails to load raises
            `CheckpointLoadError` when `strict` (default) and falls back to
            random-masked with a warning otherwise.
        config: pre-loaded config dict. If None, loads `config_path` or
            the default `configs/lido_eval_holdout.yaml`.
        config_path: path to a config YAML (used only if `config` is None).
        holdout_csv: path to the window CSV (cols: start_iso, peak_cm, bin).
            Defaults to `data/eval/test.csv` (the reward-v2 TEST split).
        k_seeds: number of env-stochasticity seeds (axis k of per_seed).
        n_rollouts: rollouts per (window, k_seed) combination.
        policy_fn: optional callable
            (graph, state, mask, rng) -> action_idx. Bypasses checkpoint
            loading when provided.
        current_best_return: scalar reference for guardrail_return_ratio.
            None on the first iteration; ratio is np.nan in that case.
        env_cache: optional dict window_iso -> EWSEnv shared across calls
            (e.g. a baseline sweep evaluating many policies on the same
            windows). Safe because named_event envs are deterministic.
        strict: raise instead of silently falling back to random-masked
            when a given checkpoint cannot be loaded.

    Returns:
        Metric battery dict (see module docstring). Numeric leaves are
        finite floats or None (never NaN) — except `guardrail_return_ratio`,
        which keeps its legacy NaN-when-undefined semantics; use
        `json_safe()` before serialising.
    """
    # ---- Resolve config + holdout list -----------------------------------
    if config is None:
        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        config = load_config(cfg_path)
    holdout_path = Path(holdout_csv) if holdout_csv else DEFAULT_HOLDOUT_CSV
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"Holdout CSV not found: {holdout_path}. "
            f"Run `python scripts/build_split.py` (tune/test split) or "
            f"`python scripts/build_holdout_set.py` (legacy holdout) first."
        )
    holdout = pd.read_csv(holdout_path)
    if "start_iso" not in holdout.columns:
        raise ValueError(f"Holdout CSV {holdout_path} missing 'start_iso' column.")
    holdout = holdout.reset_index(drop=True)

    # ---- Resolve policy --------------------------------------------------
    if policy_fn is None:
        policy_fn = _load_policy_or_fallback(checkpoint_path, strict=strict)

    plan = _plan_for(config)
    metric_keys = metric_keys_for_plan(plan)

    # Import here so the test surface for the JSON-schema part of the
    # harness doesn't pay the import cost when only doing a stub run.
    from .plan_compliance import compliance as _compliance_impl

    compliance_kwargs = _compliance_kwargs(
        _compliance_impl, mandate_mode=(config.get("plan") or {}).get("mandate_mode"))

    def plan_compliance_fn(trajectory, plan_):
        return _compliance_impl(trajectory, plan_, **compliance_kwargs)

    # ---- Roll out: K seeds × W windows × N rollouts ---------------------
    # Build one env per unique window. Graph + hazards are deterministic
    # across the (k_seeds × n_rollouts) episodes for that window in
    # named_event mode, so we reuse via env.reset_cached() — avoids the
    # OSM rebuild for every episode on lido_real.
    env_by_window: dict[str, EWSEnv] = env_cache if env_cache is not None else {}

    per_episode: list[dict[str, Any]] = []
    for k in range(k_seeds):
        for w_idx, row in holdout.iterrows():
            window_iso = str(row["start_iso"])
            if window_iso not in env_by_window:
                env_by_window[window_iso] = EWSEnv(_config_for_window(config, window_iso))
            env = env_by_window[window_iso]
            for n in range(n_rollouts):
                env_seed = _compose_seed(k, window_iso, n)
                ep = _rollout_one_episode(
                    env=env,
                    env_seed=env_seed,
                    policy_fn=policy_fn,
                )
                ep["plan_compliance"] = float(plan_compliance_fn(ep["trajectory"], plan))
                record: dict[str, Any] = {
                    "k": int(k),
                    "window_idx": int(w_idx),
                    "window_iso": window_iso,
                    "peak_cm": _opt_float(row.get("peak_cm")),
                    "bin": _opt_str(row.get("bin")),
                    "rollout": int(n),
                    "env_seed": int(env_seed),
                    "action_counts": dict(ep["action_counts"]),
                }
                for key in metric_keys:
                    record[key] = _opt_float(ep.get(key))
                per_episode.append(record)

    # ---- Aggregate -------------------------------------------------------
    per_seed: dict[str, list[float | None]] = {}
    for key in metric_keys:
        per_seed[key] = [
            _mean_or_none([r[key] for r in per_episode if r["k"] == k])
            for k in range(k_seeds)
        ]
    mean = {key: _mean_or_none(per_seed[key]) for key in metric_keys}
    pooled_std = {key: _std_or_none(per_seed[key]) for key in metric_keys}
    n_valid = {
        key: int(sum(1 for r in per_episode if r[key] is not None))
        for key in metric_keys
    }

    per_window: list[dict[str, Any]] = []
    for w_idx, row in holdout.iterrows():
        eps = [r for r in per_episode if r["window_idx"] == w_idx]
        entry: dict[str, Any] = {
            "start_iso": str(row["start_iso"]),
            "peak_cm": _opt_float(row.get("peak_cm")),
            "bin": _opt_str(row.get("bin")),
            "n_episodes": int(len(eps)),
        }
        for key in metric_keys:
            entry[key] = _mean_or_none([r[key] for r in eps])
        per_window.append(entry)

    if current_best_return is not None and current_best_return != 0.0 \
            and mean["return"] is not None:
        guardrail = float(mean["return"] / current_best_return)
    else:
        guardrail = float("nan")

    return {
        "primary": "plan_compliance",
        "per_seed": per_seed,
        "mean": mean,
        "pooled_std": pooled_std,
        "n_valid": n_valid,
        "guardrail_return_ratio": guardrail,
        "n_windows": int(len(holdout)),
        "n_seeds": int(k_seeds),
        "n_rollouts_per_window": int(n_rollouts),
        "n_episodes": int(len(per_episode)),
        "metric_keys": list(metric_keys),
        "per_window": per_window,
        "per_episode": per_episode,
    }


# ---------------------------------------------------------------------------
# Per-episode rollout
# ---------------------------------------------------------------------------

def _rollout_one_episode(
    env: "EWSEnv",
    env_seed: int,
    policy_fn: PolicyFn,
) -> dict:
    """Run a single episode against the pre-built env, return metrics + trajectory.

    Uses env.reset_cached(seed=...) so the OSM-backed graph build runs once
    per window, not once per episode. Metric definitions: module docstring.
    """
    rng = np.random.default_rng(env_seed)
    graph, state, mask = env.reset_cached(seed=env_seed)

    total_pop = _total_population(env, graph)
    action_ids = list(env.plan.action_ids)
    action_counts: dict[str, int] = {aid: 0 for aid in action_ids}

    trajectory: list[dict[str, Any]] = []
    cumulative_return = 0.0
    harm_series: list[float] = []
    displaced_series: list[float] = []
    final_unsafe_pop = 0.0
    first_evac_step: int | None = None
    mandates_auto_total: float | None = None   # None until the env reports the key
    # Mandates the env auto-applied at reset (initial forecast already over a
    # threshold; plan.mandate_mode: enforced) — attributed to step 0.
    auto_at_reset = getattr(env, "mandates_auto_at_reset", None)
    pending_auto: list[str] = [str(x) for x in auto_at_reset] if isinstance(auto_at_reset, (list, tuple, set)) else []
    if isinstance(auto_at_reset, (list, tuple, set)):
        mandates_auto_total = float(len(pending_auto))
    done = False
    t = 0
    safeguard = 0  # paranoia: env should always terminate at episode_steps

    while not done and safeguard < 10_000:
        action_idx = int(policy_fn(graph, state, mask, rng))
        action_id = action_ids[action_idx]
        action_counts[action_id] += 1
        if first_evac_step is None and action_id in EVAC_ACTION_IDS:
            first_evac_step = t
        # Capture mask + action + the forecast the agent acted on BEFORE
        # stepping — that's the contract plan_compliance reads (mask
        # transitions, or forecast_tide vs the plan thresholds).
        trajectory.append({
            "mask": np.asarray(mask, dtype=bool).tolist(),
            "action_id": action_id,
            "action_idx": action_idx,
            "forecast_tide": _opt_float(state.get("forecast_tide")),
            "t": int(state.get("t", t)),
        })
        graph, state, reward, done, info = env.step(action_idx)
        cumulative_return += float(reward)

        rc = info.get("reward_components", {}) or {}
        unsafe_pop = _unsafe_pop_from(rc)
        harm_t = _harm_from(rc, unsafe_pop, total_pop)
        displaced_t = _displaced_from(rc, graph, total_pop)
        harm_series.append(harm_t)
        displaced_series.append(displaced_t)
        final_unsafe_pop = unsafe_pop

        n_auto = _count_auto_mandates(info)
        if n_auto is not None:
            mandates_auto_total = (mandates_auto_total or 0.0) + n_auto
        auto_ids = info.get("mandates_auto") if isinstance(info, dict) else None
        if isinstance(auto_ids, (list, tuple, set, frozenset)) or pending_auto:
            ids = pending_auto + ([str(x) for x in auto_ids] if isinstance(auto_ids, (list, tuple, set, frozenset)) else [])
            trajectory[-1]["mandates_auto"] = ids   # read by plan_compliance (enforced mandates)
            pending_auto = []

        mask = info.get("mask", mask)
        t += 1
        safeguard += 1

    harm_ph = float(np.sum(harm_series)) if harm_series else 0.0
    displaced_ph = float(np.sum(displaced_series)) if displaced_series else 0.0
    peak_unsafe = float(np.max(harm_series)) if harm_series else 0.0
    first_flood_step = next((i for i, h in enumerate(harm_series) if h > 0.0), None)
    evac_lead_h = (
        float(first_flood_step - first_evac_step)
        if first_flood_step is not None and first_evac_step is not None
        else None
    )
    success = 1.0 if harm_ph <= 0.0 else 0.0
    P = float(total_pop)

    out: dict[str, Any] = {
        "trajectory": trajectory,
        "return": float(cumulative_return),
        "harm_ph": harm_ph,
        "displaced_ph": displaced_ph,
        "peak_unsafe": peak_unsafe,
        # Absolute person-hours / persons (design §8: reported beside the
        # normalised values; the headline test-set metric).
        "harm_person_hours": harm_ph * P,
        "displaced_person_hours": displaced_ph * P,
        "peak_unsafe_pop": peak_unsafe * P,
        "mandates_auto": mandates_auto_total,
        "success": success,
        "success_rate": success,  # legacy alias (v1 scripts read this key)
        "success_final_step": 1.0 if final_unsafe_pop <= 0.0 else 0.0,
        "first_flood_step": first_flood_step,
        "first_evac_step": first_evac_step,
        "evac_lead_h": evac_lead_h,
        "action_counts": action_counts,
        "resources_left": float(state.get("resources", 0.0)),
        "total_population": P,
        "harm_series": [float(h) for h in harm_series],
        "displaced_series": [float(d) for d in displaced_series],
    }
    for aid, cnt in action_counts.items():
        out[f"n_act_{aid}"] = float(cnt)
    return out


# ---------------------------------------------------------------------------
# reward_components readers (defensive across env v1 / v2)
# ---------------------------------------------------------------------------

def _unsafe_pop_from(rc: dict) -> float:
    if "unsafe_pop" in rc and rc["unsafe_pop"] is not None:
        return float(rc["unsafe_pop"])
    if "safety" in rc and rc["safety"] is not None:
        return float(-rc["safety"])
    return 0.0


def _harm_from(rc: dict, unsafe_pop: float, total_pop: float) -> float:
    if "harm" in rc and rc["harm"] is not None:
        return float(rc["harm"])
    return float(unsafe_pop / total_pop) if total_pop > 0 else 0.0


def _displaced_from(rc: dict, graph: Any, total_pop: float) -> float:
    if "displaced" in rc and rc["displaced"] is not None:
        return float(rc["displaced"])
    if "evacuated_pop" in rc and rc["evacuated_pop"] is not None:
        return float(rc["evacuated_pop"] / total_pop) if total_pop > 0 else 0.0
    evac_pop = _graph_evacuated_population(graph)
    return float(evac_pop / total_pop) if (evac_pop is not None and total_pop > 0) else 0.0


def _count_auto_mandates(info: dict) -> float | None:
    """Number of mandate effects the env auto-applied at this step, read from
    `info["mandates_auto"]` (plan.mandate_mode: enforced). Accepts an int /
    float count, a bool, a list/tuple/set of action ids, or a dict
    {action_id: count|bool}. Returns None when the env does not report it."""
    if not isinstance(info, dict) or "mandates_auto" not in info:
        return None
    v = info["mandates_auto"]
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else 0.0
    if isinstance(v, dict):
        total = 0.0
        for x in v.values():
            if isinstance(x, (bool, np.bool_)):
                total += 1.0 if x else 0.0
            elif isinstance(x, (int, float, np.integer, np.floating)):
                total += float(x)
            else:
                total += 1.0
        return total
    if isinstance(v, (list, tuple, set, frozenset, np.ndarray)):
        return float(len(v))
    return None


def _compliance_kwargs(fn: Callable, mandate_mode: str | None = None) -> dict[str, Any]:
    """Prefer threshold-based obligation detection (`trigger="threshold"`,
    reads entry["forecast_tide"]) when the installed `compliance` accepts
    that keyword; fall back to the mask-transition form otherwise. When it
    also accepts `mode`, pass the env's `plan.mandate_mode` (enforced ->
    obligations satisfied by construction)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    kw: dict[str, Any] = {}
    if "trigger" in params:
        kw["trigger"] = "threshold"
    if "mode" in params and mandate_mode:
        kw["mode"] = str(mandate_mode).lower()
    return kw


def _residential_column(graph: Any, attr: str) -> int | None:
    try:
        if "residential" not in graph.node_types:
            return None
        names = list(graph["residential"].feature_names)
        return feature_index(names, attr)
    except (KeyError, AttributeError):
        return None


def _total_population(env: "EWSEnv", graph: Any) -> float:
    tp = getattr(env, "total_population", None)
    if tp is not None:
        try:
            tp = float(tp)
            if tp > 0:
                return tp
        except (TypeError, ValueError):
            pass
    pop_col = _residential_column(graph, "population")
    if pop_col is None:
        return 0.0
    return float(graph["residential"].x[:, pop_col].sum().item())


def _graph_evacuated_population(graph: Any) -> float | None:
    pop_col = _residential_column(graph, "population")
    evac_col = _residential_column(graph, "evacuated")
    if pop_col is None or evac_col is None:
        return None
    x = graph["residential"].x
    return float(x[x[:, evac_col] > 0.5, pop_col].sum().item())


# ---------------------------------------------------------------------------
# Aggregation / JSON helpers (None-safe, never NaN)
# ---------------------------------------------------------------------------

def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_str(v: Any) -> str | None:
    if v is None:
        return None
    try:
        if isinstance(v, float) and math.isnan(v):
            return None
    except TypeError:
        pass
    return str(v)


def _mean_or_none(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _std_or_none(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(np.std(vals, ddof=0)) if vals else None


def json_safe(obj: Any) -> Any:
    """Recursively convert to strict-JSON-serialisable: numpy scalars → python,
    NaN/inf → None, tuples → lists. Use before `json.dump(..., allow_nan=False)`."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return obj


def _config_for_window(base_cfg: dict, window_iso: str) -> dict:
    """Shallow copy of base config, set named_event mode pointing at window_iso."""
    import copy
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("hazards", {})
    cfg["hazards"]["mode"] = "named_event"
    cfg["hazards"]["named_event"] = window_iso
    return cfg


def _compose_seed(k: int, window_iso: str, n: int) -> int:
    """Deterministic env-seed from (k, window, n). Stable across runs."""
    h = hashlib.md5(f"{k}|{window_iso}|{n}".encode("utf-8")).digest()
    # Take low 31 bits to fit common int seed contracts.
    return int.from_bytes(h[:4], "big") & 0x7FFF_FFFF


def _plan_for(config: dict):
    """Lazy plan loader (cached on the config dict for re-use across calls)."""
    cache = config.setdefault("__cache__", {})
    if "plan" not in cache:
        from ..plan import load_plan
        cache["plan"] = load_plan(config["plan"]["path"])
    return cache["plan"]


# ---------------------------------------------------------------------------
# Policy resolution
# ---------------------------------------------------------------------------

_FALLBACK_WARNED = False


def _load_policy_or_fallback(checkpoint_path: str | Path | None,
                             strict: bool = True) -> PolicyFn:
    """Load a real PPO checkpoint; `checkpoint_path=None` = random-masked stub.

    Recognises checkpoints written by `src/gnn_drl_ews/policy/ppo_trainer.py`
    (a torch.save dict with `policy_state_dict` + `policy_config`).

    strict=True (default): a checkpoint path that is missing, empty, a
    `.stub`, or fails to load raises `CheckpointLoadError` — a sweep must
    never report a random policy as PPO.
    strict=False: legacy behaviour — such a checkpoint falls back to a
    uniformly-random-from-mask policy with a warning.
    `checkpoint_path=None` is the explicit stub mode (first autoresearch
    iteration before any policy exists): random-masked, one-shot warning.
    """
    global _FALLBACK_WARNED

    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        loadable = path.exists() and path.stat().st_size > 0 and not str(path).endswith(".stub")
        if loadable:
            try:
                return _build_real_policy_fn(path)
            except Exception as e:
                if strict:
                    raise CheckpointLoadError(
                        f"run_eval: failed to load policy checkpoint {path}: {e}"
                    ) from e
                warnings.warn(
                    f"run_eval: failed to load real policy from {path}: {e}; "
                    f"falling back to random-masked."
                )
        elif strict:
            why = ("does not exist" if not path.exists()
                   else "is empty" if path.stat().st_size == 0
                   else "is a .stub placeholder")
            raise CheckpointLoadError(
                f"run_eval: checkpoint {path} {why}; refusing to fall back to a "
                f"random-masked policy (pass strict=False for the legacy fallback, "
                f"or checkpoint_path=None for the explicit stub mode)."
            )

    if not _FALLBACK_WARNED:
        warnings.warn(
            "run_eval: using random-masked policy (no real checkpoint or "
            "checkpoint is a stub). Expected for the autoresearch loop's "
            "first iteration before M2 produces real policies."
        )
        _FALLBACK_WARNED = True

    return _random_masked_policy


def _build_real_policy_fn(checkpoint_path: Path) -> PolicyFn:
    """Load a GATActorCritic from a torch checkpoint and wrap it as a PolicyFn."""
    from ..policy.gat_actor_critic import GLOBAL_FEATURES, GATActorCritic
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "policy_state_dict" not in blob or "policy_config" not in blob:
        raise ValueError(
            f"checkpoint missing 'policy_state_dict' or 'policy_config' keys "
            f"(found: {list(blob.keys()) if isinstance(blob, dict) else type(blob).__name__})"
        )
    cfg = blob["policy_config"]
    policy = GATActorCritic(
        node_feature_dims=cfg["node_feature_dims"],
        edge_feature_dim=0,
        edge_types=cfg["edge_types"],
        action_count=cfg["action_count"],
        hidden_dim=cfg.get("hidden_dim", 64),
        num_layers=cfg.get("num_layers", 2),
        # Global-state feature list the checkpoint was trained with (wave 2:
        # no episode-clock keys). Absent on legacy checkpoints -> legacy tuple.
        global_features=tuple(cfg.get("global_features") or GLOBAL_FEATURES),
        # Fixed input scaling (reward-v2 §6). Absent/None on checkpoints
        # written before the keys existed -> legacy unscaled model.
        feature_scales=cfg.get("feature_scales"),
        global_scales=cfg.get("global_scales"),
    )
    policy.load_state_dict(blob["policy_state_dict"])
    policy.eval()

    def _policy_fn(graph, state, mask, rng) -> int:
        with torch.no_grad():
            dist, _value = policy(graph, state, mask)
            # Greedy at eval time so results are deterministic per seed.
            return int(dist.probs.argmax().item())

    # Expose the module for introspection/tests (e.g. logit comparisons).
    _policy_fn.policy = policy  # type: ignore[attr-defined]
    return _policy_fn


def _random_masked_policy(graph, state, mask, rng: np.random.Generator) -> int:
    """Uniform sample over legal actions; falls back to action 0 if mask empty."""
    arr = np.asarray(mask, dtype=bool)
    legal = np.where(arr)[0]
    if len(legal) == 0:
        return 0
    return int(rng.choice(legal))
