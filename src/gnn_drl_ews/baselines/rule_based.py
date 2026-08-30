"""Rule-based PCE baselines for v1 paper deliverables.

Two policies live here, spanning the doctrine spectrum:

    1. PCE-strict (`build_rule_based_policy_fn`) — the literal
       mandates-only baseline. Fires only the 2 PCE actions with
       hard numerical thresholds (issue_alert, full_evacuation);
       monitors otherwise. Ignores the 5 discretionary PCE actions
       because doctrine provides only qualitative preconditions for
       those, no numerical triggers.

    2. PCE-extended heuristic (`build_pce_extended_heuristic_policy_fn`)
       — a principled extension that operationalises the discretionary
       actions on heuristic triggers derived from PCE qualitative
       criteria ("activate shelters in alert phase", etc.). The
       discretionary thresholds are explicitly arbitrary defaults; the
       paper's §X positions them as the strongest reasonable
       hand-engineered baseline against which to measure learned-policy
       value.

Both policies project through the action mask; if a recommended action
is illegal at the current step (precondition unsatisfied, e.g. lacking
resources), they fall back through a precedence chain to monitor.

Used by `scripts/sweep_v1.py` as the two structured baselines (random
-masked is the third). Per notes/BLOCKED.md [B3], the alert threshold
is operationally cited (110 cm); the full-evac threshold (150 cm) is a
parametric placeholder pending the 2002 Piano integrato alta marea
lookup. The §8 limitations paragraph covers the provenance.

Contract: each policy returns a `policy_fn` matching the
`Callable[[Any, dict, torch.Tensor, np.random.Generator], int]`
signature consumed by `eval.run_eval._rollout_one_episode`.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from ..plan.loader import Plan


def build_rule_based_policy_fn(plan: Plan) -> Callable:
    """Return a policy_fn closure that fires PCE-threshold actions.

    Reads `plan.thresholds` and `plan.action_ids` once at construction,
    so per-step cost is two scalar comparisons + one mask lookup.
    """
    action_ids: list[str] = list(plan.action_ids)
    aidx = {aid: i for i, aid in enumerate(action_ids)}

    if "issue_alert" not in aidx or "full_evacuation" not in aidx:
        raise ValueError(
            "rule_based baseline requires 'issue_alert' and 'full_evacuation' "
            "in plan.actions (PCE-grounded mandate set). Got: "
            f"{action_ids}"
        )
    if "alert_tide" not in plan.thresholds or "full_evac" not in plan.thresholds:
        raise ValueError(
            "rule_based baseline requires plan.thresholds['alert_tide'] and "
            "['full_evac']. Got thresholds: "
            f"{list(plan.thresholds.keys())}"
        )

    alert_threshold = float(plan.thresholds["alert_tide"])
    full_evac_threshold = float(plan.thresholds["full_evac"])

    monitor_idx = aidx.get("monitor")
    issue_alert_idx = aidx["issue_alert"]
    full_evac_idx = aidx["full_evacuation"]

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        # Mask may be torch.BoolTensor, np.ndarray, or list-like; coerce once.
        m = np.asarray(mask, dtype=bool).reshape(-1)
        forecast_tide = float(state.get("forecast_tide", 0.0))

        # Strict precedence: full_evac > alert > monitor > first-legal.
        if forecast_tide >= full_evac_threshold and m[full_evac_idx]:
            return full_evac_idx
        if forecast_tide >= alert_threshold and m[issue_alert_idx]:
            return issue_alert_idx
        if monitor_idx is not None and m[monitor_idx]:
            return monitor_idx
        # Fallback: first legal action. Should be rare given monitor has no preconditions.
        legal = np.flatnonzero(m)
        if legal.size == 0:
            raise RuntimeError("rule_based fallback: zero legal actions in mask")
        return int(legal[0])

    return policy_fn


# ---------------------------------------------------------------------------
# PCE-extended heuristic baseline
# ---------------------------------------------------------------------------

def build_pce_extended_heuristic_policy_fn(plan: Plan) -> Callable:
    """Return a policy_fn closure that uses ALL 7 PCE-grounded actions.

    Discretionary triggers are derived from PCE qualitative criteria
    (e.g., "activate shelters when alert phase is active"), with
    explicit numerical defaults documented in the paper.

    Precedence (highest first; first action with both heuristic-trigger
    satisfied AND mask bit True is chosen):

        1. full_evacuation        forecast_tide >= full_evac (mandate)
        2. issue_alert            forecast_tide >= alert AND not preparedness (mandate)
        3. close_road             mask bit set (precondition: any road inundated)
        4. assisted_evacuation    forecast_tide >= (alert+full_evac)/2
        5. open_shelter           forecast_tide >= alert
        6. deploy_sandbags        forecast_tide >= alert
        7. monitor                otherwise

    The "(alert + full_evac)/2" threshold for assisted_evacuation is
    the principled mid-alert proactive evacuation point, halfway between
    "raise public alert" and "order area-wide evacuation". This is the
    most defensible default for a qualitative PCE precondition.
    """
    action_ids: list[str] = list(plan.action_ids)
    aidx = {aid: i for i, aid in enumerate(action_ids)}

    if "issue_alert" not in aidx or "full_evacuation" not in aidx:
        raise ValueError(
            "pce_extended_heuristic baseline requires 'issue_alert' and "
            "'full_evacuation' in plan.actions. Got: " + str(action_ids)
        )
    if "alert_tide" not in plan.thresholds or "full_evac" not in plan.thresholds:
        raise ValueError(
            "pce_extended_heuristic baseline requires plan.thresholds['alert_tide'] "
            "and ['full_evac']. Got: " + str(list(plan.thresholds.keys()))
        )

    alert_threshold = float(plan.thresholds["alert_tide"])
    full_evac_threshold = float(plan.thresholds["full_evac"])
    proactive_evac_threshold = (alert_threshold + full_evac_threshold) / 2.0

    monitor_idx = aidx.get("monitor")
    issue_alert_idx = aidx["issue_alert"]
    full_evac_idx = aidx["full_evacuation"]
    deploy_sandbags_idx = aidx.get("deploy_sandbags")
    close_road_idx = aidx.get("close_road")
    open_shelter_idx = aidx.get("open_shelter")
    assisted_evac_idx = aidx.get("assisted_evacuation")

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        forecast_tide = float(state.get("forecast_tide", 0.0))
        preparedness = bool(state.get("preparedness", False))

        # 1. full_evacuation (mandate)
        if forecast_tide >= full_evac_threshold and m[full_evac_idx]:
            return full_evac_idx

        # 2. issue_alert (mandate, one-shot)
        if forecast_tide >= alert_threshold and not preparedness and m[issue_alert_idx]:
            return issue_alert_idx

        # 3. close_road (immediate response: any road's water_level over flood threshold,
        #    encoded in the mask precondition)
        if close_road_idx is not None and m[close_road_idx]:
            return close_road_idx

        # 4. assisted_evacuation (proactive vulnerable evac at mid-alert)
        if (assisted_evac_idx is not None
                and forecast_tide >= proactive_evac_threshold
                and m[assisted_evac_idx]):
            return assisted_evac_idx

        # 5. open_shelter (proactive activation at alert phase)
        if (open_shelter_idx is not None
                and forecast_tide >= alert_threshold
                and m[open_shelter_idx]):
            return open_shelter_idx

        # 6. deploy_sandbags (proactive flood protection at alert phase)
        if (deploy_sandbags_idx is not None
                and forecast_tide >= alert_threshold
                and m[deploy_sandbags_idx]):
            return deploy_sandbags_idx

        # 7. monitor (default)
        if monitor_idx is not None and m[monitor_idx]:
            return monitor_idx

        # Fallback: first legal action.
        legal = np.flatnonzero(m)
        if legal.size == 0:
            raise RuntimeError("pce_extended_heuristic fallback: zero legal actions in mask")
        return int(legal[0])

    return policy_fn


# ---------------------------------------------------------------------------
# Reward-v2 baselines (design spec §3 — REWARD_V2_DESIGN.md)
#
# All three share the `policy_fn(graph, state, mask, rng) -> int` contract
# and project through the mask exactly like the two PCE policies above.
# They are evaluated under the same v2 reward and the same mask as the
# learned policy:
#
#   all_monitor      — do nothing (lower bound on displacement/cost, upper
#                      bound on harm).
#   evacuate_asap    — dump the evacuation budget as early as legal; the
#                      behaviour the v1 reward collapsed PPO onto.
#   static_trigger   — mandates at their PCE thresholds + ONE discretionary
#                      action once a forecast crosses a tunable τ, at most q
#                      times per episode. Never opens shelters / closes roads.
#                      Wave 2 (design §8): the grid is (τ, q, h) with
#                      τ ∈ {60..150} step 10, q ∈ {1..5} = max firings of the
#                      discretionary action, h ∈ {1, 12} = forecast horizon the
#                      trigger reads (state["forecast_tide"] for h=1, the
#                      status quo; state["forecast_max_12h"] for h=12, falling
#                      back to forecast_tide when the env does not provide it).
#                      The mandate branches always read forecast_tide — that
#                      is the plan's own trigger variable.
#                      Wave 3: a fourth axis `action` picks WHICH discretionary
#                      action the trigger fires —
#                        assisted_evacuation  the legacy family
#                                             (static_trigger_t<τ>_q<q>_h<h>)
#                        deploy_sandbags      raise a zone's local flood
#                                             threshold (static_sandbag_…)
#                        both                 sandbags first (≤ q), then
#                                             assisted evacuation (≤ q)
#                                             (static_both_…)
#                      PPO diagnostics showed the learned policy spending its
#                      budget on sandbags, so the strongest static policy must
#                      be allowed to use them too. 10 × 5 × 2 × 3 = 300 grid
#                      points, swept on the TUNE set; the argmax-return tuple
#                      is reported on TEST as the "tune-selected static
#                      trigger" (not an oracle).
# ---------------------------------------------------------------------------

STATIC_TRIGGER_TAUS: tuple[float, ...] = tuple(float(x) for x in range(60, 151, 10))
STATIC_TRIGGER_QS: tuple[int, ...] = (1, 2, 3, 4, 5)
STATIC_TRIGGER_HORIZONS: tuple[int, ...] = (1, 12)
# Action families, in tie-break order (evacuation < sandbags < both).
STATIC_TRIGGER_ACTIONS: tuple[str, ...] = ("assisted_evacuation", "deploy_sandbags", "both")
STATIC_TRIGGER_NAME_PREFIX: dict[str, str] = {
    "assisted_evacuation": "static_trigger",   # legacy name, kept EXACT for existing JSON
    "deploy_sandbags": "static_sandbag",
    "both": "static_both",
}
DEFAULT_MAX_ASSISTED_EVACS: int = 5
DEFAULT_TRIGGER_HORIZON: int = 1
DEFAULT_TRIGGER_ACTION: str = "assisted_evacuation"
# Action family is the OUTER loop so that STATIC_TRIGGER_GRID[:100] is the
# wave-2 (τ, q, h) grid with the legacy action appended, in the legacy order.
STATIC_TRIGGER_GRID: tuple[tuple[float, int, int, str], ...] = tuple(
    (tau, q, h, action)
    for action in STATIC_TRIGGER_ACTIONS
    for tau in STATIC_TRIGGER_TAUS
    for q in STATIC_TRIGGER_QS
    for h in STATIC_TRIGGER_HORIZONS
)


def _check_action(action: str) -> str:
    a = str(action)
    if a not in STATIC_TRIGGER_ACTIONS:
        raise ValueError(
            f"static-trigger action must be one of {STATIC_TRIGGER_ACTIONS}, got {action!r}"
        )
    return a


def static_trigger_name(evac_trigger_cm: float, max_assisted_evacs: int = DEFAULT_MAX_ASSISTED_EVACS,
                        horizon: int = DEFAULT_TRIGGER_HORIZON,
                        action: str = DEFAULT_TRIGGER_ACTION) -> str:
    """Canonical policy name for a grid point.

        assisted_evacuation -> ``static_trigger_t<τ>_q<q>_h<h>``  (legacy, unchanged)
        deploy_sandbags     -> ``static_sandbag_t<τ>_q<q>_h<h>``
        both                -> ``static_both_t<τ>_q<q>_h<h>``
    """
    prefix = STATIC_TRIGGER_NAME_PREFIX[_check_action(action)]
    return f"{prefix}_t{int(round(float(evac_trigger_cm)))}_q{int(max_assisted_evacs)}_h{int(horizon)}"


def parse_static_trigger_name(name: str) -> tuple[float, int, int, str] | None:
    """Inverse of `static_trigger_name`: ``static_<family>_t<τ>_q<q>_h<h>`` ->
    (τ, q, h, action); None when `name` is not a grid-point name (e.g.
    ``static_trigger_tuned``, ``all_monitor``)."""
    for action, prefix in STATIC_TRIGGER_NAME_PREFIX.items():
        head = prefix + "_t"
        if not name.startswith(head):
            continue
        parts = name[len(head):].split("_")
        if len(parts) != 3 or not parts[1].startswith("q") or not parts[2].startswith("h"):
            return None
        try:
            return float(int(parts[0])), int(parts[1][1:]), int(parts[2][1:]), action
        except ValueError:
            return None
    return None


def trigger_state_key(horizon: int) -> str:
    """State key the static trigger compares τ against for a given horizon."""
    h = int(horizon)
    return "forecast_tide" if h <= 1 else f"forecast_max_{h}h"


def _require_mandates(plan: Plan, who: str) -> tuple[dict[str, int], float, float]:
    """Shared validation for policies that fire the two PCE mandates."""
    action_ids: list[str] = list(plan.action_ids)
    aidx = {aid: i for i, aid in enumerate(action_ids)}
    if "issue_alert" not in aidx or "full_evacuation" not in aidx:
        raise ValueError(
            f"{who} baseline requires 'issue_alert' and 'full_evacuation' "
            f"in plan.actions. Got: {action_ids}"
        )
    if "alert_tide" not in plan.thresholds or "full_evac" not in plan.thresholds:
        raise ValueError(
            f"{who} baseline requires plan.thresholds['alert_tide'] and "
            f"['full_evac']. Got: {list(plan.thresholds.keys())}"
        )
    return aidx, float(plan.thresholds["alert_tide"]), float(plan.thresholds["full_evac"])


def _preparedness(state: dict) -> bool:
    """Alert-issued flag. `effects.global_flag_set` writes `flag_<target>`
    (so `flag_preparedness`); the env docstring names it `preparedness`.
    Accept either so the one-shot alert logic works against the real env."""
    return bool(state.get("preparedness", state.get("flag_preparedness", False)))


def _monitor_or_first_legal(m: np.ndarray, monitor_idx: int | None, who: str) -> int:
    if monitor_idx is not None and m[monitor_idx]:
        return monitor_idx
    legal = np.flatnonzero(m)
    if legal.size == 0:
        raise RuntimeError(f"{who} fallback: zero legal actions in mask")
    return int(legal[0])


def build_all_monitor_policy_fn(plan: Plan) -> Callable:
    """Return a policy_fn that always monitors (falls back to first legal
    action only if monitor is somehow masked off)."""
    monitor_idx = plan.action_ids.index("monitor") if "monitor" in plan.action_ids else None

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        return _monitor_or_first_legal(m, monitor_idx, "all_monitor")

    return policy_fn


def build_evacuate_asap_policy_fn(plan: Plan) -> Callable:
    """Return a policy_fn that evacuates as early as the mask allows.

    Precedence:
        1. assisted_evacuation   whenever legal
        2. full_evacuation       if legal
        3. issue_alert           if legal and not state.preparedness
        4. monitor
    """
    action_ids = list(plan.action_ids)
    aidx = {aid: i for i, aid in enumerate(action_ids)}
    monitor_idx = aidx.get("monitor")
    assisted_idx = aidx.get("assisted_evacuation")
    full_evac_idx = aidx.get("full_evacuation")
    issue_alert_idx = aidx.get("issue_alert")

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        preparedness = _preparedness(state)
        if assisted_idx is not None and m[assisted_idx]:
            return assisted_idx
        if full_evac_idx is not None and m[full_evac_idx]:
            return full_evac_idx
        if issue_alert_idx is not None and not preparedness and m[issue_alert_idx]:
            return issue_alert_idx
        return _monitor_or_first_legal(m, monitor_idx, "evacuate_asap")

    return policy_fn


def build_static_trigger_policy_fn(
    plan: Plan,
    evac_trigger_cm: float,
    max_assisted_evacs: int = DEFAULT_MAX_ASSISTED_EVACS,
    horizon: int = DEFAULT_TRIGGER_HORIZON,
    action: str = DEFAULT_TRIGGER_ACTION,
) -> Callable:
    """Return a policy_fn: PCE mandates + at most q discretionary firings at τ.

    Precedence:
        1. full_evacuation       forecast_tide >= full_evac  and legal
        2. issue_alert           forecast_tide >= alert_tide and not preparedness and legal
        3. deploy_sandbags       [action in {deploy_sandbags, both}]
                                 trigger >= evac_trigger_cm and legal and
                                 fewer than q sandbag deployments this episode
        4. assisted_evacuation   [action in {assisted_evacuation, both}]
                                 trigger >= evac_trigger_cm and legal and
                                 fewer than q assisted evacuations this episode
        5. monitor

    `action` selects the discretionary branch(es): ``"assisted_evacuation"``
    (the legacy policy — branch 3 is skipped), ``"deploy_sandbags"`` (branch
    4 is skipped) or ``"both"`` (sandbags first while their count < q, else
    assisted evacuation while its count < q; each action has its OWN counter
    with the same cap q). The q cap therefore applies to whichever action is
    chosen. `max_assisted_evacs` keeps its name for backward compatibility
    but is simply "q". The mandate branches (1, 2) are unchanged — the env
    enforces them anyway — and never count against q.

    `trigger` is state["forecast_tide"] for horizon=1 (status quo) or
    state["forecast_max_<h>h"] for horizon=h (falls back to forecast_tide when
    the env does not provide the key). The mandate branches (1, 2) always use
    forecast_tide, the plan's own trigger variable.

    The per-episode counters live in the closure: they reset whenever the
    policy sees state["t"] == 0 (episode start), so one policy_fn instance
    can be rolled out episode after episode (the eval harness does exactly
    that). open_shelter / close_road are never chosen; deploy_sandbags only
    for the sandbag / both families.

    Two-arg call `build_static_trigger_policy_fn(plan, tau)` keeps working
    (q = 5 = the full budget, h = 1, action = assisted_evacuation) — that is
    the wave-1 τ-only policy; 3- and 4-arg calls are the wave-2 (τ, q, h).
    """
    aidx, alert_threshold, full_evac_threshold = _require_mandates(plan, "static_trigger")
    tau = float(evac_trigger_cm)
    q = int(max_assisted_evacs)
    if q < 0:
        raise ValueError(f"max_assisted_evacs must be >= 0, got {max_assisted_evacs}")
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    act = _check_action(action)
    trig_key = trigger_state_key(h)
    monitor_idx = aidx.get("monitor")
    issue_alert_idx = aidx["issue_alert"]
    full_evac_idx = aidx["full_evacuation"]
    use_evac = act in ("assisted_evacuation", "both")
    use_sandbags = act in ("deploy_sandbags", "both")
    assisted_idx = aidx.get("assisted_evacuation") if use_evac else None
    sandbag_idx = aidx.get("deploy_sandbags") if use_sandbags else None
    if use_sandbags and sandbag_idx is None:
        raise ValueError(
            f"static_trigger action={act!r} requires 'deploy_sandbags' in plan.actions. "
            f"Got: {list(plan.action_ids)}"
        )

    n_evac = 0           # assisted evacuations selected so far this episode
    n_sandbags = 0       # sandbag deployments selected so far this episode

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        nonlocal n_evac, n_sandbags
        if int(state.get("t", 0)) == 0:
            n_evac = 0
            n_sandbags = 0
        m = np.asarray(mask, dtype=bool).reshape(-1)
        forecast_tide = float(state.get("forecast_tide", 0.0))
        trigger_value = forecast_tide if h <= 1 else float(state.get(trig_key, forecast_tide))
        preparedness = _preparedness(state)
        if forecast_tide >= full_evac_threshold and m[full_evac_idx]:
            return full_evac_idx
        if forecast_tide >= alert_threshold and not preparedness and m[issue_alert_idx]:
            return issue_alert_idx
        if trigger_value >= tau:
            # sandbags first (sandbag / both families), then evacuation
            # (evacuation / both families); each capped at q per episode.
            if sandbag_idx is not None and n_sandbags < q and m[sandbag_idx]:
                n_sandbags += 1
                return sandbag_idx
            if assisted_idx is not None and n_evac < q and m[assisted_idx]:
                n_evac += 1
                return assisted_idx
        return _monitor_or_first_legal(m, monitor_idx, "static_trigger")

    policy_fn.evac_trigger_cm = tau            # type: ignore[attr-defined]
    policy_fn.max_assisted_evacs = q           # type: ignore[attr-defined]
    policy_fn.q = q                            # type: ignore[attr-defined]
    policy_fn.horizon = h                      # type: ignore[attr-defined]
    policy_fn.action = act                     # type: ignore[attr-defined]
    policy_fn.trigger_state_key = trig_key     # type: ignore[attr-defined]
    policy_fn.name = static_trigger_name(tau, q, h, act)   # type: ignore[attr-defined]
    return policy_fn


def _grid_key(key: Any) -> tuple[float, int, int, str]:
    """Normalise a results key to (τ, q, h, action): scalar τ -> (τ, 5, 1, evac);
    (τ, q) -> (τ, q, 1, evac); (τ, q, h) -> (τ, q, h, evac); (τ, q, h, action)
    as is (action validated)."""
    if isinstance(key, (tuple, list)):
        if len(key) == 1:
            return float(key[0]), DEFAULT_MAX_ASSISTED_EVACS, DEFAULT_TRIGGER_HORIZON, DEFAULT_TRIGGER_ACTION
        if len(key) == 2:
            return float(key[0]), int(key[1]), DEFAULT_TRIGGER_HORIZON, DEFAULT_TRIGGER_ACTION
        if len(key) == 3:
            return float(key[0]), int(key[1]), int(key[2]), DEFAULT_TRIGGER_ACTION
        if len(key) == 4:
            return float(key[0]), int(key[1]), int(key[2]), _check_action(key[3])
        raise ValueError(
            f"static-trigger grid key must be τ, (τ, q), (τ, q, h) or (τ, q, h, action); got {key!r}"
        )
    return float(key), DEFAULT_MAX_ASSISTED_EVACS, DEFAULT_TRIGGER_HORIZON, DEFAULT_TRIGGER_ACTION


def select_best_static_trigger(results: dict) -> tuple[float, int, int, str]:
    """Pick the (τ, q, h, action) with the highest mean return on the tune set.

    Ties resolve to the HIGHER τ, then the LOWER q, then the LOWER h, then the
    action in STATIC_TRIGGER_ACTIONS order (assisted_evacuation < deploy_sandbags
    < both) — i.e. the more conservative policy (act later, act fewer times,
    use the status-quo forecast, plain evacuation) wins when returns are equal.

    `results` maps a grid key — a scalar τ (wave-1 form: q = 5, h = 1), a
    (τ, q) pair (h = 1), a (τ, q, h) triple (action = assisted_evacuation) or a
    (τ, q, h, action) 4-tuple — to either a `run_eval` output dict (uses
    ``d["mean"]["return"]``) or any mapping with a top-level ``"return"``.
    Entries whose return is missing or non-finite are ignored.
    Always returns a (τ, q, h, action) 4-tuple.
    """
    scored: list[tuple[float, float, int, int, int, str]] = []
    for key, res in results.items():
        if "mean" in res and isinstance(res["mean"], dict):
            val = res["mean"].get("return")
        else:
            val = res.get("return")
        if val is None:
            continue
        val = float(val)
        if not np.isfinite(val):
            continue
        tau, q, h, action = _grid_key(key)
        scored.append((val, tau, -q, -h, -STATIC_TRIGGER_ACTIONS.index(action), action))
    if not scored:
        raise ValueError("select_best_static_trigger: no finite mean return in results")
    # max over (return, τ, -q, -h, -action_rank): equal returns -> larger τ,
    # then smaller q, then smaller h, then earlier action family.
    best = max(scored)
    return best[1], -best[2], -best[3], best[5]


# ---------------------------------------------------------------------------
# Tiered static comparator (STATUS [ccai-v2-instance-B-prereg-v2] §5)
#
# Separate thresholds on the h-hour forecast maximum f for the first sandbag
# (τ₁), the second sandbag (τ₂ ≥ τ₁; ∞ = never) and assisted evacuation (τ_e;
# ∞ = never, at most q_e per episode):
#
#     if   f >= τ₁ and bags fired == 0        -> deploy_sandbags (if legal)
#     elif f >= τ₂ and bags fired == 1        -> deploy_sandbags (if legal)
#     elif f >= τ_e and evacs fired < q_e     -> assisted_evacuation (if legal)
#     else                                    -> monitor
#
# The mandate branches (full_evacuation / issue_alert on forecast_tide) are
# kept ahead of the chain exactly as in the one-threshold family; under
# instance B (`plan.mask_mandates_when_enforced`) they are masked and the rule
# falls through. A branch whose action is illegal at that step falls through
# to the next branch (the mask projection every static policy uses).
#
# Grid TIERED_STATIC_GRID: τ₁ ∈ {100,110,120,130,140}, τ₂ ∈ {τ₁, …, 150 step
# 10} ∪ {∞}, τ_e ∈ {130, 140, 150, ∞}, q_e ∈ {1, 2}; when τ_e = ∞ q_e is
# irrelevant and only q_e = 1 is enumerated (identical policies otherwise) ->
# 25 × (3 × 2 + 1) = 175 points, h = 12 throughout. Selected on the TUNE set
# by `select_best_tiered` (argmax mean return; ties -> higher thresholds).
# ---------------------------------------------------------------------------

TIERED_INF: float = float("inf")
TIERED_TAU1S: tuple[float, ...] = (100.0, 110.0, 120.0, 130.0, 140.0)
TIERED_TAU2_MAX: float = 150.0
TIERED_TAU_ES: tuple[float, ...] = (130.0, 140.0, 150.0, TIERED_INF)
TIERED_Q_ES: tuple[int, ...] = (1, 2)
TIERED_HORIZON: int = 12
TIERED_NAME_PREFIX: str = "static_tiered"


def tiered_tau2_options(tau1: float) -> tuple[float, ...]:
    """τ₂ candidates for a given τ₁: τ₁, τ₁+10, …, 150, then ∞ (never)."""
    return tuple(float(x) for x in range(int(round(tau1)), int(TIERED_TAU2_MAX) + 1, 10)) + (TIERED_INF,)


TieredKey = tuple[float, float, float, int, int]   # (τ₁, τ₂, τ_e, q_e, h)

TIERED_STATIC_GRID: tuple[TieredKey, ...] = tuple(
    (tau1, tau2, tau_e, q_e, TIERED_HORIZON)
    for tau1 in TIERED_TAU1S
    for tau2 in tiered_tau2_options(tau1)
    for tau_e in TIERED_TAU_ES
    for q_e in (TIERED_Q_ES if np.isfinite(tau_e) else TIERED_Q_ES[:1])
)


def _fmt_tau(x: float) -> str:
    return "inf" if not np.isfinite(float(x)) else str(int(round(float(x))))


def _parse_tau(s: str) -> float:
    return TIERED_INF if s == "inf" else float(int(s))


def tiered_static_name(tau1: float, tau2: float, tau_e: float, q_e: int = 1,
                       horizon: int = TIERED_HORIZON) -> str:
    """``static_tiered_t<τ₁>_<τ₂>_e<τ_e>_q<q_e>_h<h>`` ("inf" for ∞)."""
    return (f"{TIERED_NAME_PREFIX}_t{_fmt_tau(tau1)}_{_fmt_tau(tau2)}"
            f"_e{_fmt_tau(tau_e)}_q{int(q_e)}_h{int(horizon)}")


def parse_tiered_static_name(name: str) -> TieredKey | None:
    """Inverse of `tiered_static_name`; None when `name` is not a tiered
    grid-point name."""
    head = TIERED_NAME_PREFIX + "_t"
    if not name.startswith(head):
        return None
    parts = name[len(head):].split("_")
    if (len(parts) != 5 or not parts[2].startswith("e") or not parts[3].startswith("q")
            or not parts[4].startswith("h")):
        return None
    try:
        return (_parse_tau(parts[0]), _parse_tau(parts[1]), _parse_tau(parts[2][1:]),
                int(parts[3][1:]), int(parts[4][1:]))
    except ValueError:
        return None


def build_tiered_static_policy_fn(
    plan: Plan,
    tau1: float,
    tau2: float,
    tau_e: float,
    q_e: int = 1,
    horizon: int = TIERED_HORIZON,
) -> Callable:
    """Return a policy_fn: PCE mandates + tiered sandbag / evacuation triggers
    on the h-hour forecast maximum (module comment above).

    Precedence:
        1. full_evacuation       forecast_tide >= full_evac and legal
        2. issue_alert           forecast_tide >= alert_tide and not preparedness and legal
        3. deploy_sandbags       f >= τ₁ and no bag fired yet and legal
        4. deploy_sandbags       f >= τ₂ and exactly one bag fired and legal
        5. assisted_evacuation   f >= τ_e and fewer than q_e evacuations and legal
        6. monitor

    f = state["forecast_max_<h>h"] (falls back to forecast_tide when the env
    does not provide the key; forecast_tide itself for h = 1). τ₂ / τ_e may be
    ``float("inf")`` (never). Per-episode counters live in the closure and
    reset when state["t"] == 0; only SELECTED (legal) firings count.
    """
    aidx, alert_threshold, full_evac_threshold = _require_mandates(plan, "static_tiered")
    t1, t2, te = float(tau1), float(tau2), float(tau_e)
    if not np.isfinite(t1):
        raise ValueError(f"tau1 must be finite, got {tau1}")
    if t2 < t1:
        raise ValueError(f"tau2 must be >= tau1, got tau2={tau2} < tau1={tau1}")
    q = int(q_e)
    if q < 0:
        raise ValueError(f"q_e must be >= 0, got {q_e}")
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if "deploy_sandbags" not in aidx or "assisted_evacuation" not in aidx:
        raise ValueError(
            "static_tiered requires 'deploy_sandbags' and 'assisted_evacuation' in "
            f"plan.actions. Got: {list(plan.action_ids)}"
        )
    trig_key = trigger_state_key(h)
    monitor_idx = aidx.get("monitor")
    issue_alert_idx = aidx["issue_alert"]
    full_evac_idx = aidx["full_evacuation"]
    sandbag_idx = aidx["deploy_sandbags"]
    assisted_idx = aidx["assisted_evacuation"]

    n_bags = 0
    n_evac = 0

    def policy_fn(graph: Any, state: dict, mask: torch.Tensor,
                  rng: np.random.Generator) -> int:
        nonlocal n_bags, n_evac
        if int(state.get("t", 0)) == 0:
            n_bags = 0
            n_evac = 0
        m = np.asarray(mask, dtype=bool).reshape(-1)
        forecast_tide = float(state.get("forecast_tide", 0.0))
        f = forecast_tide if h <= 1 else float(state.get(trig_key, forecast_tide))
        preparedness = _preparedness(state)
        if forecast_tide >= full_evac_threshold and m[full_evac_idx]:
            return full_evac_idx
        if forecast_tide >= alert_threshold and not preparedness and m[issue_alert_idx]:
            return issue_alert_idx
        if f >= t1 and n_bags == 0 and m[sandbag_idx]:
            n_bags += 1
            return sandbag_idx
        if f >= t2 and n_bags == 1 and m[sandbag_idx]:
            n_bags += 1
            return sandbag_idx
        if f >= te and n_evac < q and m[assisted_idx]:
            n_evac += 1
            return assisted_idx
        return _monitor_or_first_legal(m, monitor_idx, "static_tiered")

    policy_fn.tau1 = t1                        # type: ignore[attr-defined]
    policy_fn.tau2 = t2                        # type: ignore[attr-defined]
    policy_fn.tau_e = te                       # type: ignore[attr-defined]
    policy_fn.q_e = q                          # type: ignore[attr-defined]
    policy_fn.horizon = h                      # type: ignore[attr-defined]
    policy_fn.trigger_state_key = trig_key     # type: ignore[attr-defined]
    policy_fn.name = tiered_static_name(t1, t2, te, q, h)   # type: ignore[attr-defined]
    return policy_fn


def _tiered_key(key: Any) -> TieredKey:
    """Normalise a results key to (τ₁, τ₂, τ_e, q_e, h): a 4-tuple gets h = 12."""
    if isinstance(key, (tuple, list)) and len(key) in (4, 5):
        tau1, tau2, tau_e, q_e = (float(key[0]), float(key[1]), float(key[2]), int(key[3]))
        h = int(key[4]) if len(key) == 5 else TIERED_HORIZON
        return tau1, tau2, tau_e, q_e, h
    raise ValueError(f"tiered grid key must be (τ₁, τ₂, τ_e, q_e[, h]); got {key!r}")


def select_best_tiered(results: dict) -> TieredKey:
    """Pick the tiered grid point with the highest mean return on the tune set.

    Ties resolve to HIGHER thresholds — lexicographically on (τ₁, τ₂, τ_e),
    ∞ counting as the highest — then LOWER q_e, then LOWER h: the more
    conservative rule wins when returns are equal. `results` maps a
    (τ₁, τ₂, τ_e, q_e[, h]) key to a `run_eval` output (``d["mean"]["return"]``)
    or any mapping with a top-level ``"return"``; missing / non-finite returns
    are ignored. Always returns a 5-tuple.
    """
    scored: list[tuple[float, float, float, float, int, int]] = []
    for key, res in results.items():
        if "mean" in res and isinstance(res["mean"], dict):
            val = res["mean"].get("return")
        else:
            val = res.get("return")
        if val is None:
            continue
        val = float(val)
        if not np.isfinite(val):
            continue
        tau1, tau2, tau_e, q_e, h = _tiered_key(key)
        scored.append((val, tau1, tau2, tau_e, -q_e, -h))
    if not scored:
        raise ValueError("select_best_tiered: no finite mean return in results")
    best = max(scored)
    return best[1], best[2], best[3], -best[4], -best[5]
