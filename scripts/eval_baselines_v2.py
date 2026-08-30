#!/usr/bin/env python
"""Reward-v2 baseline table (REWARD_V2_DESIGN.md §3, §5, §8).

For each windows CSV evaluate, under the SAME reward and mask as the learned
policy:

    all_monitor, evacuate_asap, pce_strict, pce_extended,
    one policy per (τ, q, h, action) in STATIC_TRIGGER_GRID (300 points):
        τ ∈ {60..150} step 10 (cm), q ∈ {1..5} = max firings of the
        discretionary action per episode, h ∈ {1, 12} = forecast horizon the
        trigger reads, action ∈ {assisted_evacuation, deploy_sandbags, both}
        static_trigger_t<τ>_q<q>_h<h>   assisted evacuation (legacy names, unchanged)
        static_sandbag_t<τ>_q<q>_h<h>   deploy_sandbags
        static_both_t<τ>_q<q>_h<h>      sandbags first (≤ q), then assisted evacuation (≤ q)

and, with `--tiered` (default on; `--no-tiered` to skip), the tiered static
comparator grid TIERED_STATIC_GRID (175 points; STATUS
[ccai-v2-instance-B-prereg-v2] §5):
        static_tiered_t<τ1>_<τ2>_e<τe>_q<qe>_h12   first sandbag at τ1, second at
        τ2 (>= τ1, "inf" = never), assisted evacuation at τe ("inf" = never), at
        most qe per episode, all on the 12-h forecast maximum

and write `<out>/<setname>/<policy>.json` (full run_eval output) plus a
markdown table `<out>/<setname>/table.md` with the normalised AND the
absolute person-hour metrics (harm_person_hours = harm_ph × P, etc.).

When two or more CSVs are given, the FIRST is the tune set: the best
(τ, q, h, action) (highest mean return; ties -> higher τ, then lower q, then
lower h, then action order evacuation < sandbags < both) is selected there
and that single policy is reported on every other set as
`static_trigger_tuned` — the tune-selected static trigger the learned policy
must beat (not an oracle: it is selected on tune, reported on test).
Likewise the best tiered point (ties -> higher thresholds) is reported as
`static_tiered_tuned`, and `static_reference` = whichever of the two
tune-selected rules has the HIGHER tune return (exact tie -> one-threshold):
the paired-test reference for instance B, declared in the pre-registration.
`<out>/tuned_trigger.json` records the selections (`selected` carries
tau_cm / q / h / action / name; `selected_tiered` carries tau1 / tau2 / tau_e /
q_e / h / name; `reference` names the family and the tune returns of both
candidates); each reported set also gets `static_trigger_tuned.json`,
`static_tiered_tuned.json` and `static_reference.json` with the same blocks.

Replicas: with `hazards.forecast_error.replicas: true` (instance B) pass
`--k-seeds K` — run_eval's k index feeds the emulator seed, so each window is
evaluated on K forecast replicas shared across policies; run_eval's
`per_window` averages over ALL episodes of a window (k × n_rollouts), i.e. the
replica-averaged per-window value used by the window bootstrap.

Usage:
    python scripts/eval_baselines_v2.py \
        --config configs/lido_real.yaml \
        --windows data/eval/tune.csv --windows data/eval/test.csv \
        --out-dir runs/baselines_v2

    # subset of policies (names, or the family keywords `fixed` / `static_trigger`)
    python scripts/eval_baselines_v2.py ... --policies all_monitor,evacuate_asap,static_trigger

    # restrict the action axis of the grid (default: all three families)
    python scripts/eval_baselines_v2.py ... --actions deploy_sandbags both

    # instance B: 5 forecast replicas per window, reduced one-threshold grid
    python scripts/eval_baselines_v2.py --config configs/lido_real_B.yaml \
        --windows data/eval/tune.csv --windows data/eval/test.csv \
        --out-dir runs/baselines_v2_B --horizons 12 --max-evacs 2 --k-seeds 5 --n-rollouts 1

The env is deterministic in named_event mode (instance A), so k_seeds=1,
n_rollouts=1 there; under the instance-B emulator k_seeds = forecast replicas.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.baselines.rule_based import (  # noqa: E402
    STATIC_TRIGGER_ACTIONS,
    STATIC_TRIGGER_GRID,
    STATIC_TRIGGER_HORIZONS,
    STATIC_TRIGGER_QS,
    STATIC_TRIGGER_TAUS,
    TIERED_HORIZON,
    TIERED_STATIC_GRID,
    build_all_monitor_policy_fn,
    build_evacuate_asap_policy_fn,
    build_pce_extended_heuristic_policy_fn,
    build_rule_based_policy_fn,
    build_static_trigger_policy_fn,
    build_tiered_static_policy_fn,
    select_best_static_trigger,
    select_best_tiered,
    static_trigger_name,
    tiered_static_name,
)
from gnn_drl_ews.config import load_config  # noqa: E402
from gnn_drl_ews.eval.run_eval import json_safe, run_eval  # noqa: E402
from gnn_drl_ews.plan import load_plan  # noqa: E402


GridKey = tuple[float, int, int, str]   # (τ cm, q, h, action)
TieredKey = tuple[float, float, float, int, int]   # (τ1, τ2, τ_e, q_e, h)

FIXED_POLICY_NAMES: tuple[str, ...] = ("all_monitor", "evacuate_asap", "pce_strict", "pce_extended")
TUNED_NAME = "static_trigger_tuned"
TIERED_TUNED_NAME = "static_tiered_tuned"
REFERENCE_NAME = "static_reference"
# `--policies` tokens that select the whole tiered grid.
TIERED_FAMILY_TOKENS: frozenset[str] = frozenset({"tiered", "static_tiered"})
# `--policies` family tokens -> the action families they select from the grid.
GRID_FAMILY_TOKENS: dict[str, tuple[str, ...]] = {
    "static": STATIC_TRIGGER_ACTIONS,
    "static_trigger": STATIC_TRIGGER_ACTIONS,       # whole grid (legacy meaning)
    "static_evac": ("assisted_evacuation",),
    "static_sandbag": ("deploy_sandbags",),
    "static_both": ("both",),
}
# `--actions` accepts the canonical action ids plus these short aliases.
ACTION_ALIASES: dict[str, str] = {
    "assisted_evacuation": "assisted_evacuation", "evacuation": "assisted_evacuation", "evac": "assisted_evacuation",
    "deploy_sandbags": "deploy_sandbags", "sandbags": "deploy_sandbags", "sandbag": "deploy_sandbags",
    "both": "both",
}

TABLE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    # (metric key, header, format)
    ("success", "success", "{:.3f}"),
    ("harm_ph", "harm_ph", "{:.3f}"),
    ("harm_person_hours", "harm_person_h", "{:,.0f}"),
    ("displaced_ph", "displaced_ph", "{:.3f}"),
    ("displaced_person_hours", "displaced_person_h", "{:,.0f}"),
    ("peak_unsafe_pop", "peak_unsafe_pop", "{:,.0f}"),
    ("return", "return", "{:.3f}"),
    ("plan_compliance", "compliance", "{:.3f}"),
    ("mandates_auto", "mandates_auto", "{:.2f}"),
    ("evac_lead_h", "evac_lead_h", "{:.2f}"),
)


def _fixed_policies(plan) -> dict[str, Callable]:
    return {
        "all_monitor": build_all_monitor_policy_fn(plan),
        "evacuate_asap": build_evacuate_asap_policy_fn(plan),
        "pce_strict": build_rule_based_policy_fn(plan),
        "pce_extended": build_pce_extended_heuristic_policy_fn(plan),
    }


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=2, allow_nan=False)


def _fmt(value: float | None, fmt: str) -> str:
    return "—" if value is None else fmt.format(value)


def _norm_key(key) -> GridKey:
    """(τ, q, h[, action]) -> canonical (float, int, int, str); a 3-tuple is the
    legacy evacuation family."""
    if len(key) == 3:
        return float(key[0]), int(key[1]), int(key[2]), "assisted_evacuation"
    tau, q, h, action = key
    return float(tau), int(q), int(h), str(action)


def _grid_label(key: GridKey) -> str:
    tau, q, h, action = _norm_key(key)
    return f"τ={int(round(tau))}, q={int(q)}, h={int(h)}, action={action}"


def _key_fields(key: GridKey) -> dict:
    """The JSON fields every grid-point / tuned output carries."""
    tau, q, h, action = _norm_key(key)
    return {"evac_trigger_cm": tau, "max_assisted_evacs": q, "horizon": h, "action": action}


def normalise_actions(spec: Iterable[str] | None) -> tuple[str, ...]:
    """`--actions` (repeatable / comma-separated, aliases allowed) -> canonical
    action ids in STATIC_TRIGGER_ACTIONS order; None/empty = all three."""
    if not spec:
        return tuple(STATIC_TRIGGER_ACTIONS)
    chosen: set[str] = set()
    for item in spec:
        for tok in str(item).split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if tok == "all":
                chosen.update(STATIC_TRIGGER_ACTIONS)
                continue
            if tok not in ACTION_ALIASES:
                raise ValueError(f"--actions: unknown action {tok!r}; expected one of "
                                 f"{sorted(ACTION_ALIASES)}")
            chosen.add(ACTION_ALIASES[tok])
    return tuple(a for a in STATIC_TRIGGER_ACTIONS if a in chosen) or tuple(STATIC_TRIGGER_ACTIONS)


# ---------------------------------------------------------------------------
# Policy selection (--policies)
# ---------------------------------------------------------------------------

def parse_policy_filter(spec: Iterable[str] | None) -> set[str] | None:
    """Normalise `--policies` (repeatable and/or comma-separated) to a set of
    tokens; None = everything. Tokens: a fixed policy name, `fixed` (all four),
    `static_trigger` / `static` (the whole grid), `static_evac` /
    `static_sandbag` / `static_both` (one action family), a grid point name
    (`static_trigger_t<τ>_q<q>_h<h>`, `static_sandbag_…`, `static_both_…`),
    or `static_trigger_tuned`."""
    if not spec:
        return None
    tokens: set[str] = set()
    for item in spec:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                tokens.add(tok)
    return tokens or None


def _wanted_fixed(filter_: set[str] | None) -> list[str]:
    if filter_ is None or "all" in filter_:
        return list(FIXED_POLICY_NAMES)
    if "fixed" in filter_:
        return list(FIXED_POLICY_NAMES)
    return [n for n in FIXED_POLICY_NAMES if n in filter_]


def _wanted_grid(filter_: set[str] | None, grid: tuple[GridKey, ...]) -> list[GridKey]:
    if filter_ is None or "all" in filter_:
        return list(grid)
    families: set[str] = set()
    for tok in filter_:
        families.update(GRID_FAMILY_TOKENS.get(tok, ()))
    return [k for k in grid if _norm_key(k)[3] in families or static_trigger_name(*k) in filter_]


def _wants_tuned(filter_: set[str] | None) -> bool:
    return (filter_ is None or "all" in filter_ or TUNED_NAME in filter_
            or any(tok in GRID_FAMILY_TOKENS for tok in filter_))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _table_block(title: str, rows: list[tuple[str, dict]]) -> list[str]:
    header = ["policy"] + [h for _, h, _ in TABLE_COLUMNS] + ["n_lead"]
    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
    ]
    for name, out in rows:
        m = out["mean"]
        cells = [name] + [_fmt(m.get(key), fmt) for key, _, fmt in TABLE_COLUMNS]
        cells.append(str(out.get("n_valid", {}).get("evac_lead_h", "")))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _sorted_by_return(rows: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    return sorted(
        rows,
        key=lambda r: (-(r[1]["mean"].get("return") if r[1]["mean"].get("return") is not None else float("-inf")), r[0]),
    )


def render_table(
    rows: list[tuple[str, dict]],
    set_name: str,
    n_windows: int,
    grid_rows: list[tuple[str, dict]] | None = None,
    total_population: float | None = None,
    tiered_rows: list[tuple[str, dict]] | None = None,
    k_seeds: int = 1,
    n_rollouts: int = 1,
) -> str:
    """rows: [(policy_name, run_eval output)] for the headline block;
    grid_rows: the full static-trigger grid (rendered sorted by mean return,
    best first); tiered_rows: the tiered comparator grid (same rendering).
    Returns the markdown document."""
    lines = [
        f"# Baselines v2 — {set_name} ({n_windows} windows, k_seeds={int(k_seeds)}, n_rollouts={int(n_rollouts)})",
        "",
    ]
    if total_population is not None:
        lines += [f"P (total population) = {total_population:,.0f}; absolute columns = normalised × P.", ""]
    if int(k_seeds) * int(n_rollouts) > 1:
        lines += [f"Each window is averaged over {int(k_seeds) * int(n_rollouts)} episodes "
                  f"({int(k_seeds)} seeds / forecast replicas × {int(n_rollouts)} rollouts) before the set mean.", ""]
    lines += _table_block("Headline policies", rows)
    if grid_rows:
        ordered = _sorted_by_return(grid_rows)
        lines += _table_block(f"Static-trigger grid ({len(ordered)} policies, sorted by mean return)", ordered)
    if tiered_rows:
        ordered = _sorted_by_return(tiered_rows)
        lines += _table_block(f"Tiered static grid ({len(ordered)} policies, sorted by mean return)", ordered)
    lines += [
        "success = 1 iff harm_ph == 0 (zero modeled exposure at any hour); harm_ph / displaced_ph in "
        "population-hours (fraction of P × hours); harm_person_h / displaced_person_h = × P (person-hours); "
        "peak_unsafe_pop = persons exposed at the worst hour; mandates_auto = mandate effects the env "
        "auto-applied per episode (enforced mandate mode; — if the env does not report it); "
        "evac_lead_h = first_flood_step − first_evac_step, averaged over the n_lead episodes where both exist. "
        "static_trigger_t<τ>_q<q>_h<h>: assisted evacuation when the h-hour forecast >= τ cm, at most q per episode; "
        "static_sandbag_t<τ>_q<q>_h<h>: deploy_sandbags on the same trigger, at most q per episode; "
        "static_both_t<τ>_q<q>_h<h>: sandbags first (at most q), then assisted evacuation (at most q). "
        "static_tiered_t<τ1>_<τ2>_e<τe>_q<qe>_h12: first sandbag when the 12-h forecast max >= τ1, second when "
        ">= τ2 (inf = never), assisted evacuation when >= τe (inf = never), at most qe per episode. "
        "PCE mandates (issue_alert, full_evacuation) fire at their plan thresholds in every family "
        "(masked out of the action set when plan.mask_mandates_when_enforced is on — the env applies them). "
        "static_reference = the tune-selected rule (one-threshold or tiered) with the higher tune return.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation of one set
# ---------------------------------------------------------------------------

def evaluate_set(
    cfg: dict,
    plan,
    windows_csv: Path,
    out_dir: Path,
    *,
    grid: tuple[GridKey, ...] | list[GridKey],
    k_seeds: int,
    n_rollouts: int,
    tuned: GridKey | None = None,
    policy_filter: set[str] | None = None,
    tiered_grid: tuple[TieredKey, ...] | list[TieredKey] = (),
    tiered_tuned: TieredKey | None = None,
    reference: dict | None = None,
) -> tuple[dict[str, dict], dict[GridKey, dict], dict[TieredKey, dict]]:
    """Evaluate every requested baseline on one windows CSV; returns
    (by_policy, by_grid_key, by_tiered_key). `reference` (from
    `choose_reference`) names which tuned rule is reported as
    `static_reference` on a report set."""
    set_name = windows_csv.stem
    set_dir = out_dir / set_name
    set_dir.mkdir(parents=True, exist_ok=True)
    env_cache: dict = {}  # shared across policies: named_event envs are deterministic

    by_policy: dict[str, dict] = {}
    rows: list[tuple[str, dict]] = []
    grid_rows: list[tuple[str, dict]] = []
    tiered_rows: list[tuple[str, dict]] = []

    def _run(name: str, fn: Callable, extra: dict | None = None) -> dict:
        t0 = time.time()
        out = run_eval(
            checkpoint_path=None,
            config=cfg,
            holdout_csv=windows_csv,
            k_seeds=k_seeds,
            n_rollouts=n_rollouts,
            policy_fn=fn,
            env_cache=env_cache,
        )
        out["policy"] = name
        out["windows_csv"] = str(windows_csv)
        if extra:
            out.update(extra)
        _write_json(set_dir / f"{name}.json", out)
        m = out["mean"]
        print(
            f"  [{set_name}] {name:<28} {time.time() - t0:5.1f}s  "
            f"success={_fmt(m['success'], '{:.3f}')} harm_ph={_fmt(m['harm_ph'], '{:.3f}')} "
            f"harm_person_h={_fmt(m.get('harm_person_hours'), '{:,.0f}')} "
            f"displaced_ph={_fmt(m['displaced_ph'], '{:.3f}')} return={_fmt(m['return'], '{:.3f}')} "
            f"compliance={_fmt(m['plan_compliance'], '{:.3f}')}",
            flush=True,
        )
        return out

    fixed = _fixed_policies(plan)
    for name in _wanted_fixed(policy_filter):
        out = _run(name, fixed[name])
        by_policy[name] = out
        rows.append((name, out))

    by_key: dict[GridKey, dict] = {}
    for raw_key in _wanted_grid(policy_filter, tuple(grid)):
        key = _norm_key(raw_key)
        name = static_trigger_name(*key)
        out = _run(name, build_static_trigger_policy_fn(plan, *key), _key_fields(key))
        by_policy[name] = out
        by_key[key] = out
        grid_rows.append((name, out))

    by_tiered: dict[TieredKey, dict] = {}
    for raw_key in _wanted_tiered(policy_filter, tuple(tiered_grid)):
        key = _norm_tiered_key(raw_key)
        name = tiered_static_name(*key)
        out = _run(name, build_tiered_static_policy_fn(plan, *key), _tiered_key_fields(key))
        by_policy[name] = out
        by_tiered[key] = out
        tiered_rows.append((name, out))

    if tuned is not None and _wants_tuned(policy_filter):
        key = _norm_key(tuned)
        src = by_key.get(key)
        if src is None:  # tuned point not in this set's grid — evaluate it explicitly
            src = _run(static_trigger_name(*key), build_static_trigger_policy_fn(plan, *key), _key_fields(key))
        tuned_out = dict(src)
        tuned_out["policy"] = TUNED_NAME
        tuned_out.update(_key_fields(key))
        tuned_out["selected"] = _selected_block(key)
        tuned_out["tuned_on"] = "first --windows set"
        _write_json(set_dir / f"{TUNED_NAME}.json", tuned_out)
        by_policy[TUNED_NAME] = tuned_out
        rows.append((f"{TUNED_NAME} ({_grid_label(key)})", tuned_out))

    if tiered_tuned is not None and _wants_tiered_tuned(policy_filter):
        tkey = _norm_tiered_key(tiered_tuned)
        src = by_tiered.get(tkey)
        if src is None:
            src = _run(tiered_static_name(*tkey), build_tiered_static_policy_fn(plan, *tkey), _tiered_key_fields(tkey))
        tiered_out = dict(src)
        tiered_out["policy"] = TIERED_TUNED_NAME
        tiered_out.update(_tiered_key_fields(tkey))
        tiered_out["selected_tiered"] = _selected_tiered_block(tkey)
        tiered_out["tuned_on"] = "first --windows set"
        _write_json(set_dir / f"{TIERED_TUNED_NAME}.json", tiered_out)
        by_policy[TIERED_TUNED_NAME] = tiered_out
        rows.append((f"{TIERED_TUNED_NAME} ({_tiered_label(tkey)})", tiered_out))

    if reference is not None and _wants_reference(policy_filter):
        src_name = TUNED_NAME if reference["family"] == "one_threshold" else TIERED_TUNED_NAME
        src = by_policy.get(src_name)
        if src is not None:
            ref_out = dict(src)
            ref_out["policy"] = REFERENCE_NAME
            ref_out["reference"] = dict(reference)
            _write_json(set_dir / f"{REFERENCE_NAME}.json", ref_out)
            by_policy[REFERENCE_NAME] = ref_out
            rows.append((f"{REFERENCE_NAME} ({reference['family']}: {reference['name']})", ref_out))

    if not by_policy:
        print(f"  [{set_name}] no policies selected by --policies; nothing written", flush=True)
        return by_policy, by_key, by_tiered

    first = next(iter(by_policy.values()))
    n_windows = int(first["n_windows"])
    P = _total_population_of(first)
    table = render_table(rows, set_name, n_windows, grid_rows=grid_rows, total_population=P,
                         tiered_rows=tiered_rows, k_seeds=k_seeds, n_rollouts=n_rollouts)
    (set_dir / "table.md").write_text(table, encoding="utf-8")
    return by_policy, by_key, by_tiered


def _total_population_of(out: dict) -> float | None:
    """P as implied by the per-episode absolute/normalised pair (all windows
    share the pinned graph, so P is a constant)."""
    for r in out.get("per_episode", []):
        a, n = r.get("harm_person_hours"), r.get("harm_ph")
        if a is not None and n not in (None, 0.0):
            return float(a) / float(n)
        a, n = r.get("displaced_person_hours"), r.get("displaced_ph")
        if a is not None and n not in (None, 0.0):
            return float(a) / float(n)
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _selected_block(key: GridKey) -> dict:
    tau, q, h, action = _norm_key(key)
    return {"tau_cm": tau, "q": q, "h": h, "action": action, "name": static_trigger_name(tau, q, h, action)}


# ---------------------------------------------------------------------------
# Tiered comparator helpers
# ---------------------------------------------------------------------------

def _norm_tiered_key(key) -> TieredKey:
    """(τ1, τ2, τ_e, q_e[, h]) -> canonical 5-tuple (h defaults to 12)."""
    tau1, tau2, tau_e, q_e = float(key[0]), float(key[1]), float(key[2]), int(key[3])
    h = int(key[4]) if len(key) == 5 else int(TIERED_HORIZON)
    return tau1, tau2, tau_e, q_e, h


def _tau_str(x: float) -> str:
    return "inf" if x == float("inf") else str(int(round(x)))


def _tiered_label(key: TieredKey) -> str:
    tau1, tau2, tau_e, q_e, h = _norm_tiered_key(key)
    return f"τ1={_tau_str(tau1)}, τ2={_tau_str(tau2)}, τe={_tau_str(tau_e)}, qe={q_e}, h={h}"


def _tiered_key_fields(key: TieredKey) -> dict:
    """JSON fields every tiered grid-point / tuned output carries (∞ -> null,
    the JSON writer refuses inf; `..._never` flags make it explicit)."""
    tau1, tau2, tau_e, q_e, h = _norm_tiered_key(key)
    return {
        "family": "tiered",
        "tau1_cm": tau1,
        "tau2_cm": None if tau2 == float("inf") else tau2,
        "tau2_never": tau2 == float("inf"),
        "tau_e_cm": None if tau_e == float("inf") else tau_e,
        "tau_e_never": tau_e == float("inf"),
        "q_e": q_e,
        "horizon": h,
    }


def _selected_tiered_block(key: TieredKey) -> dict:
    tau1, tau2, tau_e, q_e, h = _norm_tiered_key(key)
    block = _tiered_key_fields(key)
    block["name"] = tiered_static_name(tau1, tau2, tau_e, q_e, h)
    return block


def _wanted_tiered(filter_: set[str] | None, grid: tuple[TieredKey, ...] | list[TieredKey]) -> list[TieredKey]:
    if filter_ is None or "all" in filter_ or filter_ & TIERED_FAMILY_TOKENS:
        return list(grid)
    return [k for k in grid if tiered_static_name(*k) in filter_]


def _wants_tiered_tuned(filter_: set[str] | None) -> bool:
    return (filter_ is None or "all" in filter_ or TIERED_TUNED_NAME in filter_
            or bool(filter_ & TIERED_FAMILY_TOKENS))


def _wants_reference(filter_: set[str] | None) -> bool:
    return filter_ is None or "all" in filter_ or REFERENCE_NAME in filter_


def choose_reference(
    one_threshold: tuple[str, float | None] | None,
    tiered: tuple[str, float | None] | None,
) -> dict | None:
    """The paired-test reference for instance B (prereg-v2 §5): whichever
    tune-selected rule — (name, mean tune return) pairs — has the HIGHER tune
    return; an exact tie goes to the one-threshold rule (the pre-existing,
    simpler comparator). None when neither candidate exists."""
    cands: dict[str, tuple[str, float | None]] = {}
    if one_threshold is not None:
        cands["one_threshold"] = one_threshold
    if tiered is not None:
        cands["tiered"] = tiered
    if not cands:
        return None
    def _score(item):
        fam, (_name, ret) = item
        r = float("-inf") if ret is None else float(ret)
        return (r, 1 if fam == "one_threshold" else 0)
    fam, (name, ret) = max(cands.items(), key=_score)
    return {
        "family": fam,
        "name": name,
        "tune_return": ret,
        "candidates": {f: {"name": n, "tune_return": r} for f, (n, r) in cands.items()},
        "rule": ("the tune-selected rule (one-threshold vs tiered) with the higher mean tune return; "
                 "exact tie -> one-threshold"),
    }


def build_grid(taus: Iterable[float], qs: Iterable[int], horizons: Iterable[int],
               actions: Iterable[str] = STATIC_TRIGGER_ACTIONS) -> tuple[GridKey, ...]:
    """(τ, q, h, action) grid; action is the OUTER loop (as in
    rule_based.STATIC_TRIGGER_GRID, so the legacy evacuation family comes first)."""
    taus, qs, horizons = list(taus), list(qs), list(horizons)
    return tuple((float(t), int(q), int(h), str(a))
                 for a in actions for t in taus for q in qs for h in horizons)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "lido_eval_holdout.yaml"))
    ap.add_argument("--windows", action="append", required=True,
                    help="windows CSV (start_iso, peak_cm, bin). Repeatable; the FIRST is the tune set.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "baselines_v2"))
    ap.add_argument("--k-seeds", type=int, default=1)
    ap.add_argument("--n-rollouts", type=int, default=1)
    ap.add_argument("--triggers", type=float, nargs="+", default=list(STATIC_TRIGGER_TAUS),
                    help="static-trigger τ grid in cm (default 60..150 step 10)")
    ap.add_argument("--max-evacs", type=int, nargs="+", default=list(STATIC_TRIGGER_QS),
                    help="static-trigger q grid = max assisted evacuations per episode (default 1..5)")
    ap.add_argument("--horizons", type=int, nargs="+", default=list(STATIC_TRIGGER_HORIZONS),
                    help="static-trigger forecast horizons h in hours (default 1 12)")
    ap.add_argument("--actions", nargs="+", default=None,
                    help="static-trigger action families to sweep (repeatable / comma-separated): "
                         "assisted_evacuation (alias evacuation/evac), deploy_sandbags (alias sandbags), "
                         "both. Default: all three.")
    ap.add_argument("--policies", action="append", default=None,
                    help="only run these policies (repeatable / comma-separated): fixed names, "
                         "`fixed`, `static_trigger` (whole grid), `static_evac` / `static_sandbag` / "
                         "`static_both` (one family), a grid-point name (`static_trigger_t<τ>_q<q>_h<h>`, "
                         "`static_sandbag_…`, `static_both_…`), `static_trigger_tuned`, `tiered` / "
                         "`static_tiered` (the tiered grid), a tiered name, `static_tiered_tuned`, "
                         "`static_reference`. Default: everything.")
    ap.add_argument("--tiered", action=argparse.BooleanOptionalAction, default=True,
                    help="also evaluate the tiered static comparator grid (TIERED_STATIC_GRID, 175 points) "
                         "and select / report static_tiered_tuned + static_reference (default: on)")
    args = ap.parse_args(argv)
    try:
        actions = normalise_actions(args.actions)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    plan = load_plan(cfg["plan"]["path"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = [Path(w) for w in args.windows]
    missing = [w for w in windows if not w.exists()]
    if missing:
        print(f"ERROR: windows CSV not found: {[str(m) for m in missing]}", file=sys.stderr)
        return 2
    grid = build_grid(args.triggers, args.max_evacs, args.horizons, actions)
    if grid == STATIC_TRIGGER_GRID:
        pass  # default grid — identical to rule_based.STATIC_TRIGGER_GRID
    tiered_grid: tuple[TieredKey, ...] = tuple(TIERED_STATIC_GRID) if args.tiered else ()
    policy_filter = parse_policy_filter(args.policies)

    print(f"config={args.config}  plan={cfg['plan']['path']}  out={out_dir}", flush=True)
    print(f"sets={[str(w) for w in windows]}  grid: τ={[int(t) for t in args.triggers]} "
          f"q={list(args.max_evacs)} h={list(args.horizons)} actions={list(actions)} "
          f"-> {len(grid)} static policies; tiered grid: {len(tiered_grid)} policies; "
          f"k_seeds={args.k_seeds} n_rollouts={args.n_rollouts}"
          + (f"  policies={sorted(policy_filter)}" if policy_filter else ""), flush=True)

    # ---- tune set (first) ---------------------------------------------------
    tune_csv = windows[0]
    print(f"\n== {tune_csv.stem} (tune) ==", flush=True)
    _, tune_by_key, tune_by_tiered = evaluate_set(
        cfg, plan, tune_csv, out_dir, grid=grid,
        k_seeds=args.k_seeds, n_rollouts=args.n_rollouts, policy_filter=policy_filter,
        tiered_grid=tiered_grid,
    )
    tuned: GridKey | None = None
    tiered_tuned: TieredKey | None = None
    reference: dict | None = None
    selection: dict = {
        "tune_set": str(tune_csv),
        "k_seeds": int(args.k_seeds),
        "n_rollouts": int(args.n_rollouts),
        "reported_on": [str(w) for w in windows[1:]],
    }
    if tune_by_key:
        tuned = select_best_static_trigger(tune_by_key)
        selection.update({
            "selected": _selected_block(tuned),
            "selected_tau_cm": float(tuned[0]),        # legacy key (wave-1 readers)
            "rule": ("argmax mean return over the (τ, q, h, action) grid; ties -> higher τ, then lower q, "
                     "then lower h, then action order assisted_evacuation < deploy_sandbags < both"),
            "grid": {"tau_cm": sorted({k[0] for k in tune_by_key}),
                     "q": sorted({k[1] for k in tune_by_key}),
                     "h": sorted({k[2] for k in tune_by_key}),
                     "action": [a for a in STATIC_TRIGGER_ACTIONS if any(k[3] == a for k in tune_by_key)]},
            "mean_return_by_policy": {static_trigger_name(*k): r["mean"]["return"]
                                      for k, r in sorted(tune_by_key.items(),
                                                         key=lambda kv: (STATIC_TRIGGER_ACTIONS.index(kv[0][3]),
                                                                         kv[0][:3]))},
        })
        print(f"\nselected static trigger on {tune_csv.stem}: {_grid_label(tuned)} "
              f"({static_trigger_name(*tuned)})", flush=True)
    else:
        print("\n(no static-trigger grid evaluated on the tune set; static_trigger_tuned skipped)", flush=True)
    if tune_by_tiered:
        tiered_tuned = select_best_tiered(tune_by_tiered)
        selection.update({
            "selected_tiered": _selected_tiered_block(tiered_tuned),
            "tiered_rule": ("argmax mean return over TIERED_STATIC_GRID (τ1, τ2, τ_e, q_e; h = 12); ties -> "
                            "higher thresholds (τ1, then τ2, then τ_e; inf highest), then lower q_e"),
            "tiered_grid_size": len(tune_by_tiered),
            "mean_return_by_tiered_policy": {tiered_static_name(*k): r["mean"]["return"]
                                             for k, r in sorted(tune_by_tiered.items())},
        })
        print(f"selected tiered rule on {tune_csv.stem}: {_tiered_label(tiered_tuned)} "
              f"({tiered_static_name(*tiered_tuned)})", flush=True)
    if tuned is not None or tiered_tuned is not None:
        one = ((static_trigger_name(*tuned), tune_by_key[_norm_key(tuned)]["mean"].get("return"))
               if tuned is not None else None)
        tie = ((tiered_static_name(*tiered_tuned), tune_by_tiered[_norm_tiered_key(tiered_tuned)]["mean"].get("return"))
               if tiered_tuned is not None else None)
        reference = choose_reference(one, tie)
        selection["reference"] = reference
        print(f"paired-test reference ({reference['family']}): {reference['name']} "
              f"(tune return {reference['tune_return']})", flush=True)
        _write_json(out_dir / "tuned_trigger.json", selection)

    # ---- remaining sets: report the tuned rules + the reference too ----------
    for w in windows[1:]:
        label = f"; {TUNED_NAME} {_grid_label(tuned)}" if tuned else ""
        if tiered_tuned is not None:
            label += f"; {TIERED_TUNED_NAME} {_tiered_label(tiered_tuned)}"
        print(f"\n== {w.stem} (report{label}) ==", flush=True)
        evaluate_set(
            cfg, plan, w, out_dir, grid=grid,
            k_seeds=args.k_seeds, n_rollouts=args.n_rollouts, tuned=tuned,
            policy_filter=policy_filter, tiered_grid=tiered_grid,
            tiered_tuned=tiered_tuned, reference=reference,
        )

    print()
    for w in windows:
        p = out_dir / w.stem / "table.md"
        if p.exists():
            print(p.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
