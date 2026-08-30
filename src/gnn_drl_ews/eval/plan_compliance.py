"""Plan-compliance metric for the autoresearch loop's eval harness.

Definition (per notes/AUTORESEARCH.md Decision 3 + Phase 1.2):

    compliance = mandates_fired_within_window / total_mandates

Obligation detection — `trigger` (wave 2, REWARD_V2_DESIGN.md §8):

  "threshold" (default) — a mandate's obligation is triggered ONCE per
      episode, at the first step t whose trajectory entry carries a
      `forecast_tide` (cm ZMPS, the scalar state the agent acted on) that is
      >= the plan threshold for that mandate (issue_alert: alert_tide,
      full_evacuation: full_evac). This mirrors the env's mandate state
      machine (`plan.mandate_mode: enforced | shaped`) and is independent of
      legality / resources — the frozen code's mask-based detection never
      recorded an obligation once full_evacuation had become illegal for lack
      of budget, which made compliance vacuous exactly when it mattered.
      If NO entry carries `forecast_tide`, detection falls back to "mask".
  "mask" — the pre-wave-2 rule: a mandate is triggered at step t when its
      action becomes legal at t but was not legal at t-1 (or at t=0 when
      already legal). Multiple triggers per mandate are possible.

Satisfaction. An obligation triggered at t is *fired on time* if the
mandate's action_id appears in the trajectory at any step in
[t, t + COMPLIANCE_K + action.latency], OR the env reports that it
auto-applied the mandate: a trajectory entry with a `mandates_auto` list
containing the mandate id (env `info["mandates_auto"]`, `plan.mandate_mode:
enforced`) satisfies that mandate wherever it appears. `mode="enforced"`
additionally treats every obligation as satisfied by construction (the env
guarantees the effect), so the metric is 1.0 whenever obligations exist.

If no mandate is triggered in the episode (e.g., a low-severity window
where forecast tide never crosses the alert threshold), the metric
returns 1.0 (vacuously compliant).

Trajectory contract (what run_eval records per step, BEFORE stepping):
    "mask"          required — legality vector the agent saw
    "action_id" /
    "action_idx"    the action chosen
    "forecast_tide" optional — state["forecast_tide"] the agent saw (threshold mode)
    "mandates_auto" optional — info["mandates_auto"] of the env step (ids auto-applied)

Why this definition. The env hard-masks illegal actions at sample time
(plan/mask.py compute_mask), so "agent stayed in mask" is trivially
1.0 — useless as a metric. The compliance signal that matters for a
plan-conditioned policy is the inverse: did the agent act on the
plan's mandatory triggers, on time?

Mandate set rationale (PCE-grounded, hardcoded — the YAML schema does
not carry a `mandatory:` flag):
  - issue_alert      PCE §4.1.4.9 (Sindaco MUST alert when forecast
                     tide >= alert threshold).
  - full_evacuation  PCE §4.1.5.7 (Sindaco MUST order full evac when
                     forecast tide >= full_evac threshold; cedimento
                     difese a mare).

Other plan actions (monitor, deploy_sandbags, close_road, open_shelter,
assisted_evacuation) are PERMITTED under their preconditions but not
strictly mandated by the PCE. They contribute to mean episodic return,
not to plan-compliance.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..plan.loader import Plan


MANDATE_ACTIONS: frozenset[str] = frozenset({"issue_alert", "full_evacuation"})
COMPLIANCE_K: int = 2  # base window: observation cycles of perceived-then-acted latency
# Plan threshold that triggers each mandate's obligation (threshold mode).
# Mirrors `gnn_drl_ews.env.MANDATE_THRESHOLDS`.
MANDATE_THRESHOLDS: dict[str, str] = {
    "issue_alert": "alert_tide",
    "full_evacuation": "full_evac",
}
TRIGGER_MODES = ("threshold", "mask")
MANDATE_MODES = ("enforced", "shaped", "legacy")


def compliance(
    trajectory: list[dict[str, Any]],
    plan: Plan,
    mandate_actions: Iterable[str] | None = None,
    k_steps: int = COMPLIANCE_K,
    *,
    trigger: str = "threshold",
    mode: str | None = None,
) -> float:
    """Compute the plan-compliance score for one episode trajectory.

    Each trajectory entry MUST contain:
        - "mask": iterable of bools, length plan.action_count, in plan.actions order.
                  May be a torch.BoolTensor, np.ndarray, or list[bool].
    Each entry SHOULD contain one of:
        - "action_id": str — the action_id chosen at this step.
        - "action_idx": int — position into plan.actions.
    Steps with neither contribute no-op (no mandate satisfied at that step).
    Each entry MAY contain:
        - "forecast_tide": float — the scalar state the agent acted on
                  (threshold-mode obligation detection; module docstring).
        - "mandates_auto": list[str] — mandate ids the env auto-applied at
                  that step (satisfies the obligation regardless of the agent).

    Args:
        trajectory: list of per-step records, length T.
        plan: loaded Plan object (for action_ids, thresholds and per-action latency).
        mandate_actions: action_ids treated as mandates. Defaults to MANDATE_ACTIONS.
        k_steps: base compliance window (added to per-action latency).
        trigger: "threshold" (default; falls back to "mask" when no entry
            carries `forecast_tide`) or "mask" (pre-wave-2 behaviour).
        mode: env `plan.mandate_mode` this trajectory was produced under, or
            None. "legacy" forces trigger="mask"; "enforced" treats every
            obligation as satisfied by construction.

    Returns:
        compliance score in [0, 1]. Returns 1.0 if no mandates were triggered.

    Raises:
        KeyError: if a trajectory step lacks a 'mask', or if a mandate is not
                  in plan.actions.
        ValueError: if a 'mask' has the wrong length, or `trigger` / `mode`
                  is not recognised.
    """
    if trigger not in TRIGGER_MODES:
        raise ValueError(f"trigger must be one of {TRIGGER_MODES}, got {trigger!r}")
    if mode is not None and mode not in MANDATE_MODES:
        raise ValueError(f"mode must be one of {MANDATE_MODES} or None, got {mode!r}")
    if mode == "legacy":
        trigger = "mask"

    if mandate_actions is None:
        mandate_actions = MANDATE_ACTIONS
    mandate_set = set(mandate_actions)

    if not trajectory:
        return 1.0

    action_ids = plan.action_ids
    action_idx_by_id = {aid: i for i, aid in enumerate(action_ids)}

    sorted_mandates = sorted(mandate_set)
    mandate_indices: list[int] = []
    for mid in sorted_mandates:
        if mid not in action_idx_by_id:
            raise KeyError(
                f"Mandate '{mid}' not found in plan.actions. "
                f"Plan actions: {action_ids}"
            )
        mandate_indices.append(action_idx_by_id[mid])

    step_action_ids = _normalise_action_ids(trajectory, action_ids)
    T = len(trajectory)
    # Validates the masks (required key) even in threshold mode.
    mask_table = _extract_mandate_mask_table(trajectory, mandate_indices, len(action_ids))

    forecasts = _extract_forecast_tides(trajectory)
    use_threshold = trigger == "threshold" and any(f is not None for f in forecasts)

    triggers: list[tuple[int, str]] = []
    if use_threshold:
        # One-shot per mandate: first step whose forecast crosses the threshold.
        for mid in sorted_mandates:
            thr_name = MANDATE_THRESHOLDS.get(mid)
            if thr_name is None or thr_name not in plan.thresholds:
                continue  # no numeric trigger for this mandate -> never obliged
            thr = float(plan.thresholds[thr_name])
            for t, f in enumerate(forecasts):
                if f is not None and f >= thr:
                    triggers.append((t, mid))
                    break
    else:
        # Mask transitions: false->true, plus True at t=0.
        for j, mid in enumerate(sorted_mandates):
            for t in range(T):
                now_legal = bool(mask_table[t, j])
                prev_legal = bool(mask_table[t - 1, j]) if t > 0 else False
                if now_legal and not prev_legal:
                    triggers.append((t, mid))

    if not triggers:
        return 1.0

    auto_applied = _extract_auto_applied(trajectory)

    n_satisfied = 0
    for trigger_t, mid in triggers:
        if mode == "enforced" or mid in auto_applied:
            n_satisfied += 1
            continue
        action = plan.action_by_id(mid)
        window_end = min(T - 1, trigger_t + k_steps + action.latency)
        for t_check in range(trigger_t, window_end + 1):
            if step_action_ids[t_check] == mid:
                n_satisfied += 1
                break

    return n_satisfied / len(triggers)


def _normalise_action_ids(trajectory: list[dict[str, Any]],
                          action_ids: list[str]) -> list[str | None]:
    """Coerce per-step action records to action_id strings (or None)."""
    out: list[str | None] = []
    for entry in trajectory:
        if "action_id" in entry and entry["action_id"] is not None:
            out.append(str(entry["action_id"]))
            continue
        if "action_idx" in entry and entry["action_idx"] is not None:
            ai = int(entry["action_idx"])
            out.append(action_ids[ai] if 0 <= ai < len(action_ids) else None)
            continue
        out.append(None)
    return out


def _extract_forecast_tides(trajectory: list[dict[str, Any]]) -> list[float | None]:
    """Per-step `forecast_tide` (None where absent / non-numeric)."""
    out: list[float | None] = []
    for entry in trajectory:
        v = entry.get("forecast_tide")
        try:
            out.append(None if v is None else float(v))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _extract_auto_applied(trajectory: list[dict[str, Any]]) -> set[str]:
    """Union of every entry's `mandates_auto` list (env-enforced mandates)."""
    out: set[str] = set()
    for entry in trajectory:
        ids = entry.get("mandates_auto")
        if ids:
            out.update(str(x) for x in ids)
    return out


def _extract_mandate_mask_table(
    trajectory: list[dict[str, Any]],
    mandate_indices: list[int],
    action_count: int,
) -> np.ndarray:
    """Return a (T, n_mandates) bool array of mandate-action legality per step."""
    T = len(trajectory)
    table = np.zeros((T, len(mandate_indices)), dtype=bool)
    for t, entry in enumerate(trajectory):
        if "mask" not in entry:
            raise KeyError(f"Trajectory step {t} is missing 'mask'.")
        m_arr = np.asarray(entry["mask"], dtype=bool).reshape(-1)
        if m_arr.shape[0] != action_count:
            raise ValueError(
                f"Trajectory step {t} mask has length {m_arr.shape[0]}; "
                f"expected plan.action_count={action_count}."
            )
        for j, mi in enumerate(mandate_indices):
            table[t, j] = bool(m_arr[mi])
    return table
