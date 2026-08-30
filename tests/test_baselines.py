"""Unit tests for the PCE-strict and PCE-extended heuristic baselines.

The strict baseline existed before sweep-v2; this file adds tests for
both, ensuring (a) the strict baseline behaves as documented (mandates
only) and (b) the new heuristic baseline fires the correct discretionary
action under each phase of a synthetic surge.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gnn_drl_ews.baselines.rule_based import (
    build_pce_extended_heuristic_policy_fn,
    build_rule_based_policy_fn,
)
from gnn_drl_ews.plan import load_plan

REPO_ROOT = Path(__file__).resolve().parent.parent
LIDO_PLAN = REPO_ROOT / "plans" / "lido.yaml"


def _plan():
    return load_plan(LIDO_PLAN)


def _all_legal_mask(plan) -> torch.Tensor:
    return torch.ones(plan.action_count, dtype=torch.bool)


def _mask_with(plan, legal_ids: set[str]) -> torch.Tensor:
    return torch.tensor(
        [aid in legal_ids for aid in plan.action_ids],
        dtype=torch.bool,
    )


def _state(forecast_tide: float, preparedness: bool = False) -> dict:
    return {
        "forecast_tide": forecast_tide,
        "preparedness": preparedness,
        "t": 0,
        "T": 24,
        "resources": 5,
    }


# ---------------------------------------------------------------------------
# PCE-strict baseline (regression checks for existing behavior)
# ---------------------------------------------------------------------------

def test_strict_below_alert_returns_monitor():
    plan = _plan()
    fn = build_rule_based_policy_fn(plan)
    rng = np.random.default_rng(0)
    action = fn(None, _state(80.0), _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "monitor"


def test_strict_above_alert_below_full_returns_issue_alert():
    plan = _plan()
    fn = build_rule_based_policy_fn(plan)
    rng = np.random.default_rng(0)
    action = fn(None, _state(120.0), _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "issue_alert"


def test_strict_above_full_returns_full_evacuation():
    plan = _plan()
    fn = build_rule_based_policy_fn(plan)
    rng = np.random.default_rng(0)
    action = fn(None, _state(180.0), _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "full_evacuation"


# ---------------------------------------------------------------------------
# PCE-extended heuristic baseline
# ---------------------------------------------------------------------------

def test_heuristic_below_alert_returns_monitor():
    """In a calm-state mask (no roads inundated, forecast below alert),
    heuristic should pick monitor. The realistic mask excludes close_road
    because close_road's precondition (node.water_level >= flood_threshold)
    is unsatisfied in calm conditions."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    legal = set(plan.action_ids) - {"close_road"}  # no roads flooding
    action = fn(None, _state(80.0), _mask_with(plan, legal), rng)
    assert plan.action_ids[action] == "monitor"


def test_heuristic_full_evac_takes_precedence():
    """At forecast >= full_evac threshold, heuristic must fire full_evacuation
    even when discretionary actions also have triggers satisfied."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    action = fn(None, _state(180.0, preparedness=True), _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "full_evacuation"


def test_heuristic_alert_phase_fires_issue_alert_first():
    """At alert threshold with preparedness=False, mandate (issue_alert)
    takes precedence over discretionary actions."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    action = fn(None, _state(120.0, preparedness=False),
                _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "issue_alert"


def test_heuristic_alert_phase_after_alert_fires_discretionary():
    """Once preparedness is set, the heuristic moves to discretionary
    actions (close_road > assisted_evacuation > open_shelter > sandbags)."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    # forecast=120 (alert phase only, not mid-alert):
    # mandate done, no roads inundated (we'll mask close_road off),
    # below mid-alert (so no assisted_evac), should pick open_shelter.
    legal = set(plan.action_ids) - {"close_road", "issue_alert"}
    mask = _mask_with(plan, legal)
    action = fn(None, _state(120.0, preparedness=True), mask, rng)
    assert plan.action_ids[action] == "open_shelter"


def test_heuristic_mid_alert_fires_assisted_evacuation():
    """At forecast >= (alert + full_evac)/2 = 130cm, the proactive
    vulnerable-evac trigger fires before shelter / sandbags."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    # mask close_road off (no roads inundated), keep everything else legal
    legal = set(plan.action_ids) - {"close_road"}
    mask = _mask_with(plan, legal)
    action = fn(None, _state(135.0, preparedness=True), mask, rng)
    assert plan.action_ids[action] == "assisted_evacuation"


def test_heuristic_close_road_fires_when_mask_set():
    """close_road precondition is "any road inundated" — encoded in mask.
    When mask says yes, heuristic should fire it before other discretionary."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    # alert-phase, preparedness done: discretionary phase
    action = fn(None, _state(120.0, preparedness=True),
                _all_legal_mask(plan), rng)
    assert plan.action_ids[action] == "close_road"


def test_heuristic_falls_back_to_first_legal_when_mask_excludes_monitor():
    """Defensive: if monitor is somehow illegal, fall back to first legal
    action rather than crashing."""
    plan = _plan()
    fn = build_pce_extended_heuristic_policy_fn(plan)
    rng = np.random.default_rng(0)
    # only deploy_sandbags legal, below alert phase so no heuristic trigger
    legal = {"deploy_sandbags"}
    mask = _mask_with(plan, legal)
    action = fn(None, _state(80.0), mask, rng)
    assert plan.action_ids[action] == "deploy_sandbags"


# ---------------------------------------------------------------------------
# Reward-v2 baselines: all_monitor / evacuate_asap / static_trigger(τ)
# ---------------------------------------------------------------------------

import pytest  # noqa: E402

from gnn_drl_ews.baselines.rule_based import (  # noqa: E402
    STATIC_TRIGGER_ACTIONS,
    STATIC_TRIGGER_GRID,
    STATIC_TRIGGER_HORIZONS,
    STATIC_TRIGGER_QS,
    STATIC_TRIGGER_TAUS,
    build_all_monitor_policy_fn,
    build_evacuate_asap_policy_fn,
    build_static_trigger_policy_fn,
    parse_static_trigger_name,
    select_best_static_trigger,
    static_trigger_name,
)


def _act(fn, plan, state, mask) -> str:
    return plan.action_ids[fn(None, state, mask, np.random.default_rng(0))]


def test_all_monitor_always_monitors_even_at_full_evac():
    plan = _plan()
    fn = build_all_monitor_policy_fn(plan)
    assert _act(fn, plan, _state(180.0), _all_legal_mask(plan)) == "monitor"
    assert _act(fn, plan, _state(30.0), _all_legal_mask(plan)) == "monitor"


def test_all_monitor_falls_back_to_first_legal_when_monitor_masked():
    plan = _plan()
    fn = build_all_monitor_policy_fn(plan)
    assert _act(fn, plan, _state(80.0), _mask_with(plan, {"deploy_sandbags"})) == "deploy_sandbags"


def test_evacuate_asap_prefers_assisted_evacuation_whenever_legal():
    plan = _plan()
    fn = build_evacuate_asap_policy_fn(plan)
    # Calm state, everything legal: still evacuates (that's the point).
    assert _act(fn, plan, _state(30.0), _all_legal_mask(plan)) == "assisted_evacuation"
    # Even when full_evacuation is legal, assisted comes first.
    assert _act(fn, plan, _state(180.0), _all_legal_mask(plan)) == "assisted_evacuation"


def test_evacuate_asap_precedence_chain():
    plan = _plan()
    fn = build_evacuate_asap_policy_fn(plan)
    # assisted illegal (budget gone / no path) -> full_evacuation if legal
    legal = set(plan.action_ids) - {"assisted_evacuation"}
    assert _act(fn, plan, _state(180.0), _mask_with(plan, legal)) == "full_evacuation"
    # no evacuation legal -> issue_alert while the alert has not been issued
    legal = {"monitor", "issue_alert", "open_shelter", "deploy_sandbags", "close_road"}
    assert _act(fn, plan, _state(120.0, preparedness=False), _mask_with(plan, legal)) == "issue_alert"
    # alert already issued -> monitor (never shelter / sandbags / close_road)
    assert _act(fn, plan, _state(120.0, preparedness=True), _mask_with(plan, legal)) == "monitor"
    # env writes the flag as `flag_preparedness` — must be honoured too
    st = _state(120.0, preparedness=False)
    del st["preparedness"]
    st["flag_preparedness"] = True
    assert _act(fn, plan, st, _mask_with(plan, legal)) == "monitor"


def test_static_trigger_grid_is_tau_x_q_x_h_x_action():
    """Wave 2 (design §8 + amendment): τ ∈ {60..150} step 10 × q ∈ {1..5} × h ∈ {1, 12};
    wave 3 adds action ∈ {assisted_evacuation, deploy_sandbags, both} -> 300 points."""
    assert STATIC_TRIGGER_TAUS == tuple(float(x) for x in range(60, 151, 10))
    assert STATIC_TRIGGER_QS == (1, 2, 3, 4, 5)
    assert STATIC_TRIGGER_HORIZONS == (1, 12)
    assert STATIC_TRIGGER_ACTIONS == ("assisted_evacuation", "deploy_sandbags", "both")
    assert len(STATIC_TRIGGER_GRID) == 10 * 5 * 2 * 3 == 300
    assert len(set(STATIC_TRIGGER_GRID)) == 300
    for tau, q, h, action in STATIC_TRIGGER_GRID:
        assert isinstance(tau, float) and tau in STATIC_TRIGGER_TAUS
        assert isinstance(q, int) and q in STATIC_TRIGGER_QS
        assert isinstance(h, int) and h in STATIC_TRIGGER_HORIZONS
        assert isinstance(action, str) and action in STATIC_TRIGGER_ACTIONS
    # action is the outer loop: the first 100 points are the wave-2 grid, legacy order.
    assert STATIC_TRIGGER_GRID[0] == (60.0, 1, 1, "assisted_evacuation")
    assert STATIC_TRIGGER_GRID[99] == (150.0, 5, 12, "assisted_evacuation")
    assert STATIC_TRIGGER_GRID[100] == (60.0, 1, 1, "deploy_sandbags")
    assert STATIC_TRIGGER_GRID[-1] == (150.0, 5, 12, "both")
    assert [k[3] for k in STATIC_TRIGGER_GRID[:100]] == ["assisted_evacuation"] * 100
    legacy = tuple((t, q, h) for t in STATIC_TRIGGER_TAUS for q in STATIC_TRIGGER_QS for h in STATIC_TRIGGER_HORIZONS)
    assert tuple(k[:3] for k in STATIC_TRIGGER_GRID[:100]) == legacy
    assert tuple(k[:3] for k in STATIC_TRIGGER_GRID[100:200]) == legacy
    assert tuple(k[:3] for k in STATIC_TRIGGER_GRID[200:]) == legacy


def test_static_trigger_names_per_action_family():
    # legacy names stay EXACT (existing JSON on disk carries them)
    assert static_trigger_name(100, 3, 12) == "static_trigger_t100_q3_h12"
    assert static_trigger_name(80.0) == "static_trigger_t80_q5_h1"
    assert static_trigger_name(80.0, 2) == "static_trigger_t80_q2_h1"
    assert static_trigger_name(100, 3, 12, "assisted_evacuation") == "static_trigger_t100_q3_h12"
    assert static_trigger_name(100, 3, 12, "deploy_sandbags") == "static_sandbag_t100_q3_h12"
    assert static_trigger_name(100, 3, 12, "both") == "static_both_t100_q3_h12"
    assert static_trigger_name(*STATIC_TRIGGER_GRID[0]) == "static_trigger_t60_q1_h1"
    assert static_trigger_name(*STATIC_TRIGGER_GRID[-1]) == "static_both_t150_q5_h12"
    names = [static_trigger_name(*k) for k in STATIC_TRIGGER_GRID]
    assert len(set(names)) == 300
    with pytest.raises(ValueError):
        static_trigger_name(100, 3, 12, "open_shelter")
    # round trip
    for k in (STATIC_TRIGGER_GRID[0], STATIC_TRIGGER_GRID[150], STATIC_TRIGGER_GRID[-1]):
        assert parse_static_trigger_name(static_trigger_name(*k)) == k
    assert parse_static_trigger_name("static_trigger_tuned") is None
    assert parse_static_trigger_name("all_monitor") is None
    assert parse_static_trigger_name("static_sandbag_t130_q1_h12") == (130.0, 1, 12, "deploy_sandbags")


def test_static_trigger_two_arg_call_is_q5_h1_evacuation():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0)
    assert fn.evac_trigger_cm == 80.0
    assert fn.max_assisted_evacs == 5
    assert fn.q == 5
    assert fn.horizon == 1
    assert fn.action == "assisted_evacuation"
    assert fn.trigger_state_key == "forecast_tide"
    assert fn.name == "static_trigger_t80_q5_h1"
    fn3 = build_static_trigger_policy_fn(plan, 80.0, 2)
    assert (fn3.max_assisted_evacs, fn3.horizon, fn3.action) == (2, 1, "assisted_evacuation")
    fn4 = build_static_trigger_policy_fn(plan, 80.0, 2, 12)
    assert (fn4.max_assisted_evacs, fn4.horizon, fn4.trigger_state_key) == (2, 12, "forecast_max_12h")
    assert fn4.name == "static_trigger_t80_q2_h12"
    fn5 = build_static_trigger_policy_fn(plan, 80.0, 2, 12, "deploy_sandbags")
    assert (fn5.q, fn5.horizon, fn5.action, fn5.name) == (2, 12, "deploy_sandbags", "static_sandbag_t80_q2_h12")
    fnb = build_static_trigger_policy_fn(plan, 80.0, action="both")
    assert (fnb.q, fnb.horizon, fnb.action, fnb.name) == (5, 1, "both", "static_both_t80_q5_h1")


def test_static_trigger_below_tau_monitors():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, evac_trigger_cm=80.0)
    assert _act(fn, plan, _state(70.0), _all_legal_mask(plan)) == "monitor"


def test_static_trigger_at_tau_fires_assisted_evacuation():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, evac_trigger_cm=80.0)
    assert _act(fn, plan, _state(80.0), _all_legal_mask(plan)) == "assisted_evacuation"
    assert _act(fn, plan, _state(95.0), _all_legal_mask(plan)) == "assisted_evacuation"


def test_static_trigger_mandates_take_precedence():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, evac_trigger_cm=80.0)
    # alert phase, alert not yet issued -> issue_alert before assisted_evac
    assert _act(fn, plan, _state(120.0, preparedness=False), _all_legal_mask(plan)) == "issue_alert"
    # alert issued -> assisted_evac (forecast >= tau)
    assert _act(fn, plan, _state(120.0, preparedness=True), _all_legal_mask(plan)) == "assisted_evacuation"
    # full-evac threshold -> full_evacuation regardless of preparedness
    assert _act(fn, plan, _state(180.0, preparedness=False), _all_legal_mask(plan)) == "full_evacuation"


def test_static_trigger_never_uses_discretionary_non_evac_actions():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, evac_trigger_cm=80.0)
    # Above tau but assisted_evacuation illegal (budget exhausted): the
    # policy must NOT fall through to open_shelter / sandbags / close_road.
    legal = {"monitor", "open_shelter", "deploy_sandbags", "close_road"}
    assert _act(fn, plan, _state(120.0, preparedness=True), _mask_with(plan, legal)) == "monitor"


def test_static_trigger_high_tau_behaves_like_pce_strict_below_tau():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, evac_trigger_cm=150.0)
    strict = build_rule_based_policy_fn(plan)
    for tide in (50.0, 100.0, 120.0, 149.0):
        st = _state(tide, preparedness=False)
        assert _act(fn, plan, st, _all_legal_mask(plan)) == _act(strict, plan, st, _all_legal_mask(plan))


def _state_at(t: int, forecast_tide: float, preparedness: bool = True, **extra) -> dict:
    st = _state(forecast_tide, preparedness)
    st["t"] = t
    st.update(extra)
    return st


def test_static_trigger_q_caps_assisted_evacuations_per_episode():
    """q = 2: the third+ opportunity above τ is declined (monitor), even though
    the mask still allows assisted_evacuation; the cap resets at t == 0."""
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, max_assisted_evacs=2)
    mask = _all_legal_mask(plan)
    acts = [_act(fn, plan, _state_at(t, 100.0), mask) for t in range(6)]
    assert acts == ["assisted_evacuation", "assisted_evacuation", "monitor", "monitor", "monitor", "monitor"]
    # New episode (t == 0) -> counter resets.
    assert _act(fn, plan, _state_at(0, 100.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _state_at(1, 100.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _state_at(2, 100.0), mask) == "monitor"


def test_static_trigger_q_counts_only_selected_evacuations():
    """Steps where assisted_evacuation is masked off or below τ do not consume
    the cap; mandates never count against it."""
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, max_assisted_evacs=1)
    all_legal = _all_legal_mask(plan)
    no_evac = _mask_with(plan, set(plan.action_ids) - {"assisted_evacuation"})
    assert _act(fn, plan, _state_at(0, 100.0), no_evac) == "monitor"       # masked: no count
    assert _act(fn, plan, _state_at(1, 70.0), all_legal) == "monitor"      # below τ: no count
    assert _act(fn, plan, _state_at(2, 120.0, preparedness=False), all_legal) == "issue_alert"  # mandate
    assert _act(fn, plan, _state_at(3, 100.0), all_legal) == "assisted_evacuation"   # 1st and only
    assert _act(fn, plan, _state_at(4, 100.0), all_legal) == "monitor"
    # full_evacuation mandate still fires after the cap is spent
    assert _act(fn, plan, _state_at(5, 180.0), all_legal) == "full_evacuation"


def test_static_trigger_q5_default_matches_wave1_budget_behaviour():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0)
    mask = _all_legal_mask(plan)
    acts = [_act(fn, plan, _state_at(t, 100.0), mask) for t in range(7)]
    assert acts == ["assisted_evacuation"] * 5 + ["monitor", "monitor"]


def test_static_trigger_horizon_12_reads_forecast_max_12h():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 100.0, 5, horizon=12)
    mask = _all_legal_mask(plan)
    # 1-h forecast below τ, 12-h max above τ -> h=12 fires, h=1 does not
    st = _state_at(0, 70.0, forecast_max_12h=120.0)
    assert _act(fn, plan, st, mask) == "assisted_evacuation"
    fn1 = build_static_trigger_policy_fn(plan, 100.0, 5, horizon=1)
    assert _act(fn1, plan, st, mask) == "monitor"
    # 12-h max below τ while forecast_tide above -> h=12 does NOT fire on forecast_tide
    st2 = _state_at(1, 105.0, forecast_max_12h=90.0)
    assert _act(fn, plan, st2, mask) == "monitor"
    assert _act(fn1, plan, st2, mask) == "assisted_evacuation"


def test_static_trigger_horizon_12_falls_back_to_forecast_tide_when_key_missing():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 100.0, 5, horizon=12)
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _state_at(0, 105.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _state_at(1, 95.0), mask) == "monitor"


def test_static_trigger_mandates_always_use_forecast_tide():
    """The plan's own trigger variable drives the mandates even for h=12."""
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 100.0, 5, horizon=12)
    mask = _all_legal_mask(plan)
    # forecast_tide at the alert threshold, 12-h max below everything: issue_alert still fires
    assert _act(fn, plan, _state_at(0, 110.0, preparedness=False, forecast_max_12h=50.0), mask) == "issue_alert"
    # 12-h max above full_evac but forecast_tide below: no full_evacuation (assisted fires instead)
    assert _act(fn, plan, _state_at(1, 90.0, preparedness=True, forecast_max_12h=160.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _state_at(2, 150.0, preparedness=True, forecast_max_12h=160.0), mask) == "full_evacuation"


def test_static_trigger_rejects_bad_arguments():
    plan = _plan()
    with pytest.raises(ValueError):
        build_static_trigger_policy_fn(plan, 80.0, max_assisted_evacs=-1)
    with pytest.raises(ValueError):
        build_static_trigger_policy_fn(plan, 80.0, 5, horizon=0)
    with pytest.raises(ValueError):
        build_static_trigger_policy_fn(plan, 80.0, 5, 1, action="open_shelter")
    with pytest.raises(ValueError):
        build_static_trigger_policy_fn(plan, 80.0, action="sandbags")   # canonical id only


# --- deploy_sandbags family ---------------------------------------------------

def test_static_sandbag_fires_deploy_sandbags_at_tau_when_legal():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, action="deploy_sandbags")
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _state(70.0), mask) == "monitor"                 # below τ
    assert _act(fn, plan, _state(80.0), mask) == "deploy_sandbags"         # at τ
    assert _act(fn, plan, _state_at(1, 95.0), mask) == "deploy_sandbags"


def test_static_sandbag_never_evacuates_and_falls_to_monitor_when_illegal():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, action="deploy_sandbags")
    # above τ, sandbags masked off (budget gone / no exposed zone): monitor,
    # never assisted_evacuation / open_shelter / close_road.
    legal = {"monitor", "assisted_evacuation", "open_shelter", "close_road"}
    assert _act(fn, plan, _state(120.0, preparedness=True), _mask_with(plan, legal)) == "monitor"
    # everything legal: still never assisted_evacuation
    acts = {_act(fn, plan, _state_at(t, 120.0), _all_legal_mask(plan)) for t in range(8)}
    assert acts == {"deploy_sandbags", "monitor"}


def test_static_sandbag_mandates_take_precedence():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, action="deploy_sandbags")
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _state(120.0, preparedness=False), mask) == "issue_alert"
    assert _act(fn, plan, _state(120.0, preparedness=True), mask) == "deploy_sandbags"
    assert _act(fn, plan, _state(180.0, preparedness=False), mask) == "full_evacuation"


def test_static_sandbag_q_caps_deployments_per_episode():
    """q applies to whichever action is chosen: q = 2 sandbags, then monitor
    even though the mask still allows deploy_sandbags; resets at t == 0;
    masked / below-τ steps and mandates do not consume the cap."""
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, 2, 1, "deploy_sandbags")
    mask = _all_legal_mask(plan)
    acts = [_act(fn, plan, _state_at(t, 100.0), mask) for t in range(5)]
    assert acts == ["deploy_sandbags", "deploy_sandbags", "monitor", "monitor", "monitor"]
    assert _act(fn, plan, _state_at(0, 100.0), mask) == "deploy_sandbags"      # new episode
    no_sb = _mask_with(plan, set(plan.action_ids) - {"deploy_sandbags"})
    assert _act(fn, plan, _state_at(1, 100.0), no_sb) == "monitor"             # masked: no count
    assert _act(fn, plan, _state_at(2, 70.0), mask) == "monitor"               # below τ: no count
    assert _act(fn, plan, _state_at(3, 120.0, preparedness=False), mask) == "issue_alert"  # mandate
    assert _act(fn, plan, _state_at(4, 100.0), mask) == "deploy_sandbags"      # 2nd and last
    assert _act(fn, plan, _state_at(5, 100.0), mask) == "monitor"
    assert _act(fn, plan, _state_at(6, 180.0), mask) == "full_evacuation"      # mandate still fires


def test_static_sandbag_horizon_12_reads_forecast_max_12h():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 100.0, 5, 12, "deploy_sandbags")
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _state_at(0, 70.0, forecast_max_12h=120.0), mask) == "deploy_sandbags"
    assert _act(fn, plan, _state_at(1, 105.0, forecast_max_12h=90.0), mask) == "monitor"


# --- both family -----------------------------------------------------------------

def test_static_both_orders_sandbags_first_then_evacuation_each_capped_at_q():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, 2, 1, "both")
    mask = _all_legal_mask(plan)
    acts = [_act(fn, plan, _state_at(t, 100.0), mask) for t in range(6)]
    assert acts == ["deploy_sandbags", "deploy_sandbags",
                    "assisted_evacuation", "assisted_evacuation",
                    "monitor", "monitor"]
    # new episode resets BOTH counters
    assert _act(fn, plan, _state_at(0, 100.0), mask) == "deploy_sandbags"


def test_static_both_falls_through_to_evacuation_when_sandbags_illegal():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, 2, 1, "both")
    all_legal = _all_legal_mask(plan)
    no_sb = _mask_with(plan, set(plan.action_ids) - {"deploy_sandbags"})
    # sandbags masked off -> evacuation (does not consume the sandbag cap)
    assert _act(fn, plan, _state_at(0, 100.0), no_sb) == "assisted_evacuation"
    # sandbags legal again -> sandbags come first while their count < q
    assert _act(fn, plan, _state_at(1, 100.0), all_legal) == "deploy_sandbags"
    assert _act(fn, plan, _state_at(2, 100.0), all_legal) == "deploy_sandbags"
    # sandbag cap spent -> the remaining evacuation slot
    assert _act(fn, plan, _state_at(3, 100.0), all_legal) == "assisted_evacuation"
    assert _act(fn, plan, _state_at(4, 100.0), all_legal) == "monitor"
    # neither legal -> monitor, never shelter / close_road
    legal = {"monitor", "open_shelter", "close_road"}
    assert _act(fn, plan, _state_at(5, 120.0), _mask_with(plan, legal)) == "monitor"


def test_static_both_below_tau_monitors_and_mandates_take_precedence():
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, action="both")
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _state(70.0), mask) == "monitor"
    assert _act(fn, plan, _state(120.0, preparedness=False), mask) == "issue_alert"
    assert _act(fn, plan, _state(180.0), mask) == "full_evacuation"


def test_static_evacuation_family_never_deploys_sandbags():
    """The legacy family is unchanged by the new axis."""
    plan = _plan()
    fn = build_static_trigger_policy_fn(plan, 80.0, 5, 1, "assisted_evacuation")
    legal = {"monitor", "deploy_sandbags", "open_shelter", "close_road"}
    assert _act(fn, plan, _state(120.0, preparedness=True), _mask_with(plan, legal)) == "monitor"


# --- selector --------------------------------------------------------------------

def test_select_best_static_trigger_returns_4_tuple_with_tie_breaks():
    # Ties -> higher τ, then lower q, then lower h, then action order
    # assisted_evacuation < deploy_sandbags < both.
    results = {
        (60.0, 1, 1, "assisted_evacuation"): {"mean": {"return": -3.0}},
        (70.0, 3, 1, "both"): {"mean": {"return": -1.0}},
        (80.0, 3, 12, "both"): {"mean": {"return": -1.0}},               # tie with 70 -> 80 wins on τ
        (80.0, 2, 12, "both"): {"mean": {"return": -1.0}},               # same τ -> lower q wins
        (80.0, 2, 1, "both"): {"mean": {"return": -1.0}},                # same τ, q -> lower h wins
        (80.0, 2, 1, "deploy_sandbags"): {"mean": {"return": -1.0}},     # same τ, q, h -> sandbags < both
        (80.0, 2, 1, "assisted_evacuation"): {"mean": {"return": -1.0}}, # -> evacuation < sandbags
        (90.0, 1, 1, "deploy_sandbags"): {"mean": {"return": -2.0}},
    }
    assert select_best_static_trigger(results) == (80.0, 2, 1, "assisted_evacuation")
    del results[(80.0, 2, 1, "assisted_evacuation")]
    assert select_best_static_trigger(results) == (80.0, 2, 1, "deploy_sandbags")
    # Strictly better return beats every tie-break.
    results[(60.0, 5, 12, "both")] = {"mean": {"return": -0.5}}
    assert select_best_static_trigger(results) == (60.0, 5, 12, "both")
    with pytest.raises(ValueError):
        select_best_static_trigger({(60.0, 5, 12, "open_shelter"): {"mean": {"return": -0.5}}})


def test_select_best_static_trigger_accepts_legacy_keys():
    # Scalar τ keys (wave-1) -> (τ, 5, 1, evac); (τ, q) pairs -> h = 1; (τ, q, h)
    # triples -> evacuation family; plain {"return": x} mappings accepted;
    # non-finite ignored. Always a 4-tuple.
    assert select_best_static_trigger({60.0: {"return": -3.0}, 70.0: {"return": -1.0},
                                       80.0: {"return": -1.0}}) == (80.0, 5, 1, "assisted_evacuation")
    assert select_best_static_trigger({(100.0, 2): {"return": -0.5},
                                       (110.0, 2): {"return": float("nan")}}) == (100.0, 2, 1, "assisted_evacuation")
    assert select_best_static_trigger({(100.0, 2, 12): {"return": -0.5},
                                       (100.0, 2, 1): {"return": -0.5}}) == (100.0, 2, 1, "assisted_evacuation")
    # mixed legacy + 4-tuple keys compete on equal footing
    assert select_best_static_trigger({(100.0, 2, 1): {"return": -0.5},
                                       (100.0, 2, 1, "both"): {"return": -0.4}}) == (100.0, 2, 1, "both")
    with pytest.raises(ValueError):
        select_best_static_trigger({(100.0, 2, 1): {"return": float("inf")}})


# ---------------------------------------------------------------------------
# Tiered static comparator (STATUS [ccai-v2-instance-B-prereg-v2] §5)
# ---------------------------------------------------------------------------

from gnn_drl_ews.baselines.rule_based import (  # noqa: E402
    TIERED_HORIZON,
    TIERED_Q_ES,
    TIERED_STATIC_GRID,
    TIERED_TAU1S,
    TIERED_TAU_ES,
    build_tiered_static_policy_fn,
    parse_tiered_static_name,
    select_best_tiered,
    tiered_static_name,
    tiered_tau2_options,
)

INF = float("inf")


def _st(t: int, f12: float, forecast_tide: float = 50.0, preparedness: bool = True) -> dict:
    return _state_at(t, forecast_tide, preparedness, forecast_max_12h=f12)


def test_tiered_grid_enumeration_size_and_structure():
    assert TIERED_TAU1S == (100.0, 110.0, 120.0, 130.0, 140.0)
    assert TIERED_TAU_ES == (130.0, 140.0, 150.0, INF)
    assert TIERED_Q_ES == (1, 2) and TIERED_HORIZON == 12
    assert tiered_tau2_options(100.0) == (100.0, 110.0, 120.0, 130.0, 140.0, 150.0, INF)
    assert tiered_tau2_options(140.0) == (140.0, 150.0, INF)
    # 25 (τ1, τ2) pairs × (3 finite τe × 2 qe + τe = ∞ with qe = 1 only) = 175
    assert len(TIERED_STATIC_GRID) == 25 * 7 == 175
    assert len(set(TIERED_STATIC_GRID)) == 175
    for tau1, tau2, tau_e, q_e, h in TIERED_STATIC_GRID:
        assert tau1 in TIERED_TAU1S and tau2 >= tau1 and (tau2 == INF or tau2 <= 150.0)
        assert tau_e in TIERED_TAU_ES and q_e in TIERED_Q_ES and h == 12
        if tau_e == INF:
            assert q_e == 1                      # q_e irrelevant when evacuation never fires
    assert TIERED_STATIC_GRID[0] == (100.0, 100.0, 130.0, 1, 12)
    assert TIERED_STATIC_GRID[-1] == (140.0, INF, INF, 1, 12)
    assert sum(1 for k in TIERED_STATIC_GRID if k[2] == INF) == 25
    assert sum(1 for k in TIERED_STATIC_GRID if k[1] == INF) == 5 * 7


def test_tiered_names_and_round_trip():
    assert tiered_static_name(110, 130, 150, 1) == "static_tiered_t110_130_e150_q1_h12"
    assert tiered_static_name(110.0, INF, INF, 1, 12) == "static_tiered_t110_inf_einf_q1_h12"
    assert tiered_static_name(100, 100, 130, 2, 6) == "static_tiered_t100_100_e130_q2_h6"
    names = [tiered_static_name(*k) for k in TIERED_STATIC_GRID]
    assert len(set(names)) == 175
    for k in TIERED_STATIC_GRID:
        assert parse_tiered_static_name(tiered_static_name(*k)) == k
    assert parse_tiered_static_name("static_tiered_t110_inf_einf_q1_h12") == (110.0, INF, INF, 1, 12)
    assert parse_tiered_static_name("static_tiered_tuned") is None
    assert parse_tiered_static_name("static_trigger_t100_q3_h12") is None
    assert parse_tiered_static_name("all_monitor") is None


def test_tiered_policy_branch_logic():
    plan = _plan()
    fn = build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, q_e=1)
    assert (fn.tau1, fn.tau2, fn.tau_e, fn.q_e, fn.horizon) == (110.0, 130.0, 150.0, 1, 12)
    assert fn.trigger_state_key == "forecast_max_12h"
    assert fn.name == "static_tiered_t110_130_e150_q1_h12"
    mask = _all_legal_mask(plan)
    # below τ1: monitor
    assert _act(fn, plan, _st(0, 100.0), mask) == "monitor"
    # τ1 crossed -> bag 1; τ2 not yet -> monitor; τ2 crossed -> bag 2; τe -> one evac; then monitor
    assert _act(fn, plan, _st(1, 115.0), mask) == "deploy_sandbags"
    assert _act(fn, plan, _st(2, 125.0), mask) == "monitor"
    assert _act(fn, plan, _st(3, 135.0), mask) == "deploy_sandbags"
    assert _act(fn, plan, _st(4, 145.0), mask) == "monitor"
    assert _act(fn, plan, _st(5, 155.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _st(6, 160.0), mask) == "monitor"            # q_e = 1 spent
    # new episode (t == 0) resets both counters; a jump straight over every
    # threshold still fires bag 1 first, then bag 2, then the evacuation
    assert _act(fn, plan, _st(0, 160.0), mask) == "deploy_sandbags"
    assert _act(fn, plan, _st(1, 160.0), mask) == "deploy_sandbags"
    assert _act(fn, plan, _st(2, 160.0), mask) == "assisted_evacuation"
    assert _act(fn, plan, _st(3, 160.0), mask) == "monitor"


def test_tiered_policy_reads_12h_max_not_forecast_tide_and_counts_only_selected():
    plan = _plan()
    fn = build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, q_e=2)
    all_legal = _all_legal_mask(plan)
    no_sb = _mask_with(plan, set(plan.action_ids) - {"deploy_sandbags"})
    # forecast_tide high but 12-h max low -> nothing (the 12-h max is the trigger)
    assert _act(fn, plan, _st(0, 100.0, forecast_tide=109.0), all_legal) == "monitor"
    # sandbags masked -> no count, and with f < τe nothing else fires
    assert _act(fn, plan, _st(1, 120.0), no_sb) == "monitor"
    # sandbags masked but f >= τe -> falls through to the evacuation branch
    assert _act(fn, plan, _st(2, 155.0), no_sb) == "assisted_evacuation"
    # legal again: bag 1 still owed (the masked step did not count), then bag 2
    assert _act(fn, plan, _st(3, 155.0), all_legal) == "deploy_sandbags"
    assert _act(fn, plan, _st(4, 155.0), all_legal) == "deploy_sandbags"
    # second evacuation (q_e = 2), then monitor
    assert _act(fn, plan, _st(5, 155.0), all_legal) == "assisted_evacuation"
    assert _act(fn, plan, _st(6, 155.0), all_legal) == "monitor"
    # never open_shelter / close_road, even when they are the only legal ones
    legal = {"monitor", "open_shelter", "close_road"}
    assert _act(fn, plan, _st(7, 160.0), _mask_with(plan, legal)) == "monitor"


def test_tiered_policy_infinite_thresholds_never_fire():
    plan = _plan()
    mask = _all_legal_mask(plan)
    fn = build_tiered_static_policy_fn(plan, 110.0, INF, INF, 1)
    acts = [_act(fn, plan, _st(t, 200.0), mask) for t in range(4)]
    assert acts == ["deploy_sandbags", "monitor", "monitor", "monitor"]
    fn2 = build_tiered_static_policy_fn(plan, 110.0, 110.0, INF, 2)
    acts = [_act(fn2, plan, _st(t, 200.0), mask) for t in range(4)]
    assert acts == ["deploy_sandbags", "deploy_sandbags", "monitor", "monitor"]
    fn3 = build_tiered_static_policy_fn(plan, 140.0, INF, 130.0, 2)
    acts = [_act(fn3, plan, _st(t, 135.0), mask) for t in range(4)]
    assert acts == ["assisted_evacuation", "assisted_evacuation", "monitor", "monitor"]


def test_tiered_policy_mandates_take_precedence_when_legal():
    """Instance A semantics (mandates selectable): the plan's own trigger
    variable (forecast_tide) still drives the mandate branches; under B they
    are masked and the rule falls through (test_instance_b covers that)."""
    plan = _plan()
    fn = build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, 1)
    mask = _all_legal_mask(plan)
    assert _act(fn, plan, _st(0, 160.0, forecast_tide=120.0, preparedness=False), mask) == "issue_alert"
    assert _act(fn, plan, _st(1, 160.0, forecast_tide=180.0), mask) == "full_evacuation"
    no_mandates = _mask_with(plan, set(plan.action_ids) - {"issue_alert", "full_evacuation"})
    assert _act(fn, plan, _st(2, 160.0, forecast_tide=180.0, preparedness=False), no_mandates) == "deploy_sandbags"


def test_tiered_policy_horizon_1_reads_forecast_tide_and_rejects_bad_args():
    plan = _plan()
    fn = build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, 1, horizon=1)
    assert fn.trigger_state_key == "forecast_tide" and fn.name.endswith("_h1")
    assert _act(fn, plan, _state_at(0, 115.0), _all_legal_mask(plan)) == "deploy_sandbags"
    with pytest.raises(ValueError):
        build_tiered_static_policy_fn(plan, 130.0, 120.0, 150.0, 1)      # τ2 < τ1
    with pytest.raises(ValueError):
        build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, -1)     # q_e < 0
    with pytest.raises(ValueError):
        build_tiered_static_policy_fn(plan, 110.0, 130.0, 150.0, 1, horizon=0)
    with pytest.raises(ValueError):
        build_tiered_static_policy_fn(plan, INF, INF, INF, 1)            # τ1 must be finite


def test_select_best_tiered_argmax_return_ties_to_higher_thresholds():
    results = {
        (100.0, 100.0, 130.0, 1, 12): {"mean": {"return": -3.0}},
        (110.0, 130.0, 150.0, 2, 12): {"mean": {"return": -1.0}},
        (110.0, 130.0, 150.0, 1, 12): {"mean": {"return": -1.0}},     # same thresholds -> lower q_e wins
        (110.0, 130.0, INF, 1, 12): {"mean": {"return": -1.0}},       # higher τe (∞) wins
        (110.0, INF, 130.0, 1, 12): {"mean": {"return": -1.0}},       # higher τ2 beats τe
        (120.0, 120.0, 130.0, 2, 12): {"mean": {"return": -1.0}},     # higher τ1 beats everything
        (140.0, INF, INF, 1, 12): {"mean": {"return": -2.0}},
        (130.0, 130.0, 130.0, 1, 12): {"mean": {"return": float("nan")}},
    }
    assert select_best_tiered(results) == (120.0, 120.0, 130.0, 2, 12)
    del results[(120.0, 120.0, 130.0, 2, 12)]
    assert select_best_tiered(results) == (110.0, INF, 130.0, 1, 12)
    del results[(110.0, INF, 130.0, 1, 12)]
    assert select_best_tiered(results) == (110.0, 130.0, INF, 1, 12)
    del results[(110.0, 130.0, INF, 1, 12)]
    assert select_best_tiered(results) == (110.0, 130.0, 150.0, 1, 12)
    # strictly better return beats every tie-break; 4-tuples get h = 12; plain {"return": x} accepted
    results[(100.0, 100.0, 130.0, 2)] = {"return": -0.5}
    assert select_best_tiered(results) == (100.0, 100.0, 130.0, 2, 12)
    with pytest.raises(ValueError):
        select_best_tiered({(100.0, 100.0, 130.0, 1, 12): {"return": float("inf")}})
    with pytest.raises(ValueError):
        select_best_tiered({(100.0,): {"return": -1.0}})
