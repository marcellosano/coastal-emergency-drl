"""Unit tests for the LEGACY (mask-flip) compliance shaping signal in EWSEnv.

Tests the train-time signal used by `reward.weights.compliance` under
`plan.mandate_mode: legacy` — the pre-wave-2 trigger rule (mandate mask bit
flips false->true). Wave 2 made `enforced` the default and added `shaped`
(threshold-based triggers); those are covered by tests/test_env_wave2.py.
Trigger semantics here mirror `eval.plan_compliance.compliance(trigger="mask")`.
"""
from __future__ import annotations

from pathlib import Path

import torch

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import COMPLIANCE_K, MANDATE_ACTION_IDS, MANDATE_THRESHOLDS, EWSEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_CONFIG = REPO_ROOT / "configs" / "lido_synthetic.yaml"


def _legacy_cfg() -> dict:
    cfg = load_config(SYNTH_CONFIG)
    cfg["plan"]["mandate_mode"] = "legacy"  # mask-flip detection under test here
    return cfg


def _make_env() -> EWSEnv:
    cfg = _legacy_cfg()
    env = EWSEnv(cfg)
    # Initialise enough state for _compute_compliance_signal to run without
    # touching graph/hazards. We drive masks manually.
    env.t = 0
    env._mandate_state = {}
    env._prev_obs_mask = None
    env._last_obs_mask = None
    return env


def _mask_with(env: EWSEnv, legal_ids: set[str]) -> torch.Tensor:
    """Build a per-action boolean mask tensor, True where action.id ∈ legal_ids."""
    return torch.tensor(
        [a.id in legal_ids for a in env.plan.actions],
        dtype=torch.bool,
    )


# ---------------------------------------------------------------------------

def test_constants_match_eval_module():
    """Train-time constants must agree with the eval-side module to keep the
    shaping signal aligned with the metric being optimised."""
    from gnn_drl_ews.eval.plan_compliance import (
        COMPLIANCE_K as EVAL_K,
        MANDATE_ACTIONS as EVAL_MANDATES,
        MANDATE_THRESHOLDS as EVAL_THRESHOLDS,
    )
    assert COMPLIANCE_K == EVAL_K
    assert MANDATE_ACTION_IDS == EVAL_MANDATES
    assert MANDATE_THRESHOLDS == EVAL_THRESHOLDS


def test_legacy_mode_is_selected():
    env = _make_env()
    assert env.mandate_mode == "legacy"


def test_no_trigger_returns_zero():
    """If the mandate mask never flips false→true, signal is 0 every step."""
    env = _make_env()
    base_mask = _mask_with(env, {"monitor"})  # mandates never legal
    monitor_idx = env.plan.action_ids.index("monitor")

    # Step 0
    env._last_obs_mask = base_mask
    assert env._compute_compliance_signal(monitor_idx) == 0.0

    # Step 1
    env._prev_obs_mask = env._last_obs_mask
    env._last_obs_mask = base_mask
    env.t = 1
    assert env._compute_compliance_signal(monitor_idx) == 0.0


def test_fires_on_time_at_window_start_returns_plus_one():
    """Mandate becomes legal at step t and is fired the same step (window_age=0)."""
    env = _make_env()
    issue_alert_idx = env.plan.action_ids.index("issue_alert")

    # Step 0: nothing legal. No transition possible (prev is None).
    env._last_obs_mask = _mask_with(env, {"monitor"})
    env.t = 0
    monitor_idx = env.plan.action_ids.index("monitor")
    assert env._compute_compliance_signal(monitor_idx) == 0.0

    # Step 1: issue_alert flips to legal. Agent fires it. window_age=0.
    env._prev_obs_mask = env._last_obs_mask
    env._last_obs_mask = _mask_with(env, {"monitor", "issue_alert"})
    env.t = 1
    sig = env._compute_compliance_signal(issue_alert_idx)
    assert sig == 1.0


def test_fires_at_window_edge_returns_plus_one():
    """Trigger at t=0, fired at t=COMPLIANCE_K. Boundary inclusive."""
    env = _make_env()
    issue_alert_idx = env.plan.action_ids.index("issue_alert")
    monitor_idx = env.plan.action_ids.index("monitor")

    # Step 0: trigger (prev None implies was_legal_before=False).
    env._last_obs_mask = _mask_with(env, {"monitor", "issue_alert"})
    env.t = 0
    # Don't fire yet — pick monitor.
    sig = env._compute_compliance_signal(monitor_idx)
    assert sig == 0.0

    # Steps 1..K-1: keep monitoring. Mask stays unchanged so no new trigger.
    for s in range(1, COMPLIANCE_K):
        env._prev_obs_mask = env._last_obs_mask
        env.t = s
        sig = env._compute_compliance_signal(monitor_idx)
        assert sig == 0.0

    # Step COMPLIANCE_K: fire at the edge.
    env._prev_obs_mask = env._last_obs_mask
    env.t = COMPLIANCE_K
    sig = env._compute_compliance_signal(issue_alert_idx)
    assert sig == 1.0


def test_window_closes_without_firing_returns_minus_one():
    """Trigger at t=0; agent never fires the mandate. Penalty fires once
    when window age first exceeds COMPLIANCE_K, and not again afterwards."""
    env = _make_env()
    monitor_idx = env.plan.action_ids.index("monitor")

    # Step 0: trigger.
    env._last_obs_mask = _mask_with(env, {"monitor", "issue_alert"})
    env.t = 0
    assert env._compute_compliance_signal(monitor_idx) == 0.0

    # Steps 1..K: still inside window.
    for s in range(1, COMPLIANCE_K + 1):
        env._prev_obs_mask = env._last_obs_mask
        env.t = s
        assert env._compute_compliance_signal(monitor_idx) == 0.0

    # Step K+1: window has just closed. -1, scored once.
    env._prev_obs_mask = env._last_obs_mask
    env.t = COMPLIANCE_K + 1
    assert env._compute_compliance_signal(monitor_idx) == -1.0

    # Step K+2: should NOT score again.
    env._prev_obs_mask = env._last_obs_mask
    env.t = COMPLIANCE_K + 2
    assert env._compute_compliance_signal(monitor_idx) == 0.0


def test_compliance_term_appears_in_reward_components_when_weight_zero():
    """Even with default weight=0, the env must still report the
    compliance signal as a separate reward component for diagnostics."""
    cfg = _legacy_cfg()
    # Default weight is 0 — this should not affect numeric reward.
    cfg["reward"]["weights"]["compliance"] = 0.0
    env = EWSEnv(cfg)
    _, _, mask = env.reset(seed=42)
    monitor_idx = env.plan.action_ids.index("monitor")
    _, _, reward, _, info = env.step(monitor_idx)
    assert "compliance" in info["reward_components"]


def test_compliance_term_changes_reward_when_weight_nonzero():
    """Set weight=1.0 and trigger a fire-on-time event; reward delta from
    the compliance term should be detectable in the components."""
    cfg = _legacy_cfg()
    cfg["reward"]["weights"]["compliance"] = 1.0
    env = EWSEnv(cfg)
    env.reset(seed=42)
    # Drive one step picking action 0; we just want to confirm the field
    # propagates and the contribution is included in the total reward.
    _, _, reward, _, info = env.step(0)
    components = info["reward_components"]
    # Reconstruct the unshaped reward from components.
    w = cfg["reward"]["weights"]
    scale_pop = 100.0
    base = (
        float(w["safety"]) * components["safety"] / scale_pop
        + float(w["connectivity"]) * components["connectivity"]
        + float(w["damage"]) * (-components["damage"]) / scale_pop
        - float(w["resource_cost"]) * components["resource_cost"]
    )
    expected = base + float(w["compliance"]) * components["compliance"]
    assert abs(reward - expected) < 1e-6
