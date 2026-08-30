"""Minimal M1 smoke tests.

Checks that:
  - the synthetic graph builder produces the declared node counts;
  - the plan loader returns the placeholder action ids;
  - the env runs a full random-policy episode with non-negative resources.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.data import build_graph
from gnn_drl_ews.env import EWSEnv
from gnn_drl_ews.plan import load_plan


def _lido_cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "lido_synthetic.yaml")


def test_synthetic_graph_node_counts():
    cfg = _lido_cfg()
    g = build_graph(cfg)
    for nt, n in cfg["graph"]["node_counts"].items():
        assert g[nt].x.shape[0] == n, f"{nt}: got {g[nt].x.shape[0]} expected {n}"


def test_plan_loader():
    """The PCE-grounded plan  drops `reroute`
    (no PCE provision for operational rerouting on Lido) and renames
    `deploy_barrier` -> `deploy_sandbags` per PCE §4.1.4.8."""
    cfg = _lido_cfg()
    plan = load_plan(cfg["plan"]["path"])
    expected = {
        "monitor", "issue_alert", "open_shelter", "close_road",
        "deploy_sandbags", "assisted_evacuation", "full_evacuation",
    }
    assert set(plan.action_ids) == expected
    assert plan.thresholds["alert_tide"] == 110.0


def test_env_episode_runs_and_respects_budget():
    cfg = _lido_cfg()
    env = EWSEnv(cfg)
    _, state, mask = env.reset()
    rng = np.random.default_rng(0)
    done = False
    steps = 0
    while not done:
        valid = np.where(mask.numpy())[0]
        a = int(rng.choice(valid)) if len(valid) else env.plan.action_ids.index("monitor")
        _, state, _, done, info = env.step(a)
        mask = info["mask"]
        steps += 1
        assert state["resources"] >= 0.0, f"budget went negative at step {steps}"
    assert steps == cfg["env"]["episode_steps"]
