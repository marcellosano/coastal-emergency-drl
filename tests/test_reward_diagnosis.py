"""Regression test for the reward-scale diagnosis (2026-08-28).

Reproduces, on the real Lido graph + a real surge window, the three facts that
explain the frozen MVP policy's behaviour:

  1. safety/cost asymmetry: the one-step reward gain from `assisted_evacuation`
     on an inundated zone is ~10^3 x its resource cost, so evacuating earlier is
     always better and there is no timing decision for the policy to learn.
  2. compliance shaping (+/-1) is >50x smaller than the safety term at the peak,
     so mandates cannot move the gradient.
  3. the "evacuate ASAP" policy spends exactly the whole budget (5 x
     assisted_evacuation) on every window with an inundated zone -- which is
     what the frozen policy does in all 300 eval episodes.

These assertions encode the *old* reward. Since reward v2 (2026-08-28) they
run against the explicitly forced LEGACY environment (reward.version 1, no
datum offset, no habitability threshold, centroid-point zone elevations, no
reverse edges, graph seed 0 = what `reset(seed=0)` used to produce) so the
diagnosis keeps reproducing. The v2 behaviour is covered by
tests/test_reward_v2.py.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import EWSEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CFG = REPO_ROOT / "configs" / "lido_real.yaml"
NAMED_EVENT = "2022-11-22 00:00"  # 177 cm peak (most severe window in the hourly archive)

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "data" / "cache" / "lido" / "census" / "sezioni_lido.gpkg").exists(),
    reason="real Lido caches not built (run pull_lido_gis / ingest_lido_hazards / pull_lido_census)",
)


def _env(reward_overrides: dict | None = None) -> EWSEnv:
    cfg = load_config(REAL_CFG)
    cfg["hazards"]["mode"] = "named_event"
    cfg["hazards"]["named_event"] = NAMED_EVENT
    cfg["reward"]["weights"]["compliance"] = 1.0  # applied training config of the frozen MVP
    # Force the LEGACY environment (pre reward-v2 / fidelity fixes) so the
    # diagnosis below keeps reproducing regardless of the scenario defaults.
    cfg["reward"]["version"] = 1
    cfg["hazards"]["datum_offset_cm"] = 0.0
    cfg["thresholds"]["habitability_depth_cm"] = 0.0
    cfg["graph"]["zone_elevation"] = "centroid_point"
    cfg["graph"]["add_reverse_edges"] = False
    cfg["graph"]["seed"] = 0  # pre-fix, reset(seed=0) overwrote the graph seed with 0
    cfg["plan"]["mandate_mode"] = "legacy"  # mask-flip compliance detection (wave 2 keeps it under this switch)
    if reward_overrides:
        cfg["reward"]["weights"].update(reward_overrides)
    return EWSEnv(cfg)


def _idx(env: EWSEnv, action_id: str) -> int:
    return env.plan.action_ids.index(action_id)


def _advance_to_first_unsafe(env: EWSEnv):
    """Monitor until some residential node is inundated. Returns (state, mask)."""
    graph, state, mask = env.reset(seed=0)
    monitor = _idx(env, "monitor")
    for _ in range(env.episode_steps):
        if (env._unsafe_population_count() or 0.0) > 0:
            return state, mask
        graph, state, r, done, info = env.step(monitor)
        mask = info["mask"]
    raise AssertionError("no inundated residential node in the 22 Nov 2022 window")


def test_evacuation_reward_dwarfs_its_cost_by_three_orders_of_magnitude():
    """Episode-cumulative advantage of evacuating the most inundated zone NOW
    (then monitoring) vs monitoring throughout. Evacuation is permanent and the
    safety term is charged every step, so the gain is ~pop/100 per remaining
    step; against a resource cost of 0.1 that is >10^3 : 1."""
    env = _env()
    state, mask = _advance_to_first_unsafe(env)
    ev, mon = _idx(env, "assisted_evacuation"), _idx(env, "monitor")
    assert bool(mask[ev]), "assisted_evacuation must be legal here"

    def rest_of_episode(e: EWSEnv, first: int) -> float:
        _, _, r, done, _ = e.step(first)
        tot = float(r)
        while not done:
            _, _, r, done, _ = e.step(mon)
            tot += float(r)
        return tot

    ret_mon = rest_of_episode(copy.deepcopy(env), mon)
    ret_ev = rest_of_episode(copy.deepcopy(env), ev)
    gain = ret_ev - ret_mon
    cost = float(env.reward_weights["resource_cost"]) * env.plan.action_by_id("assisted_evacuation").resource_cost
    ratio = gain / cost
    assert gain > 0
    # Measured 2026-08-28 on the frozen reward: gain +390.4 vs cost 0.1 -> 3904 : 1.
    assert ratio > 1000, f"expected evacuation gain/cost > 1000:1, got {ratio:.0f}:1"


def test_compliance_signal_is_negligible_against_safety_term():
    env = _env()
    graph, state, mask = env.reset(seed=0)
    monitor = _idx(env, "monitor")
    worst = 0.0
    for _ in range(env.episode_steps):
        _, _, r, done, info = env.step(monitor)
        c = info["reward_components"]
        safety_term = abs(float(env.reward_weights["safety"]) * c["safety"] / 100.0)
        worst = max(worst, safety_term)
        if done:
            break
    w_comp = float(env.reward_weights["compliance"])  # +/-1 per mandate event
    assert worst / w_comp > 50, f"safety term at peak ({worst:.1f}) should dwarf compliance (+/-{w_comp})"


def test_evacuate_asap_policy_dumps_the_whole_budget():
    env = _env()
    graph, state, mask = env.reset(seed=0)
    ev, mon = _idx(env, "assisted_evacuation"), _idx(env, "monitor")
    fired = 0
    done = False
    while not done:
        a = ev if bool(mask[ev]) else mon
        fired += int(a == ev)
        _, state, _, done, info = env.step(a)
        mask = info["mask"]
    assert fired == int(env.config["resources"]["initial_budget"]) == 5
    assert state["resources"] == 0.0
