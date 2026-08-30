"""Wave-2 environment mechanics (REWARD_V2_DESIGN.md §8).

Covered:
  1. hour accounting     — hazard index scored per step is exactly 1..24
  2. forecast horizons   — state["forecast_max_6h"/"forecast_max_12h"] on 22 Nov 2022
  3. mandate state machine
       enforced: alert auto-applied at the first hour forecast >= 110, full
                 evacuation at the first hour forecast >= 150 with ZERO
                 resources; all zones evacuated == 1.0 one hour later;
                 compliance term 0 (weight forced 0); idempotent re-fire
       shaped:   +/-1 from the thresholds even when the mask forbids the action
  4. preparedness        — present at reset, set (both keys) by issue_alert
  5. latency queue       — assisted_evacuation: 0.5 at t, 1.0 at t+1, debited
                           at t, not re-selectable at t; full_evacuation likewise
  6. roads flood         — passability (edges + node feature) flips at
                           road_impassable_depth_cm and restores when the water
                           recedes; close_road persists through `blocked`
  7. needless displacement — an evacuated zone under water is not charged;
                           the same zone after the water recedes is
  8. effects resource fix — target resolved before the debit (resources == 1)
  9. eval plan_compliance — threshold-mode obligations from forecast_tide,
                           mandates_auto / mode="enforced" satisfaction, mask fallback

Real-Lido tests skip when the caches are absent; the synthetic-config tests
always run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import COMPLIANCE_K, EWSEnv
from gnn_drl_ews.eval.plan_compliance import compliance
from gnn_drl_ews.graph.schema import EDGE_FEATURES
from gnn_drl_ews.plan import load_plan
from gnn_drl_ews.plan.effects import (
    IN_TRANSIT_EVACUATED,
    apply_action,
    begin_delayed_action,
)
from gnn_drl_ews.plan.mask import _exists_passable_path_to_shelter, compute_mask, select_target

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CFG = REPO_ROOT / "configs" / "lido_real.yaml"
SYNTH_CFG = REPO_ROOT / "configs" / "lido_synthetic.yaml"
DEFAULT_CFG = REPO_ROOT / "configs" / "default.yaml"

SEVERE_EVENT = "2022-11-22 00:00"   # 177 cm peak
ALERT_CM, FULL_EVAC_CM = 110.0, 150.0
DATUM_CM = 23.56

REAL_AVAILABLE = (REPO_ROOT / "data" / "cache" / "lido" / "census" / "sezioni_lido.gpkg").exists()
needs_real = pytest.mark.skipif(not REAL_AVAILABLE, reason="real Lido caches not built")

PASS = EDGE_FEATURES.index("passability")
BLK = EDGE_FEATURES.index("blocked")


# ---------------------------------------------------------------------------
# helpers

def _real_cfg(mandate_mode: str = "enforced", *, latency: bool = True, budget: float | None = None) -> dict:
    cfg = load_config(REAL_CFG)
    cfg["hazards"]["mode"] = "named_event"
    cfg["hazards"]["named_event"] = SEVERE_EVENT
    cfg["plan"]["mandate_mode"] = mandate_mode
    cfg["plan"]["apply_latency"] = latency
    if budget is not None:
        cfg["resources"]["initial_budget"] = budget
    return cfg


def _synth_cfg(**plan_overrides) -> dict:
    cfg = load_config(SYNTH_CFG)
    cfg["plan"].update(plan_overrides)
    return cfg


def _idx(env: EWSEnv, action_id: str) -> int:
    return env.plan.action_ids.index(action_id)


def _col(graph, nt: str, name: str) -> int:
    return list(graph[nt].feature_names).index(name)


def _rollout(env: EWSEnv, policy, seed: int = 0) -> list[dict]:
    """One episode; rows carry the post-step state/graph snapshots."""
    graph, state, mask = env.reset(seed=seed)
    rows: list[dict] = []
    done = False
    while not done:
        a = policy(env, state, mask)
        graph, state, r, done, info = env.step(a)
        evac_col = _col(graph, "residential", "evacuated")
        rows.append({
            "t": env.t,
            "action": env.plan.action_ids[a],
            "reward": float(r),
            "state": dict(state),
            "info": info,
            "components": dict(info["reward_components"]),
            "terms": dict(info["reward_terms"]),
            "evacuated": graph["residential"].x[:, evac_col].clone(),
            "road_x": graph["road"].x.clone() if "road" in graph.node_types else None,
            "rr_attr": graph[("road", "connects", "road")].edge_attr.clone(),
        })
        mask = info["mask"]
    return rows


def _monitor(env, state, mask):
    return _idx(env, "monitor")


# ---------------------------------------------------------------------------
# 0. config

def test_default_config_declares_wave2_keys():
    cfg = load_config(DEFAULT_CFG)
    assert int(cfg["hazards"]["T"]) == 37
    assert int(cfg["env"]["episode_steps"]) == 24
    assert [int(h) for h in cfg["hazards"]["forecast_horizons"]] == [6, 12]
    assert cfg["plan"]["mandate_mode"] == "enforced"
    assert cfg["plan"]["apply_latency"] is True
    assert float(cfg["thresholds"]["road_impassable_depth_cm"]) == 30.0
    assert float(cfg["reward"]["weights_v2"]["connectivity"]) == 0.0
    real = load_config(REAL_CFG)
    assert int(real["hazards"]["T"]) == 37 and int(real["env"]["episode_steps"]) == 24


def test_unknown_mandate_mode_raises():
    cfg = _synth_cfg(mandate_mode="whatever")
    with pytest.raises(ValueError):
        EWSEnv(cfg)


# ---------------------------------------------------------------------------
# 1. hour accounting

@pytest.mark.parametrize("T", [25, 37])
def test_hazard_index_per_step_is_exactly_1_to_24(T):
    cfg = _synth_cfg()
    cfg["hazards"]["T"] = T
    cfg["env"]["episode_steps"] = 24
    env = EWSEnv(cfg)
    _, state, mask = env.reset(seed=3)
    assert env.T == T and env.episode_steps == 24
    idx, tides, phases = [], [], []
    done = False
    while not done:
        _, state, _, done, info = env.step(_idx(env, "monitor"))
        idx.append(info["hazard_idx"])
        tides.append(info["tide"])
        phases.append(state["storm_phase"])
    assert idx == list(range(1, 25))
    np.testing.assert_allclose(tides, env.hazards["tide"][1:25])
    np.testing.assert_allclose(phases, [t / 24 for t in range(1, 25)])
    assert env.t == 24 and state["t"] == 24


def test_legacy_T24_still_runs_and_clamps_the_last_hour():
    """T == episode_steps (pre-wave-2 configs): hours 1..23 then 23 again;
    documents the old behaviour and guards the clamp."""
    cfg = _synth_cfg()
    cfg["hazards"]["T"] = 24
    env = EWSEnv(cfg)
    env.reset(seed=0)
    idx = []
    done = False
    while not done:
        _, _, _, done, info = env.step(_idx(env, "monitor"))
        idx.append(info["hazard_idx"])
    assert idx == list(range(1, 24)) + [23]


# ---------------------------------------------------------------------------
# 2. forecast horizons

@needs_real
def test_forecast_horizons_on_22nov2022():
    env = EWSEnv(_real_cfg())
    _, state, _ = env.reset(seed=0)
    tide = env.hazards["tide"]
    assert env.T == 37 and len(tide) == 37
    assert state["forecast_tide"] == pytest.approx(float(tide[1]))
    assert state["forecast_max_12h"] == pytest.approx(float(tide[1:13].max())) == 177.0
    assert state["forecast_max_6h"] == pytest.approx(float(tide[1:7].max())) == 122.0
    done, k = False, 0
    while not done:
        _, state, _, done, info = env.step(_idx(env, "monitor"))
        k += 1
        for h in (6, 12):
            lo, hi = min(k + 1, 36), min(k + h, 36)
            expect = float(tide[lo:hi + 1].max())
            assert state[f"forecast_max_{h}h"] == pytest.approx(expect)
            assert info[f"forecast_max_{h}h"] == pytest.approx(expect)
        assert state["forecast_tide"] == pytest.approx(float(tide[min(k + 1, 36)]))


def test_forecast_horizons_absent_when_not_configured():
    cfg = _synth_cfg()
    cfg["hazards"]["forecast_horizons"] = []
    env = EWSEnv(cfg)
    _, state, _ = env.reset(seed=0)
    assert not any(k.startswith("forecast_max_") for k in state)


# ---------------------------------------------------------------------------
# 3. mandate state machine

@needs_real
def test_enforced_auto_fire_on_22nov2022_with_zero_resources():
    env = EWSEnv(_real_cfg("enforced", budget=0.0))
    rows = _rollout(env, _monitor)
    assert env.mandates_auto_at_reset == []
    P = env.total_population

    # issue_alert at the first hour whose forecast >= 110.
    t_alert = next(r["t"] for r in rows if r["state"]["forecast_tide"] >= ALERT_CM)
    r_alert = rows[t_alert - 1]
    assert r_alert["info"]["mandates_auto"] == ["issue_alert"]
    assert r_alert["state"]["preparedness"] == 1.0
    assert rows[t_alert - 2]["state"]["preparedness"] == 0.0
    assert all(r["state"]["preparedness"] == 1.0 for r in rows[t_alert - 1:])

    # full_evacuation at the first hour whose forecast >= 150 — even though
    # the budget is 0 (the mask never allows it): in transit now, landed +1 h.
    t_full = next(r["t"] for r in rows if r["state"]["forecast_tide"] >= FULL_EVAC_CM)
    assert t_full > t_alert
    r_full = rows[t_full - 1]
    assert r_full["info"]["mandates_auto"] == ["full_evacuation"]
    assert torch.all(r_full["evacuated"] == IN_TRANSIT_EVACUATED)
    assert torch.all(rows[t_full]["evacuated"] == 1.0)
    assert torch.all(rows[t_full - 2]["evacuated"] == 0.0)
    assert all(r["state"]["resources"] == 0.0 for r in rows)
    # In transit counts as displaced but still exposed; landed = no exposure.
    assert r_full["components"]["evacuated_pop"] == pytest.approx(P)
    assert rows[t_full]["components"]["unsafe_pop"] == 0.0
    assert all(r["components"]["unsafe_pop"] == 0.0 for r in rows[t_full:])
    # Each mandate fires once; compliance never enters the objective.
    autos = [m for r in rows for m in r["info"]["mandates_auto"]]
    assert sorted(autos) == ["full_evacuation", "issue_alert"]
    assert all(r["components"]["compliance"] == 0.0 for r in rows)
    assert all(r["terms"]["compliance"] == 0.0 for r in rows)
    ms = rows[-1]["info"]["mandates"]["state"]
    assert ms["issue_alert"]["auto_applied"] and ms["issue_alert"]["trigger_step"] == t_alert
    assert ms["full_evacuation"]["auto_applied"] and ms["full_evacuation"]["trigger_step"] == t_full


@needs_real
def test_enforced_compliance_weight_is_forced_to_zero():
    cfg = _real_cfg("enforced")
    cfg["reward"]["weights_v2"] = {"compliance": 5.0}
    env = EWSEnv(cfg)
    rows = _rollout(env, _monitor)
    assert env.reward_weights_v2["compliance"] == 5.0
    assert all(r["terms"]["compliance"] == 0.0 for r in rows)
    for r in rows:
        assert r["reward"] == pytest.approx(sum(r["terms"].values()), abs=1e-9)


@needs_real
def test_enforced_agent_refire_after_auto_fire_is_idempotent():
    """Once the env has landed the full evacuation (1.0), the agent picking
    full_evacuation again must not drag zones back to 'in transit'."""
    env = EWSEnv(_real_cfg("enforced"))
    _, state, mask = env.reset(seed=0)
    fe, mon = _idx(env, "full_evacuation"), _idx(env, "monitor")
    evac_col = _col(env.graph, "residential", "evacuated")
    landed_seen = False
    done = False
    while not done:
        if landed_seen and bool(mask[fe]):
            graph, state, _, done, info = env.step(fe)
            assert torch.all(graph["residential"].x[:, evac_col] == 1.0)
            assert state["resources"] == 2.0  # the agent's own order is charged
            return
        graph, state, _, done, info = env.step(mon)
        mask = info["mask"]
        if torch.all(graph["residential"].x[:, evac_col] == 1.0):
            landed_seen = True
    pytest.skip("full_evacuation never legal after the auto-fire on this window")


@needs_real
def test_shaped_penalty_from_thresholds_independent_of_mask():
    """all-monitor with ZERO budget: full_evacuation is never legal, yet the
    obligation triggers from the threshold and is penalised when the window
    closes (trigger + K + 1)."""
    env = EWSEnv(_real_cfg("shaped", budget=0.0))
    rows = _rollout(env, _monitor)
    t_alert = next(r["t"] for r in rows if r["state"]["forecast_tide"] >= ALERT_CM)
    t_full = next(r["t"] for r in rows if r["state"]["forecast_tide"] >= FULL_EVAC_CM)
    signals = [r["components"]["compliance"] for r in rows]
    expect = [0.0] * len(rows)
    # Scored at the start of the call whose state hour is trigger + K + 1;
    # that call's row index == its state hour (rows[k] <- call with t == k).
    expect[t_alert + COMPLIANCE_K + 1] -= 1.0
    expect[t_full + COMPLIANCE_K + 1] -= 1.0
    assert signals == expect
    assert not any(r["info"]["mandates_auto"] for r in rows)
    w_m = env.reward_weights_v2["compliance"]
    assert rows[t_alert + COMPLIANCE_K + 1]["terms"]["compliance"] == pytest.approx(-w_m)


@needs_real
def test_shaped_reward_when_agent_fires_mandates_on_time():
    env = EWSEnv(_real_cfg("shaped"))
    ia, fe = _idx(env, "issue_alert"), _idx(env, "full_evacuation")

    def policy(env_, state, mask):
        if bool(mask[fe]):
            return fe
        if bool(mask[ia]):
            return ia
        return _idx(env_, "monitor")

    rows = _rollout(env, policy)
    fired = {r["action"]: r for r in rows if r["action"] in ("issue_alert", "full_evacuation")}
    assert set(fired) == {"issue_alert", "full_evacuation"}
    assert fired["issue_alert"]["components"]["compliance"] == 1.0
    assert fired["full_evacuation"]["components"]["compliance"] == 1.0
    assert sum(r["components"]["compliance"] for r in rows) == 2.0
    assert fired["issue_alert"]["state"]["preparedness"] == 1.0


# ---------------------------------------------------------------------------
# 4. preparedness

def test_preparedness_present_at_reset_and_set_by_issue_alert():
    env = EWSEnv(_synth_cfg(mandate_mode="shaped"))
    graph, state, _ = env.reset(seed=0)
    assert state["preparedness"] == 0.0
    assert env.state["preparedness"] == 0.0
    action = env.plan.action_by_id("issue_alert")
    _, st, info = apply_action(action, env.graph, env.plan, env.state)
    assert info["applied"]
    assert st["preparedness"] == 1.0
    assert st["flag_preparedness"] == 1.0


# ---------------------------------------------------------------------------
# 5. latency queue

@needs_real
def test_latency_assisted_evacuation_in_transit_then_landed():
    env = EWSEnv(_real_cfg("shaped"))
    graph, state, mask = env.reset(seed=0)
    ae, mon = _idx(env, "assisted_evacuation"), _idx(env, "monitor")
    assert bool(mask[ae])
    evac_col = _col(graph, "residential", "evacuated")
    action = env.plan.action_by_id("assisted_evacuation")
    assert action.latency == 1

    graph, state, _, _, info = env.step(ae)
    target = info["target_idx"]
    assert target is not None and info["applied"]
    assert info["queued_until"] == 1
    assert graph["residential"].x[target, evac_col].item() == IN_TRANSIT_EVACUATED
    assert state["resources"] == 4.0
    # Not re-selectable while in transit (node.evacuated == false fails).
    assert select_target(action, graph, env.plan, env.state) != target
    # In transit counts as displaced.
    pop_col = _col(graph, "residential", "population")
    assert info["reward_components"]["evacuated_pop"] == pytest.approx(
        graph["residential"].x[target, pop_col].item()
    )
    assert len(info["effect_queue"]) == 1

    graph, state, _, _, info = env.step(mon)
    assert graph["residential"].x[target, evac_col].item() == 1.0
    assert state["resources"] == 4.0  # no second debit
    assert info["effects_landed"] == [
        {"action_id": "assisted_evacuation", "target_idx": target, "queued_at": 0, "applied": True}
    ]
    assert info["effect_queue"] == []


@needs_real
def test_latency_disabled_is_immediate():
    env = EWSEnv(_real_cfg("shaped", latency=False))
    graph, _, mask = env.reset(seed=0)
    ae = _idx(env, "assisted_evacuation")
    evac_col = _col(graph, "residential", "evacuated")
    graph, state, _, _, info = env.step(ae)
    assert graph["residential"].x[info["target_idx"], evac_col].item() == 1.0
    assert "queued_until" not in info and info["effect_queue"] == []
    assert state["resources"] == 4.0


@needs_real
def test_latency_full_evacuation_by_the_agent():
    env = EWSEnv(_real_cfg("shaped"))
    graph, state, mask = env.reset(seed=0)
    fe, mon = _idx(env, "full_evacuation"), _idx(env, "monitor")
    evac_col = _col(graph, "residential", "evacuated")
    done = False
    while not done and not bool(mask[fe]):
        graph, state, _, done, info = env.step(mon)
        mask = info["mask"]
    assert bool(mask[fe])
    graph, state, _, _, info = env.step(fe)
    assert torch.all(graph["residential"].x[:, evac_col] == IN_TRANSIT_EVACUATED)
    assert state["resources"] == 2.0
    graph, state, _, _, info = env.step(mon)
    assert torch.all(graph["residential"].x[:, evac_col] == 1.0)
    assert state["resources"] == 2.0


def test_queue_is_cleared_at_reset():
    env = EWSEnv(_synth_cfg(mandate_mode="shaped"))
    _, _, mask = env.reset(seed=0)
    ae = _idx(env, "assisted_evacuation")
    if bool(mask[ae]):
        env.step(ae)
        assert env._effect_queue
    env.reset(seed=1)
    assert env._effect_queue == []
    assert env._mandate_state == {}


def test_unsafe_requires_evacuated_below_one():
    """In transit (0.5) is still exposed; fully evacuated (1.0) is not."""
    env = EWSEnv(_synth_cfg(mandate_mode="shaped"))
    graph, _, _ = env.reset(seed=0)
    x = graph["residential"].x
    wl, evac, pop = (_col(graph, "residential", n) for n in ("water_level", "evacuated", "population"))
    x[:, wl] = 50.0  # everyone inundated (legacy habitability 0 -> depth > 0)
    x[:, evac] = 0.0
    full = env._unsafe_population_count()
    assert full == pytest.approx(float(x[:, pop].sum()))
    x[0, evac] = IN_TRANSIT_EVACUATED
    assert env._unsafe_population_count() == pytest.approx(full)
    x[0, evac] = 1.0
    assert env._unsafe_population_count() == pytest.approx(full - float(x[0, pop]))


# ---------------------------------------------------------------------------
# 6. roads flood

@needs_real
def test_road_flooding_flips_passability_and_restores():
    env = EWSEnv(_real_cfg("shaped"))
    graph, _, _ = env.reset(seed=0)
    assert env.road_impassable_depth_cm == 30.0
    elev = graph["road"].x[:, _col(graph, "road", "elevation")].clone()
    pcol, bcol, wcol = (_col(graph, "road", n) for n in ("passability", "blocked", "water_level"))
    rr = graph[("road", "connects", "road")].edge_index.clone()
    n_rr = rr.shape[1]
    rows = _rollout(env, _monitor)
    tide = env.hazards["tide"]
    seen_flooded = seen_restored = False
    for r in rows:
        depth = torch.clamp(float(tide[r["t"]]) - DATUM_CM - elev, min=0.0)
        flooded = depth >= 30.0
        assert r["info"]["roads_flooded"] == [int(i) for i in torch.nonzero(flooded).flatten()]
        np.testing.assert_allclose(r["road_x"][:, wcol], depth, atol=1e-4)
        # node feature mirrors the closure; no manual closure in this episode
        assert torch.equal(r["road_x"][:, pcol], 1.0 - flooded.float())
        assert torch.all(r["road_x"][:, bcol] == 0.0)
        # every road<->road edge: passable iff neither endpoint is flooded
        closed_e = flooded[rr[0]] | flooded[rr[1]]
        assert torch.equal(r["rr_attr"][:, PASS], (~closed_e).float())
        assert torch.all(r["rr_attr"][:, BLK] == 0.0)
        assert r["components"]["connectivity"] == pytest.approx(float((~closed_e).float().mean()))
        seen_flooded |= bool(flooded.any())
        seen_restored |= seen_flooded and not bool(flooded.any())
    assert seen_flooded, "road 0 (37 cm) must flood on the 177 cm surge"
    assert seen_restored, "passability must come back once the water recedes"
    # rev_* mirrors and residential/shelter transport edges follow the same rule
    g = env.graph
    for et in g.edge_types:
        if not env._is_transport_edge_type(et):
            continue
        assert torch.all(g[et].edge_attr[:, PASS] == 1.0)  # hour 24: tide 39 cm, dry
    assert n_rr == rr.shape[1]


@needs_real
def test_close_road_persists_via_blocked_after_the_water_recedes():
    env = EWSEnv(_real_cfg("shaped"))
    graph, state, mask = env.reset(seed=0)
    cr, mon = _idx(env, "close_road"), _idx(env, "monitor")
    pcol, bcol = _col(graph, "road", "passability"), _col(graph, "road", "blocked")
    closed_at, target = None, None
    done = False
    while not done:
        a = cr if (closed_at is None and bool(mask[cr])) else mon
        graph, state, _, done, info = env.step(a)
        mask = info["mask"]
        if a == cr:
            closed_at, target = env.t, info["target_idx"]
            assert info["applied"] and target is not None
            assert graph["road"].x[target, bcol].item() == 1.0
    assert closed_at is not None, "close_road never legal on the 177 cm window"
    # Hour 24 (tide 39 cm): nothing is flooded, yet the closure holds.
    assert info["roads_flooded"] == []
    assert graph["road"].x[target, bcol].item() == 1.0
    assert graph["road"].x[target, pcol].item() == 0.0
    others = [i for i in range(graph["road"].x.shape[0]) if i != target]
    assert torch.all(graph["road"].x[others, pcol] == 1.0)
    for et in graph.edge_types:
        if not env._is_transport_edge_type(et):
            continue
        ei, ea = graph[et].edge_index, graph[et].edge_attr
        touches = torch.zeros(ei.shape[1], dtype=torch.bool)
        if et[0] == "road":
            touches |= ei[0] == target
        if et[2] == "road":
            touches |= ei[1] == target
        assert torch.all(ea[touches, PASS] == 0.0) and torch.all(ea[touches, BLK] == 1.0)
        assert torch.all(ea[~touches, PASS] == 1.0) and torch.all(ea[~touches, BLK] == 0.0)


def test_road_flooding_disabled_at_zero_threshold():
    cfg = _synth_cfg(mandate_mode="shaped")
    cfg["thresholds"]["road_impassable_depth_cm"] = 0.0
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    wcol, pcol = _col(graph, "road", "water_level"), _col(graph, "road", "passability")
    graph["road"].x[:, wcol] = 500.0  # would flood every road if enabled
    env._update_road_passability()
    assert torch.all(graph["road"].x[:, pcol] == 1.0)
    assert torch.all(graph[("road", "connects", "road")].edge_attr[:, PASS] == 1.0)


# ---------------------------------------------------------------------------
# 7. needless displacement

@needs_real
def test_displacement_counts_only_zones_not_under_water():
    env = EWSEnv(_real_cfg("shaped", latency=False))
    graph, _, _ = env.reset(seed=0)
    x = graph["residential"].x
    elev_col, evac_col, pop_col = (_col(graph, "residential", n) for n in ("elevation", "evacuated", "population"))
    zone = int(torch.argmin(x[:, elev_col]))            # lowest zone (72 cm)
    pop = float(x[zone, pop_col])
    P = env.total_population
    action = env.plan.action_by_id("monitor")
    info = {"resource_cost_charged": 0.0}

    env.t = int(np.argmax(env.hazards["tide"]))         # 177 cm: the zone is under water
    env._propagate_hazard_to_graph()
    unsafe_nobody_evacuated = env._residential_stats()["unsafe_pop"]
    assert unsafe_nobody_evacuated >= pop               # the zone is inundated
    x[zone, evac_col] = 1.0
    stats = env._residential_stats()
    assert stats["evacuated_pop"] == pytest.approx(pop)
    assert stats["displaced_needless_pop"] == 0.0
    # evacuated -> no longer exposed (everyone else still is)
    assert stats["unsafe_pop"] == pytest.approx(unsafe_nobody_evacuated - pop)
    _, c, terms = env._compute_reward_v2(action, info, 0.0)
    assert c["displaced"] == 0.0 and terms["displaced"] == 0.0
    assert c["displaced_total"] == pytest.approx(pop / P)

    env.t = 24                                          # 39 cm: the water has receded
    env._propagate_hazard_to_graph()
    stats = env._residential_stats()
    assert stats["evacuated_pop"] == pytest.approx(pop)
    assert stats["displaced_needless_pop"] == pytest.approx(pop)
    _, c, terms = env._compute_reward_v2(action, info, 0.0)
    assert c["displaced"] == pytest.approx(pop / P)
    assert terms["displaced"] == pytest.approx(-env.reward_weights_v2["displaced"] * pop / P)


# ---------------------------------------------------------------------------
# 8. effects: target before debit

def _synth_env_with_budget(budget: float) -> EWSEnv:
    cfg = _synth_cfg(mandate_mode="shaped", apply_latency=False)
    env = EWSEnv(cfg)
    env.reset(seed=0)
    env.state["resources"] = budget
    return env


def test_effects_charge_only_when_a_target_is_found():
    env = _synth_env_with_budget(1.0)
    action = env.plan.action_by_id("assisted_evacuation")
    mask = compute_mask(env.graph, env.plan, env.state)
    assert bool(mask[_idx(env, "assisted_evacuation")])
    _, st, info = apply_action(action, env.graph, env.plan, env.state)
    assert info["applied"] and info["target_idx"] is not None
    assert st["resources"] == 0.0
    assert info["resource_cost_charged"] == 1.0
    evac_col = _col(env.graph, "residential", "evacuated")
    assert env.graph["residential"].x[info["target_idx"], evac_col].item() == 1.0

    # No eligible target -> nothing applied, nothing charged.
    env = _synth_env_with_budget(1.0)
    env.graph["residential"].x[:, _col(env.graph, "residential", "evacuated")] = 1.0
    _, st, info = apply_action(action, env.graph, env.plan, env.state)
    assert not info["applied"] and info["target_idx"] is None
    assert st["resources"] == 1.0 and info["resource_cost_charged"] == 0.0


def test_begin_delayed_action_charges_only_when_staged():
    env = _synth_env_with_budget(1.0)
    action = env.plan.action_by_id("assisted_evacuation")
    _, st, info, pending = begin_delayed_action(action, env.graph, env.plan, env.state)
    assert pending is not None and pending["target_idx"] == info["target_idx"]
    assert st["resources"] == 0.0
    evac_col = _col(env.graph, "residential", "evacuated")
    assert env.graph["residential"].x[pending["target_idx"], evac_col].item() == IN_TRANSIT_EVACUATED

    env = _synth_env_with_budget(1.0)
    env.graph["residential"].x[:, evac_col] = 1.0
    _, st, info, pending = begin_delayed_action(action, env.graph, env.plan, env.state)
    assert pending is None and not info["applied"] and st["resources"] == 1.0


def test_apply_action_charge_resources_false_is_free():
    env = _synth_env_with_budget(0.0)
    action = env.plan.action_by_id("full_evacuation")
    _, st, info = apply_action(action, env.graph, env.plan, env.state, charge_resources=False)
    assert info["applied"] and st["resources"] == 0.0 and info["resource_cost_charged"] == 0.0
    evac_col = _col(env.graph, "residential", "evacuated")
    assert torch.all(env.graph["residential"].x[:, evac_col] == 1.0)


# ---------------------------------------------------------------------------
# 9. eval plan_compliance (threshold mode)

def _plan():
    return load_plan(REPO_ROOT / "plans" / "lido.yaml")


def _entries(plan, forecasts, actions, legal=("monitor",), **extra):
    mask = [aid in legal for aid in plan.action_ids]
    return [
        {"mask": list(mask), "action_id": a, "forecast_tide": f, **extra}
        for f, a in zip(forecasts, actions)
    ]


def test_compliance_threshold_obligations_ignore_the_mask():
    plan = _plan()
    forecasts = [60, 80, 115, 130, 155, 160, 120, 90]
    # Mandates never legal in the mask, yet the thresholds oblige them.
    traj = _entries(plan, forecasts, ["monitor"] * 8)
    assert compliance(traj, plan) == 0.0
    assert compliance(traj, plan, trigger="mask") == 1.0        # old rule: vacuous
    assert compliance(traj, plan, mode="legacy") == 1.0
    # Fired within K (+ latency) of the trigger -> satisfied.
    actions = ["monitor", "monitor", "monitor", "issue_alert", "monitor", "monitor", "full_evacuation", "monitor"]
    assert compliance(traj := _entries(plan, forecasts, actions), plan) == 1.0
    # issue_alert on time (t=2..4), full_evacuation late (trigger t=4, window 4..7 incl. latency 1)
    actions = ["monitor", "monitor", "issue_alert", "monitor", "monitor", "monitor", "monitor", "monitor"]
    assert compliance(_entries(plan, forecasts, actions), plan) == 0.5
    actions = ["monitor", "monitor", "monitor", "monitor", "monitor", "monitor", "monitor", "full_evacuation"]
    assert compliance(_entries(plan, forecasts, actions), plan) == 0.5


def test_compliance_threshold_one_shot_per_episode():
    plan = _plan()
    # Two crossings of the alert threshold: only the first one obliges.
    forecasts = [115, 90, 115, 90]
    traj = _entries(plan, forecasts, ["issue_alert", "monitor", "monitor", "monitor"])
    assert compliance(traj, plan) == 1.0


def test_compliance_auto_applied_and_enforced_mode():
    plan = _plan()
    forecasts = [60, 115, 155, 100]
    traj = _entries(plan, forecasts, ["monitor"] * 4)
    assert compliance(traj, plan) == 0.0
    assert compliance(traj, plan, mode="enforced") == 1.0
    traj[1]["mandates_auto"] = ["issue_alert"]
    assert compliance(traj, plan) == 0.5
    traj[2]["mandates_auto"] = ["full_evacuation"]
    assert compliance(traj, plan) == 1.0


def test_compliance_falls_back_to_mask_without_forecast():
    plan = _plan()
    legal_all = set(plan.action_ids)
    traj = [
        {"mask": [aid in {"monitor"} for aid in plan.action_ids], "action_id": "monitor"},
        {"mask": [aid in legal_all for aid in plan.action_ids], "action_id": "issue_alert"},
        {"mask": [aid in legal_all for aid in plan.action_ids], "action_id": "monitor"},
    ]
    # threshold requested, no forecast_tide anywhere -> mask transitions:
    # issue_alert fired on time, full_evacuation not -> 0.5
    assert compliance(traj, plan) == 0.5
    assert compliance(traj, plan, trigger="mask") == 0.5


def test_compliance_rejects_unknown_trigger_or_mode():
    plan = _plan()
    traj = _entries(plan, [60], ["monitor"])
    with pytest.raises(ValueError):
        compliance(traj, plan, trigger="nope")
    with pytest.raises(ValueError):
        compliance(traj, plan, mode="nope")


@needs_real
def test_env_info_feeds_eval_compliance_on_22nov2022():
    """Trajectory built from what run_eval will record (pre-step forecast_tide
    + post-step mandates_auto) reproduces the env's own obligation events."""
    env = EWSEnv(_real_cfg("enforced"))
    graph, state, mask = env.reset(seed=0)
    traj = []
    done = False
    while not done:
        entry = {"mask": mask.tolist(), "action_id": "monitor", "forecast_tide": state["forecast_tide"]}
        graph, state, _, done, info = env.step(_idx(env, "monitor"))
        entry["mandates_auto"] = info["mandates_auto"]
        traj.append(entry)
        mask = info["mask"]
    assert compliance(traj, plan := env.plan) == 1.0                # auto-applied
    stripped = [{k: v for k, v in e.items() if k != "mandates_auto"} for e in traj]
    assert compliance(stripped, plan) == 0.0                         # agent did nothing itself
    assert compliance(stripped, plan, mode="enforced") == 1.0
