"""Tests for reward v2 + the datum / habitability fidelity fixes.

Spec: REWARD_V2_DESIGN.md §1 (datum, habitability) and §2 (reward v2).

Runs on the real Lido graph (configs/lido_real.yaml) with named 24-h windows
from the ISPRA archive. The graph builder is being reworked concurrently
(zone elevations = medians of building elevations, reverse edges), so nothing
below depends on exact elevation values -- every assertion is an inequality
or an identity between two computations on the same env.

Covered:
  (a) every per-step |reward| <= 3 for all-monitor and evacuate-ASAP
  (b) all-monitor on 22 Nov 2022 has harm_ph > 0 and displaced_ph == 0;
      evacuate-ASAP has displaced_ph > 0 (and never more harm than monitor)
  (c) datum 23.56 + habitability 20: no unsafe population at t=0 of a LOW
      window; datum + habitability can only shrink the unsafe set
  (d) legacy regression: reward.version 1 + datum 0 + habitability 0 (+ the
      wave-2 legacy switches: mandate_mode legacy, no latency, no road
      flooding, T=24) gives exactly the pre-change reward, reconstructed here
      from raw graph + hazard data (not from the env's own components)
  (e) v2 components / terms keys, identities, and total_population

Wave 2: the default mandate mode is `enforced` (the env auto-applies the
mandates at their thresholds), so the "never displaced" all-monitor check
runs under `shaped`; the enforced case is asserted separately. `displaced`
is NEEDLESS displacement (evacuated from a zone not currently inundated);
`displaced_total` = evacuated_pop / P.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import COMPLIANCE_K, DEFAULT_WEIGHTS_V2, EWSEnv
from gnn_drl_ews.graph.schema import EDGE_FEATURES

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CFG = REPO_ROOT / "configs" / "lido_real.yaml"

SEVERE_EVENT = "2022-11-22 00:00"      # 177 cm peak, test-severe window
LOW_EVENT = "1996-08-22 22:00:00"      # low window (peak well below the alert threshold)

DATUM_OFFSET_CM = 23.56                # IGM42 zero = ZMPS + 23.56 cm
HABITABILITY_CM = 20.0

V2_COMPONENT_KEYS = {
    "harm", "displaced", "displaced_total", "cost", "connectivity", "compliance",
    "unsafe_pop", "evacuated_pop", "displaced_needless_pop", "depth_max",
    "safety",  # legacy key: run_eval reads -rc["safety"]
}
V2_TERM_KEYS = {"harm", "displaced", "cost", "connectivity", "compliance"}

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "data" / "cache" / "lido" / "census" / "sezioni_lido.gpkg").exists(),
    reason="real Lido caches not built (run pull_lido_gis / ingest_lido_hazards / pull_lido_census)",
)


# ---------------------------------------------------------------------------
# helpers

def _cfg(
    named_event: str,
    *,
    version: int = 2,
    datum: float = DATUM_OFFSET_CM,
    habitability: float = HABITABILITY_CM,
    legacy_graph: bool = False,
    mandate_mode: str | None = None,
) -> dict:
    cfg = load_config(REAL_CFG)
    cfg["hazards"]["mode"] = "named_event"
    cfg["hazards"]["named_event"] = named_event
    cfg["hazards"]["datum_offset_cm"] = datum
    cfg["thresholds"]["habitability_depth_cm"] = habitability
    cfg["reward"]["version"] = version
    if mandate_mode is not None:
        cfg["plan"]["mandate_mode"] = mandate_mode
    if legacy_graph:
        # Pre-fix graph: DEM sampled at the zone centroid, one-directional
        # edges, graph seed 0 (what reset(seed=0) used to write into config).
        cfg["graph"]["zone_elevation"] = "centroid_point"
        cfg["graph"]["add_reverse_edges"] = False
        cfg["graph"]["seed"] = 0
        # Pre-wave-2 env mechanics: mask-flip compliance, immediate effects,
        # roads never flood, 24-h hazard array (hours 1..23 + 23 scored).
        cfg["plan"]["mandate_mode"] = "legacy"
        cfg["plan"]["apply_latency"] = False
        cfg["thresholds"]["road_impassable_depth_cm"] = 0.0
        cfg["hazards"]["T"] = 24
        cfg["hazards"]["forecast_horizons"] = []
    return cfg


def _idx(env: EWSEnv, action_id: str) -> int:
    return env.plan.action_ids.index(action_id)


def _all_monitor(env: EWSEnv, mask: torch.Tensor) -> int:
    return _idx(env, "monitor")


def _evacuate_asap(env: EWSEnv, mask: torch.Tensor) -> int:
    ev = _idx(env, "assisted_evacuation")
    return ev if bool(mask[ev]) else _idx(env, "monitor")


def _rollout(env: EWSEnv, policy, seed: int = 0) -> list[dict]:
    """Roll one episode; return one row per step with the env's diagnostics."""
    graph, state, mask = env.reset(seed=seed)
    rows: list[dict] = []
    done = False
    while not done:
        a = policy(env, mask)
        graph, state, r, done, info = env.step(a)
        rows.append({
            "t": env.t,
            "action": env.plan.action_ids[a],
            "reward": float(r),
            "components": dict(info["reward_components"]),
            "terms": dict(info.get("reward_terms", {})),
            "mask": mask.clone(),
            "auto": list(info.get("mandates_auto", [])),
        })
        mask = info["mask"]
    assert len(rows) == env.episode_steps
    return rows


# ---------------------------------------------------------------------------
# config

def test_lido_real_config_declares_v2_datum_and_habitability():
    cfg = load_config(REAL_CFG)
    assert int(cfg["reward"]["version"]) == 2
    assert float(cfg["hazards"]["datum_offset_cm"]) == pytest.approx(DATUM_OFFSET_CM)
    assert float(cfg["thresholds"]["habitability_depth_cm"]) == pytest.approx(HABITABILITY_CM)
    assert {k: float(v) for k, v in cfg["reward"]["weights_v2"].items()} == DEFAULT_WEIGHTS_V2


def test_default_config_keeps_legacy_reward():
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert int(cfg["reward"]["version"]) == 1
    assert float(cfg["hazards"]["datum_offset_cm"]) == 0.0
    assert float(cfg["thresholds"]["habitability_depth_cm"]) == 0.0


# ---------------------------------------------------------------------------
# (a) bounded per-step reward

@pytest.mark.parametrize("policy", [_all_monitor, _evacuate_asap], ids=["all_monitor", "evacuate_asap"])
def test_v2_per_step_reward_is_bounded(policy):
    env = EWSEnv(_cfg(SEVERE_EVENT))
    rows = _rollout(env, policy)
    worst = max(abs(r["reward"]) for r in rows)
    assert worst <= 3.0, f"|r_t| = {worst:.3f} exceeds the v2 design bound"
    for r in rows:
        c = r["components"]
        assert 0.0 <= c["harm"] <= 1.0
        assert 0.0 <= c["displaced"] <= 1.0
        assert 0.0 <= c["cost"] <= 1.0
        assert 0.0 <= c["connectivity"] <= 1.0
        assert c["compliance"] in (-2.0, -1.0, 0.0, 1.0, 2.0)


# ---------------------------------------------------------------------------
# (b) harm / displacement on the severe window

def test_v2_all_monitor_is_harmed_and_never_displaced():
    """Under `shaped` (no env-enforced mandates) all-monitor never evacuates."""
    env = EWSEnv(_cfg(SEVERE_EVENT, mandate_mode="shaped"))
    rows = _rollout(env, _all_monitor)
    harm_ph = sum(r["components"]["harm"] for r in rows)
    displaced_ph = sum(r["components"]["displaced"] for r in rows)
    assert harm_ph > 0.0, "the 177 cm surge must inundate at least one zone above habitability depth"
    assert displaced_ph == 0.0
    assert all(r["components"]["evacuated_pop"] == 0.0 for r in rows)
    assert max(r["components"]["depth_max"] for r in rows) >= HABITABILITY_CM


def test_v2_all_monitor_enforced_is_displaced_by_the_auto_evacuation():
    """Under the default `enforced` mode the env orders the full evacuation
    at the 150 cm threshold, so even all-monitor ends up displaced and its
    harm stops once the evacuation lands."""
    env = EWSEnv(_cfg(SEVERE_EVENT, mandate_mode="enforced"))
    rows = _rollout(env, _all_monitor)
    assert env.mandate_mode == "enforced"
    assert any("full_evacuation" in r["auto"] for r in rows)
    assert sum(r["components"]["displaced"] for r in rows) > 0.0
    assert rows[-1]["components"]["evacuated_pop"] == pytest.approx(env.total_population)
    assert rows[-1]["components"]["unsafe_pop"] == 0.0
    assert all(r["components"]["compliance"] == 0.0 for r in rows)


def test_v2_evacuate_asap_is_displaced_and_never_more_harmed_than_monitor():
    mon_rows = _rollout(EWSEnv(_cfg(SEVERE_EVENT)), _all_monitor)
    asap_rows = _rollout(EWSEnv(_cfg(SEVERE_EVENT)), _evacuate_asap)
    displaced_ph = sum(r["components"]["displaced"] for r in asap_rows)
    assert displaced_ph > 0.0
    assert any(r["action"] == "assisted_evacuation" for r in asap_rows)
    # Evacuation only removes nodes from the unsafe set; the hazard is the same.
    for m, a in zip(mon_rows, asap_rows):
        assert a["components"]["unsafe_pop"] <= m["components"]["unsafe_pop"] + 1e-6
    # ...and every evacuated person is charged every remaining hour.
    evac = [r["components"]["evacuated_pop"] for r in asap_rows]
    assert all(b >= a for a, b in zip(evac, evac[1:])), "evacuated_pop must be non-decreasing"


# ---------------------------------------------------------------------------
# (c) datum + habitability

def test_low_window_has_no_unsafe_population_at_t0():
    env = EWSEnv(_cfg(LOW_EVENT))
    env.reset(seed=0)
    assert env.t == 0
    assert (env._unsafe_population_count() or 0.0) == 0.0
    assert env._residential_stats()["unsafe_pop"] == 0.0
    # forecast_tide stays in gauge datum (cm ZMPS): not shifted by the offset.
    assert env.state["forecast_tide"] == pytest.approx(float(env.hazards["tide"][1]))


def test_datum_and_habitability_only_shrink_the_unsafe_set():
    """Raising the datum offset and the habitability threshold can only make
    fewer people unsafe at every step (same graph, same hazard)."""
    legacy = _rollout(EWSEnv(_cfg(SEVERE_EVENT, datum=0.0, habitability=0.0)), _all_monitor)
    fixed = _rollout(EWSEnv(_cfg(SEVERE_EVENT)), _all_monitor)
    for lo, hi in zip(fixed, legacy):
        assert lo["components"]["unsafe_pop"] <= hi["components"]["unsafe_pop"] + 1e-6
        assert lo["components"]["depth_max"] <= hi["components"]["depth_max"] + 1e-6
    # The 22 Nov 2022 tide sweeps 52..177 cm in hourly steps, so some hour
    # sits inside the (elev, elev + offset + habitability) band of some zone.
    assert sum(r["components"]["unsafe_pop"] for r in fixed) < sum(
        r["components"]["unsafe_pop"] for r in legacy
    )


def test_datum_offset_shifts_water_level_by_offset():
    """Effective depth with the offset == depth without it minus the offset
    (clamped at 0) -- checked node-wise at the peak, so the state does not
    depend on the policy or any prior step."""
    cfg0 = _cfg(SEVERE_EVENT, datum=0.0, habitability=0.0)
    cfg1 = _cfg(SEVERE_EVENT, datum=DATUM_OFFSET_CM, habitability=0.0)
    e0, e1 = EWSEnv(cfg0), EWSEnv(cfg1)
    g0, _, _ = e0.reset(seed=0)
    g1, _, _ = e1.reset(seed=0)
    # jump both envs to the same hour without stepping (pure propagation)
    peak = int(np.argmax(e0.hazards["tide"]))
    e0.t = e1.t = peak
    e0._propagate_hazard_to_graph()
    e1._propagate_hazard_to_graph()
    names = list(g0["residential"].feature_names)
    wl = names.index("water_level")
    lt = names.index("local_flood_threshold")
    base = float(cfg0["thresholds"]["road_flood_default"])
    barrier = torch.clamp(g0["residential"].x[:, lt] - base, min=0.0)
    # undo the barrier to compare raw clamp(tide - elev, 0) levels
    raw0 = g0["residential"].x[:, wl] + barrier * (g0["residential"].x[:, wl] > 0)
    raw1 = g1["residential"].x[:, wl] + barrier * (g1["residential"].x[:, wl] > 0)
    # Where the offset run is still wet, the difference is exactly the offset.
    wet = g1["residential"].x[:, wl] > 0
    assert wet.any()
    assert torch.allclose(raw0[wet] - raw1[wet], torch.full_like(raw0[wet], DATUM_OFFSET_CM), atol=1e-3)
    # Where the offset run is dry, the no-offset level is at most the offset.
    assert bool((g0["residential"].x[:, wl][~wet] <= DATUM_OFFSET_CM + 1e-3).all())


# ---------------------------------------------------------------------------
# (d) legacy regression

def _legacy_reward_reconstruction(env: EWSEnv, graph, rows: list[dict]) -> list[float]:
    """Pre-change v1 reward for an ALL-MONITOR rollout, rebuilt from raw graph
    + hazard data and the plan thresholds:

        r_t = w_s * (-unsafe_t)/100 + w_c * conn + w_d * (-damage_t)/100
              - w_r * 0 + w_m * m_t

    unsafe_t   = sum pop_i over nodes with depth_i > 0 and not evacuated,
                 depth_i = max(0, max(0, tide_t - elev_i) - barrier_i)
        (tide in cm gauge datum, no offset; barrier_i = max(0, local_th_i - 90))
    damage_t   = max(0, unsafe_t - unsafe_{t-1})
    conn       = fraction of road<->road edges with passability > 0 (constant
                 under all-monitor)
    m_t        = -1 on the step the K-window of a never-fired mandate closes
                 (mask flips false->true at obs k, penalty at step k+K+1), else 0.
    """
    w = env.reward_weights
    tide = np.asarray(env.hazards["tide"], dtype=np.float64)
    T = env.T
    names = list(graph["residential"].feature_names)
    x = graph["residential"].x  # float32, unchanged under all-monitor except water_level
    elev = x[:, names.index("elevation")]
    pop_col = names.index("population")
    base = float(env.config["thresholds"]["road_flood_default"])
    barrier = torch.clamp(x[:, names.index("local_flood_threshold")] - base, min=0.0)
    evacuated = x[:, names.index("evacuated")] >= 0.5
    assert not evacuated.any()

    def unsafe_at(idx: int) -> float:
        level = torch.clamp(float(tide[idx]) - elev, min=0.0)
        level = torch.clamp(level - barrier, min=0.0)
        m = (level > 0) & ((level + barrier) > 1e-3) & ~evacuated
        return float(x[m, pop_col].sum().item())

    et = ("road", "connects", "road")
    pa = graph[et].edge_attr[:, EDGE_FEATURES.index("passability")]
    conn = float((pa > 0).float().mean().item())

    # Mandate windows under all-monitor (never fired -> -1 when the window closes).
    thr = {
        "issue_alert": float(env.plan.thresholds["alert_tide"]),
        "full_evacuation": float(env.plan.thresholds["full_evac"]),
    }
    forecast = [float(tide[min(k + 1, T - 1)]) for k in range(env.episode_steps)]
    penalty_step: dict[str, int | None] = {}
    for mid, th in thr.items():
        trig = None
        for k in range(env.episode_steps):
            legal = forecast[k] >= th
            was = (forecast[k - 1] >= th) if k > 0 else False
            if legal and not was:
                trig = k
                break
        penalty_step[mid] = None if trig is None else trig + COMPLIANCE_K + 1

    rewards = []
    prev_unsafe = unsafe_at(0)
    for k in range(env.episode_steps):
        idx = min(k + 1, T - 1)
        unsafe = unsafe_at(idx)
        damage = max(0.0, unsafe - prev_unsafe)
        m = sum(-1.0 for mid, ps in penalty_step.items() if ps == k)
        r = (
            float(w["safety"]) * (-unsafe) / 100.0
            + float(w["connectivity"]) * conn
            + float(w["damage"]) * (-damage) / 100.0
            - float(w["resource_cost"]) * 0.0
            + float(w["compliance"]) * m
        )
        rewards.append(r)
        prev_unsafe = unsafe
    return rewards


def test_legacy_v1_reward_is_untouched():
    cfg = _cfg(SEVERE_EVENT, version=1, datum=0.0, habitability=0.0, legacy_graph=True)
    cfg["reward"]["weights"]["compliance"] = 1.0  # exercise the shaping term too
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    graph_at_reset = copy.deepcopy(graph)
    rows = _rollout(env, _all_monitor)

    expected = _legacy_reward_reconstruction(env, graph_at_reset, rows)
    got = [r["reward"] for r in rows]
    np.testing.assert_allclose(got, expected, atol=1e-6)

    # The old reward must actually bite on this window (not a trivially-zero
    # comparison): unsafe population from hour 0 and two missed mandates.
    assert min(got) < -1.0
    assert sum(1 for r in rows if r["components"]["compliance"] == -1.0) == 2

    # Component-level identity (same reconstruction as test_env_compliance).
    w = cfg["reward"]["weights"]
    for r in rows:
        c = r["components"]
        assert {"safety", "connectivity", "damage", "resource_cost", "compliance"} <= set(c)
        base = (
            float(w["safety"]) * c["safety"] / 100.0
            + float(w["connectivity"]) * c["connectivity"]
            + float(w["damage"]) * (-c["damage"]) / 100.0
            - float(w["resource_cost"]) * c["resource_cost"]
        )
        assert abs(r["reward"] - (base + float(w["compliance"]) * c["compliance"])) < 1e-6
        assert "harm" not in c  # v1 components are the legacy set only


def test_legacy_v1_ignores_weights_v2():
    """Changing weights_v2 must not move a v1 reward."""
    cfg_a = _cfg(SEVERE_EVENT, version=1, datum=0.0, habitability=0.0, legacy_graph=True)
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["reward"]["weights_v2"] = {"harm": 99.0, "displaced": 99.0, "cost": 99.0,
                                     "connectivity": 99.0, "compliance": 99.0}
    ra = [r["reward"] for r in _rollout(EWSEnv(cfg_a), _all_monitor)]
    rb = [r["reward"] for r in _rollout(EWSEnv(cfg_b), _all_monitor)]
    assert ra == rb


# ---------------------------------------------------------------------------
# (e) components / terms / identities

@pytest.mark.parametrize("mandate_mode", ["enforced", "shaped"])
@pytest.mark.parametrize("policy", [_all_monitor, _evacuate_asap], ids=["all_monitor", "evacuate_asap"])
def test_v2_components_terms_and_identities(policy, mandate_mode):
    cfg = _cfg(SEVERE_EVENT, mandate_mode=mandate_mode)
    env = EWSEnv(cfg)
    graph, _, _ = env.reset(seed=0)
    names = list(graph["residential"].feature_names)
    P = float(graph["residential"].x[:, names.index("population")].sum().item())
    assert env.total_population == pytest.approx(P)
    assert P > 0.0

    w = {k: float(v) for k, v in cfg["reward"]["weights_v2"].items()}
    budget = float(cfg["resources"]["initial_budget"])
    rows = _rollout(env, policy)
    for r in rows:
        c, terms = r["components"], r["terms"]
        assert V2_COMPONENT_KEYS <= set(c), set(c)
        assert set(terms) == V2_TERM_KEYS
        assert "damage" not in c  # no damage term in v2

        # component identities
        assert c["safety"] == -c["unsafe_pop"]
        assert c["harm"] == pytest.approx(c["unsafe_pop"] / P)
        # displaced = NEEDLESS displacement (evacuated from a zone not inundated)
        assert c["displaced"] == pytest.approx(c["displaced_needless_pop"] / P)
        assert c["displaced_total"] == pytest.approx(c["evacuated_pop"] / P)
        assert c["displaced_needless_pop"] <= c["evacuated_pop"] + 1e-6
        act = env.plan.action_by_id(r["action"])
        assert c["cost"] == pytest.approx(act.resource_cost / budget)
        assert c["depth_max"] >= 0.0

        # weighted terms and the reward formula (spec §2; §8: w_m forced to 0
        # under enforced mandates)
        w_m = 0.0 if mandate_mode == "enforced" else w["compliance"]
        assert terms["harm"] == pytest.approx(-w["harm"] * c["harm"])
        assert terms["displaced"] == pytest.approx(-w["displaced"] * c["displaced"])
        assert terms["cost"] == pytest.approx(-w["cost"] * c["cost"])
        assert terms["connectivity"] == pytest.approx(-w["connectivity"] * (1.0 - c["connectivity"]))
        assert terms["compliance"] == pytest.approx(w_m * c["compliance"])
        formula = (
            -w["harm"] * c["harm"]
            - w["displaced"] * c["displaced"]
            - w["cost"] * c["cost"]
            - w["connectivity"] * (1.0 - c["connectivity"])
            + w_m * c["compliance"]
        )
        assert r["reward"] == pytest.approx(formula, abs=1e-9)
        assert r["reward"] == pytest.approx(sum(terms.values()), abs=1e-9)


def test_v2_weights_override_from_config():
    cfg = _cfg(SEVERE_EVENT)
    cfg["reward"]["weights_v2"] = {"displaced": 0.4}  # partial override, rest default
    env = EWSEnv(cfg)
    assert env.reward_weights_v2 == {**DEFAULT_WEIGHTS_V2, "displaced": 0.4}
    rows = _rollout(env, _evacuate_asap)
    for r in rows:
        assert r["terms"]["displaced"] == pytest.approx(-0.4 * r["components"]["displaced"])


def test_reset_cached_reports_same_total_population():
    env = EWSEnv(_cfg(SEVERE_EVENT))
    env.reset_cached(seed=0)
    p1 = env.total_population
    env.reset_cached(seed=1)
    assert env.total_population == p1 > 0.0
