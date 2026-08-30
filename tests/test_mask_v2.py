"""Mask v2 tests (REWARD_V2_DESIGN.md §8 — "Mask one-shots" + target selection).

Covers, on the Lido-shaped synthetic graph (configs/lido_synthetic.yaml):
  - target selection ranks eligible nodes by forecast depth, then lowest
    elevation, then highest population (was: highest *current* water level,
    which is 0 for every node before the surge, so index 0 won);
  - in-transit nodes (evacuated == 0.5) are not re-selectable;
  - issue_alert is a one-shot on `preparedness` (legacy states without the
    key still allow the alert);
  - open_shelter is illegal once every shelter is active;
  - the shelter-path predicate ignores the `rev_*` edge types.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.data import build_graph
from gnn_drl_ews.data.builder import REVERSE_PREFIX, add_reverse_edges
from gnn_drl_ews.graph.schema import EDGE_FEATURES, feature_index
from gnn_drl_ews.plan import load_plan
from gnn_drl_ews.plan.mask import (
    _exists_passable_path_to_shelter,
    compute_mask,
    select_target,
)

PASS_COL = EDGE_FEATURES.index("passability")


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "lido_synthetic.yaml")


def _plan(cfg: dict):
    return load_plan(REPO_ROOT / cfg["plan"]["path"])


def _graph_and_plan():
    cfg = _cfg()
    return build_graph(cfg), _plan(cfg)


def _state(forecast_tide: float = 80.0, preparedness: float | bool = 0, resources: float = 5.0) -> dict:
    return {
        "t": 0,
        "T": 24,
        "forecast_tide": forecast_tide,
        "preparedness": preparedness,
        "resources": resources,
    }


def _col(g, node_type: str, name: str) -> int:
    return feature_index(list(g[node_type].feature_names), name)


def _legal(mask: torch.Tensor, plan, action_id: str) -> bool:
    return bool(mask[plan.action_ids.index(action_id)])


def _evac_eligible(g) -> list[int]:
    """Residential nodes satisfying assisted_evacuation's node preconditions."""
    evac = _col(g, "residential", "evacuated")
    x = g["residential"].x
    return [
        i for i in range(x.shape[0])
        if float(x[i, evac]) == 0.0 and _exists_passable_path_to_shelter(g, "residential", i)
    ]


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------

def test_target_picks_highest_forecast_depth():
    g, plan = _graph_and_plan()
    fwl, elev = _col(g, "residential", "forecast_water_level"), _col(g, "residential", "elevation")
    x = g["residential"].x
    x[:, fwl] = 0.0
    eligible = _evac_eligible(g)
    assert len(eligible) >= 2, "synthetic graph should leave several zones evacuable"
    # Highest-elevation eligible zone: the elevation tie-break would never
    # pick it, so a win here can only come from the forecast term.
    k = max(eligible, key=lambda i: float(x[i, elev]))
    x[k, fwl] = 50.0
    st = _state()
    assert select_target(plan.action_by_id("assisted_evacuation"), g, plan, st) == k
    assert select_target(plan.action_by_id("deploy_sandbags"), g, plan, st) == k
    # A deeper forecast elsewhere takes over.
    other = min(eligible, key=lambda i: float(x[i, elev]))
    x[other, fwl] = 80.0
    assert select_target(plan.action_by_id("assisted_evacuation"), g, plan, st) == other


def test_target_all_zero_forecast_picks_lowest_elevation_not_index_zero():
    g, plan = _graph_and_plan()
    fwl, elev = _col(g, "residential", "forecast_water_level"), _col(g, "residential", "elevation")
    x = g["residential"].x
    x[:, fwl] = 0.0
    x[0, elev] = 999.0  # index 0 stays eligible but is now the worst target
    eligible = _evac_eligible(g)
    assert 0 in eligible
    expected = min(eligible, key=lambda i: float(x[i, elev]))
    chosen = select_target(plan.action_by_id("assisted_evacuation"), g, plan, _state())
    assert chosen == expected
    assert chosen != 0, "pre-surge selection must not degenerate to index 0"


def test_target_population_breaks_forecast_and_elevation_ties():
    g, plan = _graph_and_plan()
    fwl = _col(g, "residential", "forecast_water_level")
    elev = _col(g, "residential", "elevation")
    pop = _col(g, "residential", "population")
    x = g["residential"].x
    x[:, fwl] = 0.0
    eligible = _evac_eligible(g)
    a, b = eligible[0], eligible[1]
    x[a, elev] = 1.0
    x[b, elev] = 1.0  # joint lowest elevation, joint zero forecast
    x[a, pop], x[b, pop] = 10.0, 500.0
    action = plan.action_by_id("assisted_evacuation")
    assert select_target(action, g, plan, _state()) == b
    x[a, pop], x[b, pop] = 500.0, 10.0
    assert select_target(action, g, plan, _state()) == a


def test_close_road_falls_back_to_current_water_level():
    """Roads carry no forecast_water_level / population: primary term falls
    back to `water_level`, and the road with the deeper water is closed first."""
    g, plan = _graph_and_plan()
    wl, th = _col(g, "road", "water_level"), _col(g, "road", "flood_threshold")
    x = g["road"].x
    action = plan.action_by_id("close_road")
    st = _state()
    assert not _legal(compute_mask(g, plan, st), plan, "close_road")  # all roads dry
    r1, r2 = 1, 3
    x[r1, wl] = float(x[r1, th]) + 5.0
    x[r2, wl] = float(x[r2, th]) + 40.0
    assert _legal(compute_mask(g, plan, st), plan, "close_road")
    assert select_target(action, g, plan, st) == r2


# ---------------------------------------------------------------------------
# evacuated semantics: 0.0 free, 0.5 in transit, 1.0 evacuated
# ---------------------------------------------------------------------------

def test_in_transit_nodes_are_not_reselectable():
    g, plan = _graph_and_plan()
    fwl, elev, evac = (
        _col(g, "residential", "forecast_water_level"),
        _col(g, "residential", "elevation"),
        _col(g, "residential", "evacuated"),
    )
    x = g["residential"].x
    x[:, fwl] = 0.0
    action = plan.action_by_id("assisted_evacuation")
    st = _state()
    first = select_target(action, g, plan, st)
    x[first, evac] = 0.5  # dispatched, still on the road
    second = select_target(action, g, plan, st)
    assert second is not None and second != first
    remaining = [i for i in _evac_eligible(g)]
    assert second == min(remaining, key=lambda i: float(x[i, elev]))
    assert first not in remaining

    # Everyone in transit or evacuated -> action leaves the mask entirely.
    x[:, evac] = 0.5
    assert not _legal(compute_mask(g, plan, st), plan, "assisted_evacuation")
    assert select_target(action, g, plan, st) is None
    x[:, evac] = 1.0
    assert not _legal(compute_mask(g, plan, st), plan, "assisted_evacuation")


# ---------------------------------------------------------------------------
# One-shots
# ---------------------------------------------------------------------------

def test_issue_alert_one_shot_on_preparedness():
    g, plan = _graph_and_plan()
    alert = float(plan.thresholds["alert_tide"])
    assert _legal(compute_mask(g, plan, _state(alert, preparedness=0)), plan, "issue_alert")
    assert _legal(compute_mask(g, plan, _state(alert + 10.0, preparedness=0.0)), plan, "issue_alert")
    assert not _legal(compute_mask(g, plan, _state(alert + 10.0, preparedness=1)), plan, "issue_alert")
    assert not _legal(compute_mask(g, plan, _state(alert + 10.0, preparedness=True)), plan, "issue_alert")
    # Threshold still binds when the latch is clear.
    assert not _legal(compute_mask(g, plan, _state(alert - 1.0, preparedness=0)), plan, "issue_alert")


def test_issue_alert_legacy_state_without_preparedness_key():
    g, plan = _graph_and_plan()
    st = _state(120.0)
    del st["preparedness"]
    assert _legal(compute_mask(g, plan, st), plan, "issue_alert")
    # The effects layer historically wrote `flag_preparedness`; the latch
    # must hold under that spelling too.
    st["flag_preparedness"] = True
    assert not _legal(compute_mask(g, plan, st), plan, "issue_alert")


def test_open_shelter_illegal_once_all_shelters_active():
    g, plan = _graph_and_plan()
    active, elev = _col(g, "shelter", "shelter_active"), _col(g, "shelter", "elevation")
    x = g["shelter"].x
    action = plan.action_by_id("open_shelter")
    st = _state()
    assert _legal(compute_mask(g, plan, st), plan, "open_shelter")
    # With every shelter inactive the lowest-elevation one is activated first.
    assert select_target(action, g, plan, st) == int(torch.argmin(x[:, elev]).item())

    x[:, active] = 1.0
    assert not _legal(compute_mask(g, plan, st), plan, "open_shelter")
    assert select_target(action, g, plan, st) is None

    j = x.shape[0] - 1
    x[j, active] = 0.0
    assert _legal(compute_mask(g, plan, st), plan, "open_shelter")
    assert select_target(action, g, plan, st) == j


# ---------------------------------------------------------------------------
# Path predicate vs reverse edge types
# ---------------------------------------------------------------------------

def _paths(g) -> list[bool]:
    n = g["residential"].x.shape[0]
    return [_exists_passable_path_to_shelter(g, "residential", i) for i in range(n)]


def test_path_predicate_is_invariant_to_reverse_edges():
    cfg = _cfg()
    cfg["graph"]["add_reverse_edges"] = False
    g_fwd = build_graph(cfg)
    assert not any(rel.startswith(REVERSE_PREFIX) for _, rel, _ in g_fwd.edge_types)
    g_rev = add_reverse_edges(copy.deepcopy(g_fwd))
    assert any(rel.startswith(REVERSE_PREFIX) for _, rel, _ in g_rev.edge_types)
    plan = _plan(cfg)
    st = _state()

    base = _paths(g_fwd)
    assert any(base), "synthetic graph should route at least one zone to a shelter"
    assert base == _paths(g_rev)
    assert torch.equal(compute_mask(g_fwd, plan, st), compute_mask(g_rev, plan, st))
    evac = plan.action_by_id("assisted_evacuation")
    assert select_target(evac, g_fwd, plan, st) == select_target(evac, g_rev, plan, st)

    # Sever one zone's access road (forward type only, in both graphs): the
    # answer flips for that zone and stays identical across the two graphs.
    i0 = base.index(True)
    for g in (g_fwd, g_rev):
        et = ("residential", "uses", "road")
        sel = g[et].edge_index[0] == i0
        g[et].edge_attr[sel, PASS_COL] = 0.0
    after = _paths(g_fwd)
    assert after[i0] is False
    assert after == _paths(g_rev)

    # Sever every road -> shelter link: nobody reaches a shelter, in either graph.
    for g in (g_fwd, g_rev):
        g[("road", "leads_to", "shelter")].edge_attr[:, PASS_COL] = 0.0
    assert not any(_paths(g_fwd))
    assert not any(_paths(g_rev))
    assert not _legal(compute_mask(g_rev, plan, st), plan, "assisted_evacuation")
