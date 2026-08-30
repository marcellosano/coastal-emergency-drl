"""Graph v2 fidelity fixes (REWARD_V2_DESIGN §1, part A).

  (a) `graph.seed` pins the geometry: different episode seeds (config["seed"],
      which env.reset(seed=...) overwrites) with the same graph.seed give an
      identical graph.
  (b) `graph.zone_elevation = median_buildings` (default) lifts the lowest
      Lido zones off the canal-side DEM samples that `centroid_point` (legacy)
      picks up (10/35/38 cm under seed 2).
  (c) `graph.add_reverse_edges` adds (dst, rev_<rel>, src) with flipped
      indices and cloned attrs, so depot / hazard_zone stop being source-only
      and the PyG HeteroConv warning goes away.
  (d) the synthetic path still builds and runs an episode.

The OSM tests are skipped when the Lido caches are not built.
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config  # noqa: E402
from gnn_drl_ews.data import build_graph  # noqa: E402
from gnn_drl_ews.data.builder import add_reverse_edges, graph_seed  # noqa: E402
from gnn_drl_ews.graph.schema import EDGE_TYPES  # noqa: E402

REAL_CFG = REPO_ROOT / "configs" / "lido_real.yaml"
SYNTH_CFG = REPO_ROOT / "configs" / "lido_synthetic.yaml"

HAS_LIDO_CACHE = (REPO_ROOT / "data" / "cache" / "lido" / "dem_lido.tif").exists() and (
    REPO_ROOT / "data" / "cache" / "lido" / "census" / "sezioni_lido.gpkg"
).exists()
needs_lido = pytest.mark.skipif(not HAS_LIDO_CACHE, reason="real Lido caches not built")

PYG_SOURCE_ONLY_WARNING = "do not get updated during message passing"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _real_cfg() -> dict:
    """lido_real config with cache paths made absolute (tests may run from any cwd)."""
    cfg = load_config(REAL_CFG)
    for section in ("graph", "hazards", "demography"):
        cd = (cfg.get(section) or {}).get("cache_dir")
        if cd and not Path(cd).is_absolute():
            cfg[section]["cache_dir"] = str(REPO_ROOT / cd)
    return cfg


_BUILD_CACHE: dict[tuple, object] = {}


def _build_real(*, episode_seed: int, graph_seed_: int | None = 2,
                zone_elevation: str = "median_buildings",
                add_reverse: bool = True):
    """Build (and memoise — ~5 s each) a lido_real graph for the given knobs."""
    key = (episode_seed, graph_seed_, zone_elevation, add_reverse)
    if key not in _BUILD_CACHE:
        cfg = _real_cfg()
        cfg["seed"] = episode_seed
        cfg["graph"]["seed"] = graph_seed_
        cfg["graph"]["zone_elevation"] = zone_elevation
        cfg["graph"]["add_reverse_edges"] = add_reverse
        _BUILD_CACHE[key] = build_graph(cfg)
    return copy.deepcopy(_BUILD_CACHE[key])


def _feat(graph, node_type: str, name: str) -> np.ndarray:
    names = list(graph[node_type].feature_names)
    return graph[node_type].x[:, names.index(name)].numpy()


# ---------------------------------------------------------------------------
# graph_seed resolution
# ---------------------------------------------------------------------------

def test_graph_seed_prefers_graph_block_and_falls_back_to_top_level():
    assert graph_seed({"seed": 5, "graph": {"seed": 2}}) == 2
    assert graph_seed({"seed": 5, "graph": {"seed": None}}) == 5
    assert graph_seed({"seed": 5, "graph": {}}) == 5
    assert graph_seed({"graph": {}}) == 0


def test_default_config_declares_v2_graph_knobs():
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg["graph"]["zone_elevation"] == "median_buildings"
    assert cfg["graph"]["add_reverse_edges"] is True
    assert cfg["graph"].get("seed") is None
    real = load_config(REAL_CFG)
    assert real["graph"]["seed"] == 2


# ---------------------------------------------------------------------------
# (a) graph.seed pins the geometry against episode seeds
# ---------------------------------------------------------------------------

@needs_lido
def test_graph_is_invariant_to_episode_seed_when_graph_seed_pinned():
    g_a = _build_real(episode_seed=0)
    g_b = _build_real(episode_seed=7)
    np.testing.assert_array_equal(_feat(g_a, "residential", "elevation"),
                                  _feat(g_b, "residential", "elevation"))
    np.testing.assert_array_equal(_feat(g_a, "residential", "population"),
                                  _feat(g_b, "residential", "population"))
    # Thresholds / capacities are drawn from the same rng -> whole tensors match.
    for nt in ("residential", "road", "shelter"):
        assert torch.equal(g_a[nt].x, g_b[nt].x), f"{nt}.x differs across episode seeds"
    for et in g_a.edge_types:
        assert torch.equal(g_a[et].edge_index, g_b[et].edge_index)
        assert torch.equal(g_a[et].edge_attr, g_b[et].edge_attr)


@needs_lido
def test_graph_changes_with_graph_seed():
    """Sanity: the pin is what matters — a different graph.seed re-clusters."""
    g_2 = _build_real(episode_seed=0, graph_seed_=2)
    g_0 = _build_real(episode_seed=0, graph_seed_=0)
    assert not np.array_equal(np.sort(_feat(g_2, "residential", "elevation")),
                              np.sort(_feat(g_0, "residential", "elevation")))


# ---------------------------------------------------------------------------
# (b) zone elevation: median over building centroids vs centroid point
# ---------------------------------------------------------------------------

@needs_lido
def test_median_buildings_lifts_lowest_zones_above_centroid_point():
    e_median = _feat(_build_real(episode_seed=0, zone_elevation="median_buildings"),
                     "residential", "elevation")
    e_point = _feat(_build_real(episode_seed=0, zone_elevation="centroid_point"),
                    "residential", "elevation")
    assert e_median.shape == e_point.shape == (15,)
    assert np.all(np.isfinite(e_median))
    # Spec: seed-2 zones become 72-195 cm under the median (lowest 72); the
    # legacy point sample gives 10/35/38 cm for the three lowest zones.
    assert e_median.min() >= 50.0, f"median_buildings min = {e_median.min():.1f} cm"
    assert e_point.min() < 40.0, f"centroid_point min = {e_point.min():.1f} cm"
    # Populations do not depend on the elevation mode (same clusters).
    np.testing.assert_array_equal(
        _feat(_build_real(episode_seed=0, zone_elevation="median_buildings"), "residential", "population"),
        _feat(_build_real(episode_seed=0, zone_elevation="centroid_point"), "residential", "population"),
    )


@needs_lido
def test_unknown_zone_elevation_mode_is_rejected():
    cfg = _real_cfg()
    cfg["graph"]["zone_elevation"] = "nope"
    with pytest.raises(ValueError, match="zone_elevation"):
        build_graph(cfg)


# ---------------------------------------------------------------------------
# (c) reverse edges
# ---------------------------------------------------------------------------

def _check_reverse(graph, fwd, rev):
    assert rev in graph.edge_types, f"{rev} missing from {graph.edge_types}"
    ei_f, ei_r = graph[fwd].edge_index, graph[rev].edge_index
    assert ei_r.shape == ei_f.shape
    assert torch.equal(ei_r[0], ei_f[1]) and torch.equal(ei_r[1], ei_f[0])
    assert torch.equal(graph[rev].edge_attr, graph[fwd].edge_attr)
    # Cloned, not aliased: mutating one must not touch the other.
    assert graph[rev].edge_attr.data_ptr() != graph[fwd].edge_attr.data_ptr()


@needs_lido
def test_reverse_edges_on_lido_real():
    g_on = _build_real(episode_seed=0, add_reverse=True)
    g_off = _build_real(episode_seed=0, add_reverse=False)

    fwd, rev = ("residential", "uses", "road"), ("road", "rev_uses", "residential")
    _check_reverse(g_on, fwd, rev)
    assert g_on[rev].edge_index.shape[1] == g_on[fwd].edge_index.shape[1] == 15

    # Every forward type has a reverse, except the already-symmetric road graph.
    for (s, r, d) in EDGE_TYPES:
        if (s, r, d) == ("road", "connects", "road"):
            assert ("road", "rev_connects", "road") not in g_on.edge_types
            continue
        _check_reverse(g_on, (s, r, d), (d, f"rev_{r}", s))
    # depot / hazard_zone are now destinations.
    assert {et[2] for et in g_on.edge_types} >= {"depot", "hazard_zone"}

    # Off: exactly the schema's forward types, none reversed.
    assert not any(et[1].startswith("rev_") for et in g_off.edge_types)
    assert set(g_off.edge_types) == set(EDGE_TYPES)
    # Forward edges are untouched by the reverse pass.
    for et in EDGE_TYPES:
        assert torch.equal(g_on[et].edge_index, g_off[et].edge_index)
        assert torch.equal(g_on[et].edge_attr, g_off[et].edge_attr)


def test_reverse_edges_on_synthetic_and_idempotent():
    cfg = load_config(SYNTH_CFG)
    cfg["graph"]["add_reverse_edges"] = True
    g = build_graph(cfg)
    _check_reverse(g, ("residential", "uses", "road"), ("road", "rev_uses", "residential"))
    _check_reverse(g, ("depot", "supplies", "residential"), ("residential", "rev_supplies", "depot"))
    assert ("road", "rev_connects", "road") not in g.edge_types  # symmetric chain
    n_types = len(g.edge_types)
    add_reverse_edges(g)  # second pass adds nothing (rev_ of rev_ never created)
    assert len(g.edge_types) == n_types

    cfg["graph"]["add_reverse_edges"] = False
    g_off = build_graph(cfg)
    assert set(g_off.edge_types) == set(EDGE_TYPES)


def test_add_reverse_edges_reverses_asymmetric_self_relation():
    """A one-way road graph DOES get rev_connects (symmetry is detected, not assumed)."""
    from torch_geometric.data import HeteroData
    g = HeteroData()
    g["road"].x = torch.zeros((3, 1))
    g[("road", "connects", "road")].edge_index = torch.tensor([[0, 1], [1, 2]])
    g[("road", "connects", "road")].edge_attr = torch.arange(2, dtype=torch.float32).view(2, 1)
    add_reverse_edges(g)
    _check_reverse(g, ("road", "connects", "road"), ("road", "rev_connects", "road"))


def test_reverse_edges_silence_pyg_source_only_warning():
    from gnn_drl_ews.policy.gat_actor_critic import build_actor_critic
    cfg = load_config(SYNTH_CFG)

    cfg["graph"]["add_reverse_edges"] = False
    with warnings.catch_warnings(record=True) as w_off:
        warnings.simplefilter("always")
        build_actor_critic(build_graph(cfg), 7)
    assert any(PYG_SOURCE_ONLY_WARNING in str(x.message) for x in w_off), \
        "expected the PyG source-only warning without reverse edges (test premise)"

    cfg["graph"]["add_reverse_edges"] = True
    with warnings.catch_warnings(record=True) as w_on:
        warnings.simplefilter("always")
        policy = build_actor_critic(build_graph(cfg), 7)
    assert not any(PYG_SOURCE_ONLY_WARNING in str(x.message) for x in w_on)
    assert any(et[1] == "rev_uses" for et in policy.edge_types)


def test_mask_and_connectivity_unaffected_by_reverse_edges():
    """Mask / path / connectivity key on forward names only."""
    from gnn_drl_ews.env import EWSEnv
    outs = {}
    for flag in (False, True):
        cfg = load_config(SYNTH_CFG)
        cfg["graph"]["add_reverse_edges"] = flag
        env = EWSEnv(cfg)
        _, _, mask = env.reset(seed=3)
        outs[flag] = (mask.clone(), env._connectivity_score())
    assert torch.equal(outs[False][0], outs[True][0])
    assert outs[False][1] == outs[True][1]


# ---------------------------------------------------------------------------
# (d) synthetic path still builds + runs
# ---------------------------------------------------------------------------

def test_synthetic_graph_pinned_by_graph_seed_and_episode_runs():
    from gnn_drl_ews.env import EWSEnv
    cfg = load_config(SYNTH_CFG)
    cfg["graph"]["seed"] = 11
    env = EWSEnv(cfg)
    _, _, mask = env.reset(seed=0)
    # Static (graph-construction) columns only — water_level /
    # forecast_water_level are written from the per-episode hazard.
    static_cols = [
        list(env.graph["residential"].feature_names).index(n)
        for n in ("elevation", "population", "vulnerable_pop", "exposure", "local_flood_threshold")
    ]
    x0 = env.graph["residential"].x[:, static_cols].clone()
    for nt, n in cfg["graph"]["node_counts"].items():
        assert env.graph[nt].x.shape[0] == n
    rng = np.random.default_rng(0)
    done, steps = False, 0
    while not done:
        valid = np.where(mask.numpy())[0]
        a = int(rng.choice(valid)) if len(valid) else env.plan.action_ids.index("monitor")
        _, state, _, done, info = env.step(a)
        mask = info["mask"]
        steps += 1
    assert steps == cfg["env"]["episode_steps"]
    # A different episode seed re-samples hazards but not the graph.
    env.reset(seed=99)
    assert torch.equal(env.graph["residential"].x[:, static_cols], x0)
    assert env.config["seed"] == 99  # the episode seed was overwritten, as before
