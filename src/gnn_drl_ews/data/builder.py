"""Graph builder dispatcher.

The contract from HANDOFF §6:
    build_graph(config: dict) -> HeteroData

Reads `config["graph"]["source"]` and routes to the synthetic or real
builder, then applies source-independent post-processing:

  - `graph.add_reverse_edges` (default true): for every forward edge type
    (s, r, d) add (d, "rev_" + r, s) with flipped indices and a clone of the
    edge attributes, so message passing runs both ways (road state reaches
    zone embeddings; depot / hazard_zone are no longer source-only). Mask and
    path code key on the forward names and are unaffected.

Graph-construction randomness (k-means zones, thresholds, capacities) is
seeded from `graph.seed` when set, else the top-level `seed` — see
`graph_seed()`. `env.reset(seed=...)` overwrites the top-level seed per
episode, so scenario configs pin `graph.seed` to keep the geometry identical
across env instances and eval windows (REWARD_V2_DESIGN §1).
"""

from __future__ import annotations

import torch
from torch_geometric.data import HeteroData

REVERSE_PREFIX = "rev_"


def graph_seed(config: dict) -> int:
    """Seed for graph construction: `graph.seed` if set (not null), else the
    top-level `seed`, else 0."""
    graph_cfg = config.get("graph") or {}
    seed = graph_cfg.get("seed")
    if seed is None:
        seed = config.get("seed", 0)
    return int(seed)


def build_graph(config: dict) -> HeteroData:
    source = config["graph"]["source"]
    if source == "synthetic":
        from .synthetic import build_synthetic_graph
        data = build_synthetic_graph(config)
    elif source == "osm":
        from .osm import build_osm_graph  # M3
        data = build_osm_graph(config)
    else:
        raise ValueError(f"Unknown graph.source: {source!r}")

    if bool(config["graph"].get("add_reverse_edges", True)):
        add_reverse_edges(data)
    return data


def add_reverse_edges(data: HeteroData) -> HeteroData:
    """Add (d, rev_r, s) for every forward edge type (s, r, d), in place.

    Skips a type when its reverse is already present, and skips self-typed
    relations (s == d, e.g. road-connects-road) whose edge set is already
    symmetric — a reverse copy would only duplicate messages. Edge types with
    zero edges still get an (empty) reverse so the set of edge types does not
    depend on the geometry.
    """
    for etype in list(data.edge_types):
        src, rel, dst = etype
        if rel.startswith(REVERSE_PREFIX):
            continue
        rev_type = (dst, f"{REVERSE_PREFIX}{rel}", src)
        if rev_type in data.edge_types:
            continue
        edge_index = data[etype].edge_index
        if src == dst and _is_symmetric(edge_index):
            continue
        data[rev_type].edge_index = torch.stack([edge_index[1], edge_index[0]]).contiguous()
        edge_attr = getattr(data[etype], "edge_attr", None)
        if edge_attr is not None:
            data[rev_type].edge_attr = edge_attr.clone()
    return data


def _is_symmetric(edge_index: torch.Tensor) -> bool:
    if edge_index.numel() == 0:
        return True
    pairs = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    return all((v, u) in pairs for u, v in pairs)
