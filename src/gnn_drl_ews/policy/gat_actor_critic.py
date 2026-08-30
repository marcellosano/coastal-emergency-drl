"""GAT actor-critic over the heterogeneous EWS graph.

Architecture (per AUTORESEARCH.md M2 design + program.md v1 rubric):

    HeteroData (5 node types, 6 edge types)
        |
        v
    HeteroConv(GATConv per edge type) x num_layers
        |
        v
    Per-node-type mean pool -> concat with global state features
        |
        v
    +-- Actor head -----+   +-- Critic head ------+
    | Linear -> logits  |   | Linear -> scalar V  |
    | masked softmax    |   |                     |
    +-------------------+   +---------------------+

The action space is the flat plan.action_count (one logit per plan action).
Node target selection for node-targeted actions is handled deterministically
by `plan/mask.py::select_target` after the policy picks an action — see
DECISIONS [M1-D1] for the rationale (avoids exploding the action space).

Action masking: illegal actions get logit -inf so they contribute zero
mass to the softmax. The categorical distribution then samples only from
legal actions.

Input scaling (reward-v2 §6): raw node features span very different
magnitudes (elevation/water levels in cm ~1e2, population ~1e3, resources
~1e0). A fixed, name-derived per-feature scale is applied before
`input_proj` (and to the global vector) so every input sits roughly in
[0, ~2]. The scales are constants — registered buffers, not parameters —
and are recorded in the checkpoint's `policy_config` so a loaded policy
reproduces exactly. `feature_scales=None` / `global_scales=None` gives the
legacy unscaled model bit-for-bit (old checkpoints carry no scale keys).

Global feature selection (reward-v2 wave 2, design §8 "clock leak"): the
set of scalar state keys concatenated onto the pooled embedding is a
constructor argument (`global_features`) driven by `policy.global_features`
in the config. The legacy tuple `GLOBAL_FEATURES` includes the episode
clocks `storm_phase` / `time_remaining`, which leak eval-window timing
(peak-at-hour-10 windows). `DEFAULT_GLOBAL_FEATURES` (what default.yaml
ships) drops the clocks and adds the 6 h / 12 h forecast maxima. The tuple
is recorded in the checkpoint's `policy_config["global_features"]`; a
checkpoint without that key is rebuilt with the legacy tuple.

`num_layers=0` is the `nomsg` ablation: no message passing at all, the
heads see only the mean-pooled per-node-type input projections plus the
global vector.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv

from ..graph.schema import NODE_TYPES


# LEGACY global state features (pre wave-2 checkpoints). Includes the two
# episode clocks. Kept verbatim so `policy_config` blobs without a
# `global_features` key rebuild the exact module they were trained as.
# Order is fixed for checkpoint stability.
GLOBAL_FEATURES = (
    "forecast_tide",
    "forecast_wind_wave",
    "storm_phase",
    "time_remaining",
    "resources",
    "preparedness",
)

# Episode-clock keys: never part of DEFAULT_GLOBAL_FEATURES (design §8).
CLOCK_FEATURES = ("storm_phase", "time_remaining")

# What configs/default.yaml ships as `policy.global_features`: no clocks,
# plus the 6 h / 12 h forecast maxima (env keys `forecast_max_6h` /
# `forecast_max_12h`, cm ZMPS). `_global_vector` reads missing keys as 0.0,
# so a state that does not carry the maxima yet degrades gracefully.
DEFAULT_GLOBAL_FEATURES = (
    "forecast_tide",
    "forecast_max_6h",
    "forecast_max_12h",
    "forecast_wind_wave",
    "resources",
    "preparedness",
)


# Fixed input scales keyed by feature NAME (reward-v2 design §6). Anything not
# listed scales by 1.0. Units: cm-valued hydrology / elevation features /100,
# head counts /1000, shelter head counts /100, resource units /5.
NODE_FEATURE_SCALES: dict[str, float] = {
    "elevation": 1.0 / 100.0,
    "water_level": 1.0 / 100.0,
    "forecast_water_level": 1.0 / 100.0,
    "local_flood_threshold": 1.0 / 100.0,
    "flood_threshold": 1.0 / 100.0,
    "population": 1.0 / 1000.0,
    "vulnerable_pop": 1.0 / 1000.0,
    "capacity": 1.0 / 100.0,
    "occupancy": 1.0 / 100.0,
    "resources": 1.0 / 5.0,
}

GLOBAL_FEATURE_SCALES: dict[str, float] = {
    "forecast_tide": 1.0 / 100.0,
    "forecast_max_6h": 1.0 / 100.0,
    "forecast_max_12h": 1.0 / 100.0,
    "forecast_wind_wave": 1.0 / 10.0,
    "storm_phase": 1.0,
    "time_remaining": 1.0,
    "resources": 1.0 / 5.0,
    "preparedness": 1.0,
}


def feature_scales_from_names(feature_names: list[str]) -> list[float]:
    """Per-feature scale vector for one node type, from its feature names."""
    return [float(NODE_FEATURE_SCALES.get(name, 1.0)) for name in feature_names]


def global_scales_from_names(global_features: tuple[str, ...] = GLOBAL_FEATURES) -> list[float]:
    """Scale vector for the global state vector, in `global_features` order.

    A name absent from GLOBAL_FEATURE_SCALES scales by 1.0 with a warning
    (it is almost always a typo in `policy.global_features`, and
    `_global_vector` would silently feed 0.0 for a key the env never sets).
    """
    unknown = [name for name in global_features if name not in GLOBAL_FEATURE_SCALES]
    if unknown:
        warnings.warn(
            f"global_scales_from_names: no fixed scale for global feature(s) "
            f"{unknown}; using 1.0. Known: {sorted(GLOBAL_FEATURE_SCALES)}."
        )
    return [float(GLOBAL_FEATURE_SCALES.get(name, 1.0)) for name in global_features]


def derive_feature_scales(sample_graph: HeteroData) -> dict[str, list[float]]:
    """Read `sample_graph[nt].feature_names` per node type -> scale vectors.

    A node type without `feature_names` (graphs not built by data/*) gets
    all-ones (unscaled) with a warning rather than failing the build.
    """
    scales: dict[str, list[float]] = {}
    for nt in sample_graph.node_types:
        store = sample_graph[nt]
        if not hasattr(store, "x"):
            continue
        width = int(store.x.shape[1])
        names = getattr(store, "feature_names", None)
        if names is None or len(names) != width:
            warnings.warn(
                f"build_actor_critic: node type {nt!r} has no usable feature_names "
                f"(got {names!r} for width {width}); input scaling disabled for it."
            )
            scales[nt] = [1.0] * width
        else:
            scales[nt] = feature_scales_from_names(list(names))
    return scales


class GATActorCritic(nn.Module):
    """GAT encoder + flat actor + scalar critic for plan-conditioned EWS PPO.

    Args:
        node_feature_dims: dict[node_type -> int]; per-node-type input feature width.
        edge_feature_dim: int; edge attribute width (passed through but unused at v1).
        edge_types: list of (src, rel, dst) tuples for the HeteroConv.
        action_count: number of plan actions (= softmax width).
        hidden_dim: GAT hidden width per layer.
        num_layers: number of stacked GAT layers. 0 = no message passing
            (`nomsg` ablation): the heads consume the pooled per-node-type
            input projections only.
        heads: GAT attention heads (concatenated).
        global_features: ordered list of global-state feature names to
            concat onto the pooled embedding. Default = the LEGACY tuple
            (with clocks) so old checkpoints rebuild unchanged; the
            trainer passes `policy.global_features` explicitly.
        feature_scales: dict[node_type -> list[float]] of fixed per-feature
            multipliers applied to `graph[nt].x` before `input_proj`.
            None -> no node-feature scaling (legacy behaviour). A node type
            missing from the dict scales by 1.0; a present entry must match
            that type's feature width.
        global_scales: list[float] in `global_features` order, applied to
            the global state vector. None -> no global scaling (legacy).
    """

    def __init__(
        self,
        node_feature_dims: dict[str, int],
        edge_feature_dim: int,
        edge_types: list[tuple[str, str, str]],
        action_count: int,
        *,
        hidden_dim: int = 64,
        num_layers: int = 2,
        heads: int = 2,
        global_features: tuple[str, ...] = GLOBAL_FEATURES,
        feature_scales: dict[str, list[float]] | None = None,
        global_scales: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.node_types = tuple(sorted(node_feature_dims.keys()))
        self.edge_types = list(edge_types)
        self.action_count = int(action_count)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        if self.num_layers < 0:
            raise ValueError(f"num_layers must be >= 0, got {num_layers}")
        self.heads = int(heads)
        self.global_features = tuple(str(name) for name in global_features)
        if len(set(self.global_features)) != len(self.global_features):
            raise ValueError(f"global_features has duplicates: {self.global_features}")
        self.node_feature_dims = dict(node_feature_dims)

        # Fixed input scaling. Buffers (not parameters): they are constants
        # derived from feature names, move with .to(device), and travel in
        # the state_dict so a scaled checkpoint cannot be silently loaded
        # into an unscaled model (strict load raises on the extra keys).
        # The plain-python copies are what ppo_trainer writes to
        # policy_config, so run_eval can rebuild the exact same module.
        self.feature_scales: dict[str, list[float]] | None = None
        self.global_scales: list[float] | None = None
        self.scale_node_features = feature_scales is not None
        self.scale_global_features = global_scales is not None
        if feature_scales is not None:
            unknown = set(feature_scales) - set(self.node_types)
            if unknown:
                raise ValueError(
                    f"feature_scales has node types not in node_feature_dims: {sorted(unknown)}"
                )
            self.feature_scales = {}
            for nt in self.node_types:
                vec = [float(v) for v in feature_scales.get(nt, [1.0] * node_feature_dims[nt])]
                if len(vec) != node_feature_dims[nt]:
                    raise ValueError(
                        f"feature_scales[{nt!r}] has {len(vec)} entries; "
                        f"node feature width is {node_feature_dims[nt]}"
                    )
                self.feature_scales[nt] = vec
                self.register_buffer(
                    self._feature_scale_buffer_name(nt),
                    torch.tensor(vec, dtype=torch.float32),
                )
        if global_scales is not None:
            vec = [float(v) for v in global_scales]
            if len(vec) != len(self.global_features):
                raise ValueError(
                    f"global_scales has {len(vec)} entries; "
                    f"global_features has {len(self.global_features)}"
                )
            self.global_scales = vec
            self.register_buffer("global_scale", torch.tensor(vec, dtype=torch.float32))

        # Per-node-type input projections so all node types share the same
        # hidden_dim before message passing (HeteroConv requires this).
        self.input_proj = nn.ModuleDict({
            nt: nn.Linear(node_feature_dims[nt], hidden_dim)
            for nt in self.node_types
        })

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv(
                {
                    et: GATConv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim // heads,
                        heads=heads,
                        concat=True,
                        add_self_loops=False,
                    )
                    for et in edge_types
                },
                aggr="sum",
            )
            self.convs.append(conv)

        # Heads: input = mean-pooled embedding per node type (concatenated)
        # + global state vector.
        feature_width = hidden_dim * len(self.node_types) + len(self.global_features)
        self.actor = nn.Sequential(
            nn.Linear(feature_width, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_count),
        )
        self.critic = nn.Sequential(
            nn.Linear(feature_width, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    # ------------------------------------------------------------------
    def encode(self, graph: HeteroData) -> dict[str, torch.Tensor]:
        """Run the GAT stack; return {node_type: [n_nodes, hidden_dim]}.

        Source-only node types (depot, hazard_zone in the EWS schema) are
        never targets of any edge, so HeteroConv drops them from its
        output dict. Carry them forward unchanged between layers; the
        downstream pool concatenates ALL node-type means, so dropping any
        of them would shrink the pooled vector and break the head dims.
        """
        x_dict = {nt: self.input_proj[nt](self._scaled_x(nt, graph[nt].x))
                  for nt in self.node_types if nt in graph.node_types}
        # num_layers == 0 -> self.convs is empty and the projections are
        # returned as-is (nomsg ablation; the heads add their own ReLU).
        for conv in self.convs:
            updated = conv(x_dict, graph.edge_index_dict)
            updated = {nt: F.relu(x) for nt, x in updated.items()}
            # Carry forward node types that didn't get updated this layer.
            for nt in x_dict:
                if nt not in updated:
                    updated[nt] = x_dict[nt]
            x_dict = updated
        return x_dict

    # ------------------------------------------------------------------
    def _pool(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for nt in self.node_types:
            if nt in x_dict and x_dict[nt].numel() > 0:
                parts.append(x_dict[nt].mean(dim=0))
            else:
                parts.append(torch.zeros(self.hidden_dim, dtype=torch.float32))
        return torch.cat(parts, dim=0)

    @staticmethod
    def _feature_scale_buffer_name(node_type: str) -> str:
        return f"feature_scale__{node_type}"

    def _scaled_x(self, node_type: str, x: torch.Tensor) -> torch.Tensor:
        """Apply the fixed per-feature scale for `node_type` (no-op if unscaled)."""
        if not self.scale_node_features:
            return x
        scale = getattr(self, self._feature_scale_buffer_name(node_type))
        return x * scale

    def _global_vector(self, state: dict[str, Any]) -> torch.Tensor:
        # Built on CPU; caller must .to(device) when concatenating with
        # encoder outputs (forward / forward_batch handle this). With
        # global scaling on, the vector is built on the scale buffer's
        # device instead so the multiply never crosses devices.
        vec = torch.tensor(
            [float(state.get(name, 0.0)) for name in self.global_features],
            dtype=torch.float32,
            device=self.global_scale.device if self.scale_global_features else None,
        )
        if self.scale_global_features:
            vec = vec * self.global_scale
        return vec

    # ------------------------------------------------------------------
    def forward(
        self,
        graph: HeteroData,
        state: dict[str, Any],
        mask: torch.Tensor,
    ) -> tuple[Categorical, torch.Tensor]:
        """Return (action distribution, value scalar)."""
        x_dict = self.encode(graph)
        pooled = self._pool(x_dict)
        gvec = self._global_vector(state).to(pooled.device)
        features = torch.cat([pooled, gvec], dim=0)

        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)

        # Mask illegal actions: -inf logits -> zero softmax mass.
        m = mask.to(dtype=torch.bool)
        if not m.any():
            # Should never happen — mask.py always permits `monitor` — but
            # be defensive: fall back to uniform over all actions.
            m = torch.ones_like(m)
        masked_logits = logits.masked_fill(~m, float("-inf"))
        return Categorical(logits=masked_logits), value

    # ------------------------------------------------------------------
    def evaluate(
        self,
        graph: HeteroData,
        state: dict[str, Any],
        mask: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate a sampled action under the current policy.

        Returns (log_prob, value, entropy).
        """
        dist, value = self.forward(graph, state, mask)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return log_prob, value, entropy

    # ------------------------------------------------------------------
    # Vectorised forward (M2.1) — operates on a Batch of B HeteroData
    # graphs collated via Batch.from_data_list. ~5-8x speedup vs calling
    # forward(graph, state, mask) in a Python loop.
    # ------------------------------------------------------------------

    def forward_batch(
        self,
        batch_graph: HeteroData,
        states: list[dict[str, Any]],
        masks: torch.Tensor,
    ) -> tuple[Categorical, torch.Tensor]:
        """Forward over B graphs at once. Returns (Categorical[B, A], values[B])."""
        B = len(states)
        x_dict = self.encode(batch_graph)
        pooled = self._batched_pool(x_dict, batch_graph, B)
        gvec = torch.stack([self._global_vector(s) for s in states]).to(pooled.device)  # [B, n_global]
        features = torch.cat([pooled, gvec], dim=1)                    # [B, feature_width]

        logits = self.actor(features)                                   # [B, action_count]
        values = self.critic(features).squeeze(-1)                      # [B]

        m = masks.to(dtype=torch.bool)
        if not m.any(dim=1).all():
            # Defensive: any all-False mask row falls back to all-True.
            no_legal = ~m.any(dim=1)
            m = m.clone()
            m[no_legal] = True
        masked_logits = logits.masked_fill(~m, float("-inf"))
        return Categorical(logits=masked_logits), values

    def evaluate_batch(
        self,
        batch_graph: HeteroData,
        states: list[dict[str, Any]],
        masks: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate B sampled actions in one forward. Returns (log_probs[B], values[B], entropy[B])."""
        dist, values = self.forward_batch(batch_graph, states, masks)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values, entropy

    def _batched_pool(
        self,
        x_dict: dict[str, torch.Tensor],
        batch_graph: HeteroData,
        B: int,
    ) -> torch.Tensor:
        """Per-node-type mean pool across the batch dimension.

        For each node type, scatter_mean groups the per-node embeddings by
        the .batch index (which graph each node belongs to). Returns
        [B, hidden_dim * n_node_types].
        """
        from torch_geometric.utils import scatter
        parts: list[torch.Tensor] = []
        for nt in self.node_types:
            if nt in x_dict and x_dict[nt].numel() > 0:
                # batch index lives on the batched HeteroData per-node-type store.
                batch_idx = getattr(batch_graph[nt], "batch", None)
                if batch_idx is None:
                    # Single-graph case (B=1): node-type dim collapses to mean.
                    pooled = x_dict[nt].mean(dim=0, keepdim=True)
                    if pooled.shape[0] != B:
                        pooled = pooled.expand(B, -1)
                else:
                    pooled = scatter(
                        x_dict[nt], batch_idx, dim=0, dim_size=B, reduce="mean",
                    )
                parts.append(pooled)
            else:
                parts.append(torch.zeros(B, self.hidden_dim, dtype=torch.float32))
        return torch.cat(parts, dim=1)


# ---------------------------------------------------------------------------
# Convenience builder that reads dims from a sample env.reset() output.
# ---------------------------------------------------------------------------

def build_actor_critic(
    sample_graph: HeteroData,
    action_count: int,
    *,
    hidden_dim: int = 64,
    num_layers: int = 2,
    heads: int = 2,
    scale_inputs: bool = True,
    global_features: tuple[str, ...] | list[str] = GLOBAL_FEATURES,
) -> GATActorCritic:
    """Inspect a sample HeteroData to read per-node-type feature widths.

    With `scale_inputs=True` (default) the fixed input scales are derived
    from `sample_graph[nt].feature_names` (see NODE_FEATURE_SCALES) and
    from `global_features` (see GLOBAL_FEATURE_SCALES). `scale_inputs=False`
    builds the legacy unscaled model.

    `global_features` defaults to the LEGACY tuple (clocks included) for
    backwards compatibility; the trainer passes `policy.global_features`
    from the config (default.yaml ships DEFAULT_GLOBAL_FEATURES).
    """
    global_features = tuple(global_features)
    node_feature_dims = {
        nt: int(sample_graph[nt].x.shape[1])
        for nt in sample_graph.node_types
        if hasattr(sample_graph[nt], "x")
    }
    edge_types = list(sample_graph.edge_types)
    feature_scales = derive_feature_scales(sample_graph) if scale_inputs else None
    global_scales = global_scales_from_names(global_features) if scale_inputs else None
    return GATActorCritic(
        node_feature_dims=node_feature_dims,
        edge_feature_dim=0,
        edge_types=edge_types,
        action_count=action_count,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        global_features=global_features,
        feature_scales=feature_scales,
        global_scales=global_scales,
    )
