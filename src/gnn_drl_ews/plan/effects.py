"""Plan effects: apply a chosen action's effect to the graph + state.

Effect types supported (matching plan/schema.yaml):
    - noop
    - global_flag_set           (writes BOTH `state[target]` and `state[f"flag_{target}"]`)
    - node_attribute_set        (set scalar OR add `delta`)
    - edge_attribute_set        (target = "passability" → blanks edges incident to the chosen
                                 node; for road nodes also latches node.blocked = 1 so the
                                 hourly passability recompute in the env keeps the closure)
    - global_action             (e.g. evacuate all_residential)
    - routing_change            (records a flag in state; used by reward)

Returns the (mutated) graph and updated state dict.

Resource accounting (wave 2 fix): the target of a node-/edge-targeted
action is resolved BEFORE the resource debit, on the un-debited state, and
the budget is charged only when the action actually applies. The frozen
code debited first and then re-evaluated `global.resources >= 1` on the
already-debited state, so with exactly one unit left the target was never
found but the unit was still spent (effective budget 4 in every episode).

Latency (env `plan.apply_latency`): an action with `latency >= 1` is split in
two by the env —
    begin_delayed_action(...)     at the step the agent picks it: resolve the
                                  target now, debit now, and mark in-transit
                                  (`evacuated` -> IN_TRANSIT_EVACUATED = 0.5
                                  for evacuation effects, which makes the node
                                  count as displaced but still exposed, and
                                  non-reselectable under `node.evacuated == false`)
    complete_delayed_action(...)  at the step the effect lands: the full effect
                                  on the pre-resolved target, no second debit.
`apply_action` remains the single-shot path (latency 0, or latency disabled).
"""

from __future__ import annotations

from typing import Any

import torch
from torch_geometric.data import HeteroData

from ..graph.schema import EDGE_FEATURES, feature_index
from .loader import Action, Plan
from .mask import select_target

# `evacuated` value written when an evacuation has been ordered but has not
# landed yet (latency queue). >= 0.5 counts as displaced; < 1.0 still counts
# as exposed if the zone is inundated; != 0.0 fails `node.evacuated == false`.
IN_TRANSIT_EVACUATED: float = 0.5

_TARGETED_EFFECTS = ("node_attribute_set", "edge_attribute_set")


def _flag_scalar(value: Any) -> float:
    if value is True:
        return 1.0
    if value is False or value is None:
        return 0.0
    return float(value)


def _base_info(action: Action) -> dict[str, Any]:
    return {
        "action_id": action.id,
        "target_idx": None,
        "applied": True,
        "resource_cost_charged": 0.0,
        "trace": {
            "preconditions": list(action.preconditions),
            "effect": dict(action.effect),
            "resource_cost": action.resource_cost,
        },
    }


def _resolve_target(
    action: Action,
    graph: HeteroData,
    plan: Plan,
    state: dict[str, Any],
    chosen_target: int | None,
    info: dict[str, Any],
) -> int | None:
    """Resolve the target for a targeted effect on the CURRENT (un-debited)
    state. Returns the index, or None (and marks info applied=False)."""
    if chosen_target is None:
        chosen_target = select_target(action, graph, plan, state)
    if chosen_target is None:
        info["applied"] = False
        info["trace"]["reason"] = "no eligible target"
        return None
    info["target_idx"] = int(chosen_target)
    return int(chosen_target)


def _debit(action: Action, state: dict[str, Any], info: dict[str, Any], charge: bool) -> None:
    if charge and action.resource_cost > 0:
        state["resources"] = float(state.get("resources", 0.0)) - action.resource_cost
        info["resource_cost_charged"] = float(action.resource_cost)


def apply_action(
    action: Action,
    graph: HeteroData,
    plan: Plan,
    state: dict[str, Any],
    chosen_target: int | None = None,
    *,
    charge_resources: bool = True,
) -> tuple[HeteroData, dict[str, Any], dict[str, Any]]:
    """Apply `action` in full and return (graph, state, info).

    `info` reports what happened — useful for the reward and for the
    light-scope HITL trace later (M4). `info["resource_cost_charged"]` is the
    amount actually debited (0.0 when `charge_resources=False`, e.g. an
    env-enforced mandate, or when no target was found).
    """
    info = _base_info(action)
    eff = action.effect
    etype = eff.get("type", "noop")

    # Target first (on the un-debited state), then debit only if it applies.
    target: int | None = None
    if etype in _TARGETED_EFFECTS:
        target = _resolve_target(action, graph, plan, state, chosen_target, info)
        if target is None:
            return graph, state, info
    _debit(action, state, info, charge_resources)

    if etype == "noop":
        return graph, state, info

    if etype == "global_flag_set":
        name = eff["target"]
        value = _flag_scalar(eff.get("value", True))
        # Both spellings: the policy / baselines / mask read `state[name]`,
        # older code read `state[f"flag_{name}"]`.
        state[name] = value
        state[f"flag_{name}"] = value
        return graph, state, info

    if etype == "global_action":
        # e.g. evacuate all_residential
        if eff.get("target") == "all_residential" and eff.get("value") == "evacuated":
            evac_col = _col(graph, "residential", "evacuated")
            if evac_col is not None:
                graph["residential"].x[:, evac_col] = 1.0
        info["target_idx"] = -1
        return graph, state, info

    if etype == "node_attribute_set":
        nt = action.target_node_type
        attr = eff["target"]
        col = _col(graph, nt, attr)
        if col is None:
            info["applied"] = False
            return graph, state, info
        if "delta" in eff:
            graph[nt].x[target, col] = graph[nt].x[target, col] + float(eff["delta"])
        else:
            graph[nt].x[target, col] = _flag_scalar(eff.get("value", True))
        return graph, state, info

    if etype == "edge_attribute_set":
        # Target is an edge attribute — set it on every edge incident to
        # `target` of the action's node type (forward AND rev_* types). For
        # close_road this blanks passability on every edge touching that
        # road node and latches the node's `blocked` feature so the env's
        # hourly passability recompute keeps the closure.
        attr = eff["target"]
        if attr not in EDGE_FEATURES:
            info["applied"] = False
            return graph, state, info
        col = EDGE_FEATURES.index(attr)
        scalar = float(eff.get("value", 0.0))
        nt = action.target_node_type
        closing = attr == "passability" and scalar <= 0.0
        blk_col = EDGE_FEATURES.index("blocked")
        for et in list(graph.edge_types):
            if nt not in (et[0], et[2]):
                continue
            ei = graph[et].edge_index
            ea = graph[et].edge_attr
            if ei.shape[1] == 0:
                continue
            mask = torch.zeros(ei.shape[1], dtype=torch.bool)
            if et[0] == nt:
                mask = mask | (ei[0] == target)
            if et[2] == nt:
                mask = mask | (ei[1] == target)
            ea[mask, col] = scalar
            if closing:
                ea[mask, blk_col] = 1.0
        if closing:
            node_blk = _col(graph, nt, "blocked")
            if node_blk is not None:
                graph[nt].x[target, node_blk] = 1.0
            node_pass = _col(graph, nt, "passability")
            if node_pass is not None:
                graph[nt].x[target, node_pass] = 0.0
        return graph, state, info

    if etype == "routing_change":
        state["flag_rerouted"] = True
        return graph, state, info

    info["applied"] = False
    return graph, state, info


# ---------------------------------------------------------------------------
# Latency support (env `plan.apply_latency`)
# ---------------------------------------------------------------------------

def begin_delayed_action(
    action: Action,
    graph: HeteroData,
    plan: Plan,
    state: dict[str, Any],
    chosen_target: int | None = None,
    *,
    charge_resources: bool = True,
) -> tuple[HeteroData, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Stage an action whose effect lands `action.latency` steps later.

    Now: resolve the target on the current graph, debit the budget, and mark
    evacuation targets in transit (`evacuated` -> max(current, 0.5)). Returns
    (graph, state, info, pending) where `pending` = {"action_id", "target_idx"}
    for the env's queue, or None when the action could not be staged (no
    eligible target — nothing is charged).
    """
    info = _base_info(action)
    info["deferred"] = True
    eff = action.effect
    etype = eff.get("type", "noop")

    target: int | None = None
    if etype in _TARGETED_EFFECTS:
        target = _resolve_target(action, graph, plan, state, chosen_target, info)
        if target is None:
            return graph, state, info, None
    _debit(action, state, info, charge_resources)

    # In-transit marker for evacuation effects.
    evac_col = _col(graph, "residential", "evacuated")
    if evac_col is not None:
        x = graph["residential"].x
        if etype == "global_action" and eff.get("target") == "all_residential" \
                and eff.get("value") == "evacuated":
            x[:, evac_col] = torch.clamp(x[:, evac_col], min=IN_TRANSIT_EVACUATED)
            info["target_idx"] = -1
        elif (etype == "node_attribute_set" and action.target_node_type == "residential"
              and eff.get("target") == "evacuated" and "delta" not in eff
              and _flag_scalar(eff.get("value", True)) > 0.0):
            x[target, evac_col] = max(float(x[target, evac_col].item()), IN_TRANSIT_EVACUATED)

    pending = {"action_id": action.id, "target_idx": target}
    return graph, state, info, pending


def complete_delayed_action(
    action: Action,
    graph: HeteroData,
    plan: Plan,
    state: dict[str, Any],
    target_idx: int | None,
) -> tuple[HeteroData, dict[str, Any], dict[str, Any]]:
    """Land a previously staged action on its pre-resolved target. Never
    charges resources (already debited at staging time)."""
    return apply_action(action, graph, plan, state, chosen_target=target_idx, charge_resources=False)


def _col(graph: HeteroData, node_type: str | None, attr: str) -> int | None:
    if node_type is None or node_type not in graph.node_types:
        return None
    names = list(graph[node_type].feature_names)
    try:
        return feature_index(names, attr)
    except KeyError:
        return None
