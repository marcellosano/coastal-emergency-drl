"""M1 smoke test.

Builds a synthetic Lido-shaped HeteroData graph + 24-step hazard, loads the
placeholder plan, and runs a random masked-policy agent for one episode.

Exit criterion (HANDOFF §5 M1): runs to completion and prints final reward.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config           # noqa: E402
from gnn_drl_ews.env import EWSEnv                    # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "lido_synthetic.yaml"))
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed

    env = EWSEnv(cfg)
    graph, state, mask = env.reset(seed=cfg.get("seed"))

    print(f"=== M1 smoke test :: {cfg['scenario']} ===")
    print(f"Plan          : {env.plan.name}")
    print(f"Action set    : {env.plan.action_ids}")
    print(f"Episode steps : {env.episode_steps}")
    print(f"Hazard horizon: {env.T}")
    print(f"Node counts   : { {nt: graph[nt].x.shape[0] for nt in graph.node_types} }")
    print(f"Edge types    : {len(graph.edge_types)}")
    print(f"Initial mask  : {mask.tolist()} (allowed: "
          f"{[a for a, m in zip(env.plan.action_ids, mask.tolist()) if m]})")
    print()

    rng = np.random.default_rng(cfg.get("seed", 0))
    total_reward = 0.0
    invalid = 0
    chosen_log: list[str] = []

    done = False
    step_idx = 0
    while not done:
        valid_idxs = np.where(mask.numpy())[0]
        if len(valid_idxs) == 0:
            invalid += 1
            action_idx = env.plan.action_ids.index("monitor")
        else:
            action_idx = int(rng.choice(valid_idxs))
        chosen = env.plan.actions[action_idx].id
        graph, state, reward, done, info = env.step(action_idx)
        mask = info["mask"]
        total_reward += reward
        comp = info["reward_components"]
        chosen_log.append(chosen)
        print(
            f"step={step_idx:02d}  action={chosen:<20s}  reward={reward:+.4f}  "
            f"{_components_str(comp)}  res={state['resources']:.1f}  "
            f"tide_fwd={state['forecast_tide']:.1f}"
        )
        step_idx += 1

    print()
    print(f"Final cumulative reward : {total_reward:+.4f}")
    print(f"Steps                   : {step_idx}")
    print(f"Invalid-mask fallbacks  : {invalid}")
    print(f"Action histogram        : {_histogram(chosen_log)}")
    print("[smoke_test] PASS")
    return 0


def _components_str(comp: dict) -> str:
    """One-line view of the reward components for either reward version.

    v2 (reward.version: 2) reports harm / displaced / cost / connectivity /
    compliance (no `damage` key); v1 reports safety / connectivity / damage /
    resource_cost. Print whichever keys are present — never KeyError.
    """
    parts: list[str] = []
    if "harm" in comp:
        parts.append(f"harm={float(comp['harm']):.3f}")
    if "displaced" in comp:
        parts.append(f"displaced={float(comp['displaced']):.3f}")
    if "harm" not in comp and "safety" in comp:
        parts.append(f"safety={float(comp['safety']):+.1f}")
    if "connectivity" in comp:
        parts.append(f"conn={float(comp['connectivity']):.2f}")
    if "damage" in comp:
        parts.append(f"dmg={float(comp['damage']):.1f}")
    if "compliance" in comp:
        parts.append(f"compl={float(comp['compliance']):+.0f}")
    if "unsafe_pop" in comp:
        parts.append(f"unsafe={float(comp['unsafe_pop']):.0f}")
    return "  ".join(parts) if parts else "components={}"


def _histogram(log: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for a in log:
        out[a] = out.get(a, 0) + 1
    return out


if __name__ == "__main__":
    raise SystemExit(main())
