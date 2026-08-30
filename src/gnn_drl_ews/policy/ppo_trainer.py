"""CleanRL-style PPO trainer for plan-conditioned EWS — vectorised (M2.1).

Vectorisation: `num_envs` independent EWSEnv instances, batched HeteroData
forward via PyG's Batch.from_data_list + scatter-mean pooling. Rough
speedup over the v1 single-env implementation: ~5-8x on CPU. With
num_envs=1 the code degrades gracefully to single-env.

Entry point: `train(config, output_dir, ...)`. Used by `train.py` (the CLI
the autoresearch loop subprocesses) and by tests directly.

Hyperparameters consumed from `config["training"]`:
  total_timesteps  (int)        total env steps across ALL envs combined
  num_envs         (int, opt)   parallel envs (default 8)
  rollout_length   (int)        steps PER ENV per PPO update cycle
  minibatch_size   (int)        transitions per gradient minibatch
  epochs           (int)        passes over each rollout buffer
  gamma            (float)      discount (lido_real: 1.0 — finite-horizon
                                person-hours objective, design §8)
  gae_lambda       (float)      GAE smoothing
  clip_range       (float)      PPO clip epsilon
  lr               (float)      Adam learning rate
  entropy_coef     (float)      entropy bonus weight (program.md hard floor 0.01)
  value_coef       (float, opt) critic loss weight (default 0.5)
  max_grad_norm    (float, opt) gradient clip (default 0.5)

Architecture knobs from `config["policy"]`: hidden_dim, num_layers (0 =
`nomsg` ablation, no message passing; heads defaults to 2), scale_inputs
(bool, default True — fixed name-derived input feature scaling, reward-v2
§6), global_features (list of scalar state keys fed to the heads; design
§8 "clock leak" — default.yaml ships the no-clock set; absent key = the
legacy tuple with clocks). The derived scales and the feature tuple are
written to the checkpoint's policy_config so run_eval rebuilds the same
module. Out of scope for the autoresearch agent per program.md v1 — the
loop's mutable tier is hyperparams only.

Seeding: `train()` seeds python `random`, numpy's global RNG, and torch
(CPU + every CUDA device) from `seed` before anything stochastic runs;
minibatch shuffling uses a dedicated `numpy.random.Generator` seeded from
the same value; each env gets `_env_seed(seed, i)`. Two CPU runs with the
same config + seed therefore produce identical checkpoints. (CUDA scatter
kernels are atomic-add based and not bitwise reproducible.)

Diagnostics: every PPO update appends one JSON line to
`<output_dir>/train_log.jsonl` (see `_LOG_KEYS`), and the periodic stdout
progress line + the final line carry the latest values. `quiet=True`
suppresses stdout only; the JSONL is always written.
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Batch, HeteroData

from ..env import EWSEnv
from .gat_actor_critic import GLOBAL_FEATURES, GATActorCritic, build_actor_critic


# Keys written on every train_log.jsonl line (order = write order).
_LOG_KEYS = (
    "update", "env_step", "total_steps", "episodes", "recent_return",
    "rollout_return", "entropy", "approx_kl", "clip_frac", "policy_loss",
    "value_loss", "explained_variance", "action_freq", "wall_s",
)


@dataclass
class TrainOutcome:
    """Returned by `train()` so callers can log without re-reading the checkpoint."""
    checkpoint_path: Path
    total_timesteps: int
    final_episodic_return: float | None
    mean_episodic_return: float
    n_episodes: int
    wallclock_s: float
    seed: int
    train_log_path: Path | None = None
    n_updates: int = 0
    # Last train_log.jsonl record (None if no PPO update ran).
    last_diagnostics: dict[str, Any] | None = None


@dataclass
class _RolloutBuffer:
    """Flat (rollout_length × num_envs) ordering: stride=num_envs.
    Index i*num_envs + e holds env e's transition at step i. Easy to recover
    per-env trajectories for GAE."""
    graphs: list[HeteroData] = field(default_factory=list)
    states: list[dict[str, Any]] = field(default_factory=list)
    masks: list[torch.Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)   # behaviour-policy entropy at sampling time
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)

    def clear(self) -> None:
        self.graphs.clear(); self.states.clear(); self.masks.clear()
        self.actions.clear(); self.log_probs.clear(); self.values.clear()
        self.entropies.clear(); self.rewards.clear(); self.dones.clear()

    def __len__(self) -> int:
        return len(self.actions)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> np.random.Generator:
    """Seed python `random`, numpy (global), torch CPU + all CUDA devices.

    Returns a dedicated numpy Generator (for minibatch shuffling) so the
    trainer never touches the global numpy RNG after this call.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)           # also seeds every CUDA device
    torch.cuda.manual_seed_all(seed)  # explicit; no-op without CUDA
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def train(
    config: dict,
    output_dir: Path,
    *,
    seed: int = 0,
    total_timesteps_override: int | None = None,
    quiet: bool = False,
    cache_graph: bool = True,
) -> TrainOutcome:
    """Train one PPO seed. Saves checkpoint.pt + metrics.json + train_log.jsonl under output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_cfg = config.get("training", {})
    p_cfg = config.get("policy", {})

    total_timesteps = int(total_timesteps_override or t_cfg.get("total_timesteps", 100_000))
    num_envs = max(1, int(t_cfg.get("num_envs", 8)))
    rollout_length = int(t_cfg.get("rollout_length", 256))
    minibatch_size = int(t_cfg.get("minibatch_size", 64))
    epochs = int(t_cfg.get("epochs", 4))
    gamma = float(t_cfg.get("gamma", 0.99))
    gae_lambda = float(t_cfg.get("gae_lambda", 0.95))
    clip_range = float(t_cfg.get("clip_range", 0.2))
    lr = float(t_cfg.get("lr", 3e-4))
    entropy_coef = max(0.01, float(t_cfg.get("entropy_coef", 0.01)))  # M2-D1 hygiene floor
    value_coef = float(t_cfg.get("value_coef", 0.5))
    max_grad_norm = float(t_cfg.get("max_grad_norm", 0.5))

    hidden_dim = int(p_cfg.get("hidden_dim", 64))
    num_layers = int(p_cfg.get("num_layers", 2))
    scale_inputs = bool(p_cfg.get("scale_inputs", True))
    # Global scalar features fed to the heads. Absent key -> legacy tuple
    # (with episode clocks) so pre-wave-2 configs train exactly as before;
    # default.yaml ships the no-clock DEFAULT_GLOBAL_FEATURES.
    raw_gf = p_cfg.get("global_features")
    global_features: tuple[str, ...] = (
        GLOBAL_FEATURES if raw_gf is None else tuple(str(n) for n in raw_gf)
    )
    if not global_features:
        raise ValueError("policy.global_features must list at least one state key")

    # Full seeding BEFORE anything stochastic (env construction, parameter
    # init, action sampling). `rng` is the minibatch-shuffle generator.
    rng = seed_everything(seed)

    # Device. CUDA if available; envs themselves stay on CPU (they're
    # python loops over numpy + torch_geometric HeteroData), the policy +
    # rollout tensors move to GPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not quiet:
        print(
            f"[ppo] device={device} seed={seed} num_envs={num_envs} gamma={gamma} "
            f"num_layers={num_layers} global_features={list(global_features)}",
            flush=True,
        )

    # Spin up `num_envs` independent envs with distinct seeds. Use
    # cache_graph=True so the OSM-backed graph is built once per env and
    # deep-copied on subsequent episode resets — avoids paying the
    # ~3-5 s build_graph cost per episode (this dominates wall time on
    # lido_real and is why GPU sat idle in earlier sweeps).
    envs = [EWSEnv(copy.deepcopy(config)) for _ in range(num_envs)]
    obs = [envs[i].reset(seed=_env_seed(seed, i), cache_graph=cache_graph) for i in range(num_envs)]
    graphs = [g for g, _, _ in obs]
    states = [s for _, s, _ in obs]
    masks = torch.stack([m for _, _, m in obs]).to(device)  # [num_envs, action_count]

    action_count = int(envs[0].plan.action_count)
    policy = build_actor_critic(
        graphs[0], action_count,
        hidden_dim=hidden_dim, num_layers=num_layers,
        scale_inputs=scale_inputs,
        global_features=global_features,
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    buf = _RolloutBuffer()
    episode_returns: list[float] = []
    current_episode_return = [0.0] * num_envs

    # Episode reset bookkeeping: each env keeps its own seed counter so resets
    # don't collide across envs.
    env_reset_counter = [0] * num_envs

    train_log_path = output_dir / "train_log.jsonl"
    n_updates = 0
    last_diag: dict[str, Any] | None = None
    episodes_at_last_update = 0

    t0 = time.time()
    last_log = t0
    steps_per_env = total_timesteps // num_envs

    with open(train_log_path, "w", encoding="utf-8") as log_f:
        for step in range(steps_per_env):
            # Batched forward across num_envs graphs.
            with torch.no_grad():
                batch_g = Batch.from_data_list([g.clone() for g in graphs]).to(device)
                dist, values = policy.forward_batch(batch_g, states, masks)
                actions = dist.sample()                # [num_envs]
                log_probs = dist.log_prob(actions)     # [num_envs]
                entropies = dist.entropy()             # [num_envs]

            # Buffer per-env (flat ordering: stride=num_envs).
            for e in range(num_envs):
                buf.graphs.append(graphs[e].clone())
                buf.states.append(dict(states[e]))
                buf.masks.append(masks[e].clone())
                buf.actions.append(int(actions[e].item()))
                buf.log_probs.append(float(log_probs[e].item()))
                buf.values.append(float(values[e].item()))
                buf.entropies.append(float(entropies[e].item()))

            # Step each env.
            next_graphs: list[HeteroData] = [None] * num_envs
            next_states: list[dict[str, Any]] = [None] * num_envs
            next_masks_l: list[torch.Tensor] = [None] * num_envs
            rewards = [0.0] * num_envs
            dones = [False] * num_envs
            for e in range(num_envs):
                ng, ns, r, d, info = envs[e].step(int(actions[e].item()))
                rewards[e] = float(r)
                dones[e] = bool(d)
                current_episode_return[e] += float(r)
                if d:
                    episode_returns.append(current_episode_return[e])
                    current_episode_return[e] = 0.0
                    env_reset_counter[e] += 1
                    ng, ns, info_mask = envs[e].reset(
                        seed=_env_seed(seed, e) + 100_000 * env_reset_counter[e],
                        cache_graph=cache_graph,
                    )
                    next_masks_l[e] = info_mask
                else:
                    next_masks_l[e] = info.get("mask", masks[e])
                next_graphs[e] = ng
                next_states[e] = ns

            # Buffer rewards/dones for this step (one per env).
            for e in range(num_envs):
                buf.rewards.append(rewards[e])
                buf.dones.append(dones[e])

            graphs = next_graphs
            states = next_states
            masks = torch.stack(next_masks_l).to(device)

            # PPO update at end of rollout (per-env step counter).
            if (step + 1) % rollout_length == 0 and len(buf) >= num_envs * 2:
                with torch.no_grad():
                    batch_g = Batch.from_data_list([g.clone() for g in graphs]).to(device)
                    _, last_values = policy.forward_batch(batch_g, states, masks)
                upd = _ppo_update(
                    policy, optimizer, buf,
                    last_values=[float(v.item()) for v in last_values],
                    num_envs=num_envs,
                    gamma=gamma, gae_lambda=gae_lambda,
                    clip_range=clip_range, epochs=epochs,
                    minibatch_size=minibatch_size,
                    entropy_coef=entropy_coef, value_coef=value_coef,
                    max_grad_norm=max_grad_norm,
                    device=device,
                    rng=rng,
                )
                n_updates += 1
                new_eps = episode_returns[episodes_at_last_update:]
                episodes_at_last_update = len(episode_returns)
                recent = episode_returns[-10:] or current_episode_return
                last_diag = {
                    "update": n_updates,
                    "env_step": step + 1,
                    "total_steps": (step + 1) * num_envs,
                    "episodes": len(episode_returns),
                    "recent_return": float(np.mean(recent)),
                    "rollout_return": float(np.mean(new_eps)) if new_eps else None,
                    "entropy": float(np.mean(buf.entropies)),
                    "approx_kl": upd["approx_kl"],
                    "clip_frac": upd["clip_frac"],
                    "policy_loss": upd["policy_loss"],
                    "value_loss": upd["value_loss"],
                    "explained_variance": upd["explained_variance"],
                    "action_freq": _action_frequencies(buf.actions, action_count),
                    "wall_s": time.time() - t0,
                }
                log_f.write(json.dumps(last_diag) + "\n")
                log_f.flush()
                buf.clear()

            if not quiet and (time.time() - last_log) > 30.0:
                recent = episode_returns[-10:] or current_episode_return
                print(
                    f"[ppo] env_step={step+1}/{steps_per_env} "
                    f"total_steps={(step+1)*num_envs}/{total_timesteps} "
                    f"episodes={len(episode_returns)} "
                    f"recent_return={np.mean(recent):.2f} "
                    + _format_diagnostics(last_diag),
                    flush=True,
                )
                last_log = time.time()

    wallclock_s = time.time() - t0

    if not quiet:
        recent = episode_returns[-10:] or current_episode_return
        print(
            f"[ppo] final env_step={steps_per_env}/{steps_per_env} "
            f"total_steps={steps_per_env*num_envs}/{total_timesteps} "
            f"updates={n_updates} episodes={len(episode_returns)} "
            f"recent_return={np.mean(recent):.2f} "
            + _format_diagnostics(last_diag)
            + f" wall={wallclock_s:.1f}s",
            flush=True,
        )

    ckpt_path = output_dir / "checkpoint.pt"
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "policy_config": {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "action_count": action_count,
            "node_feature_dims": policy.node_feature_dims,
            "edge_types": policy.edge_types,
            # Global scalar features (design §8). run_eval._build_real_policy_fn
            # passes this back as `global_features=`; checkpoints predating
            # the key rebuild with the legacy clock-bearing tuple.
            "global_features": list(policy.global_features),
            # Fixed input scaling (None when policy.scale_inputs is false).
            # run_eval._build_real_policy_fn passes these back to the
            # constructor; checkpoints predating the keys load unscaled.
            "feature_scales": policy.feature_scales,
            "global_scales": policy.global_scales,
        },
        "total_timesteps": total_timesteps,
        "num_envs": num_envs,
        "seed": seed,
    }, ckpt_path)

    metrics = {
        "seed": seed,
        "total_timesteps": total_timesteps,
        "num_envs": num_envs,
        "n_episodes": len(episode_returns),
        "n_updates": n_updates,
        "mean_episodic_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "final_episodic_return": float(episode_returns[-1]) if episode_returns else None,
        "wallclock_s": wallclock_s,
        "gamma": gamma,
        "global_features": list(global_features),
        "action_names": list(envs[0].plan.action_ids),
        "final_diagnostics": last_diag,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    return TrainOutcome(
        checkpoint_path=ckpt_path,
        total_timesteps=total_timesteps,
        final_episodic_return=metrics["final_episodic_return"],
        mean_episodic_return=metrics["mean_episodic_return"],
        n_episodes=metrics["n_episodes"],
        wallclock_s=wallclock_s,
        seed=seed,
        train_log_path=train_log_path,
        n_updates=n_updates,
        last_diagnostics=last_diag,
    )


def _env_seed(base_seed: int, env_idx: int) -> int:
    """Distinct deterministic seed per env. Stays positive within int32."""
    return (base_seed * 1009 + env_idx * 31) & 0x7FFF_FFFF


def _action_frequencies(actions: list[int], action_count: int) -> dict[str, float]:
    """Fraction of the rollout spent on each plan action (all indices present,
    string keys for JSON)."""
    counts = np.bincount(np.asarray(actions, dtype=np.int64), minlength=action_count)
    n = max(1, len(actions))
    return {str(i): float(counts[i]) / n for i in range(action_count)}


def _format_diagnostics(diag: dict[str, Any] | None) -> str:
    """Compact stdout rendering of the latest update diagnostics."""
    if diag is None:
        return "(no update yet)"

    def _f(v: float | None, fmt: str = ".3f") -> str:
        return "nan" if v is None else format(v, fmt)

    freq = " ".join(f"{k}:{v:.2f}" for k, v in diag["action_freq"].items())
    return (
        f"entropy={_f(diag['entropy'])} approx_kl={_f(diag['approx_kl'], '.4f')} "
        f"clip_frac={_f(diag['clip_frac'])} value_loss={_f(diag['value_loss'], '.4f')} "
        f"explained_var={_f(diag['explained_variance'])} action_freq=[{freq}]"
    )


# ---------------------------------------------------------------------------
# PPO update + GAE
# ---------------------------------------------------------------------------

def _ppo_update(
    policy: GATActorCritic,
    optimizer: optim.Optimizer,
    buf: _RolloutBuffer,
    *,
    last_values: list[float],
    num_envs: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    epochs: int,
    minibatch_size: int,
    entropy_coef: float,
    value_coef: float,
    max_grad_norm: float,
    device: torch.device | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, float | None]:
    """One PPO update over the buffer. Returns update diagnostics:

    approx_kl          mean((ratio-1) - log ratio) — the k3 estimator of
                       KL(old || new), averaged over the LAST epoch's
                       minibatches (CleanRL convention; the policy is one
                       minibatch step short of its final state in each).
    clip_frac          fraction of |ratio-1| > clip_range in the last epoch
    policy_loss        mean clipped surrogate loss over the last epoch
    value_loss         mean critic MSE over the last epoch
    explained_variance 1 - Var(returns - V_rollout) / Var(returns), with the
                       PRE-update critic values (None if Var(returns) == 0)
    """
    if device is None:
        device = next(policy.parameters()).device
    if rng is None:
        rng = np.random.default_rng()
    n = len(buf)  # num_envs × steps
    steps_per_env = n // num_envs

    # Compute per-env GAE then flatten back to the buffer's stride layout.
    advantages_flat = [0.0] * n
    returns_flat = [0.0] * n
    for e in range(num_envs):
        # Per-env slices using stride=num_envs.
        env_rewards = [buf.rewards[i * num_envs + e] for i in range(steps_per_env)]
        env_values = [buf.values[i * num_envs + e] for i in range(steps_per_env)]
        env_dones = [buf.dones[i * num_envs + e] for i in range(steps_per_env)]
        env_advs, env_rets = _compute_gae(
            env_rewards, env_values, env_dones, last_values[e], gamma, gae_lambda,
        )
        for i in range(steps_per_env):
            advantages_flat[i * num_envs + e] = env_advs[i]
            returns_flat[i * num_envs + e] = env_rets[i]

    adv_t = torch.tensor(advantages_flat, dtype=torch.float32, device=device)
    ret_t = torch.tensor(returns_flat, dtype=torch.float32, device=device)
    old_log_prob_t = torch.tensor(buf.log_probs, dtype=torch.float32, device=device)
    action_t = torch.tensor(buf.actions, dtype=torch.long, device=device)

    # Critic fit on the rollout it is about to be trained on (pre-update).
    ret_np = np.asarray(returns_flat, dtype=np.float64)
    val_np = np.asarray(buf.values, dtype=np.float64)
    var_ret = float(np.var(ret_np))
    explained_variance: float | None = (
        None if var_ret <= 0.0 else float(1.0 - np.var(ret_np - val_np) / var_ret)
    )

    # Normalise advantages (CleanRL convention).
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    kl_sum = clip_sum = pl_sum = vl_sum = 0.0
    n_mb_last = 0
    for epoch in range(epochs):
        indices = rng.permutation(n)
        last_epoch = epoch == epochs - 1
        for start in range(0, n, minibatch_size):
            mb_idx = indices[start:start + minibatch_size]
            if len(mb_idx) < 2:
                continue

            # Batched forward over the minibatch.
            mb_graphs = [buf.graphs[i] for i in mb_idx]
            mb_states = [buf.states[i] for i in mb_idx]
            mb_masks = torch.stack([buf.masks[i] for i in mb_idx]).to(device)
            mb_batch = Batch.from_data_list(mb_graphs).to(device)
            mb_actions = action_t[mb_idx]

            new_log_probs, new_values, entropies = policy.evaluate_batch(
                mb_batch, mb_states, mb_masks, mb_actions,
            )

            log_ratio = new_log_probs - old_log_prob_t[mb_idx]
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
            actor_loss = -torch.min(
                ratio * adv_t[mb_idx],
                clipped * adv_t[mb_idx],
            ).mean()
            critic_loss = ((new_values - ret_t[mb_idx]) ** 2).mean()
            entropy_loss = -entropies.mean()

            loss = actor_loss + value_coef * critic_loss + entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            if last_epoch:
                with torch.no_grad():
                    kl_sum += float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_sum += float(((ratio - 1.0).abs() > clip_range).float().mean().item())
                    pl_sum += float(actor_loss.item())
                    vl_sum += float(critic_loss.item())
                n_mb_last += 1

    denom = max(1, n_mb_last)
    return {
        "approx_kl": kl_sum / denom if n_mb_last else None,
        "clip_frac": clip_sum / denom if n_mb_last else None,
        "policy_loss": pl_sum / denom if n_mb_last else None,
        "value_loss": vl_sum / denom if n_mb_last else None,
        "explained_variance": explained_variance,
    }


def _compute_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[list[float], list[float]]:
    """GAE per-env trajectory."""
    n = len(rewards)
    advantages = [0.0] * n
    last_gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else values[t + 1]
        next_non_terminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns
