"""Phase 5 production sweep — generates the v1 paper deliverables.

Per notes/AUTORESEARCH.md Phase 5 + the resolved BLOCKED.md [B6] scope.

For each (config_name, config_path) in {lido_synthetic, lido_real}:
  - Train PPO for full-length (default 500k env steps × 8 envs) for K=3 seeds,
    using the best hyperparameters from the autoresearch loop's session 1
    (entropy_coef=0.025, gae_lambda=0.97, clip_range=0.25 — applied as
    a CLI override layer on top of the base config).
  - Evaluate every trained checkpoint on the 20-window holdout (3 env-seeds
    × 5 rollouts = 300 episodes per checkpoint).
  - Random-masked baseline: 30 rollouts on the holdout.
  - Rule-based PCE-threshold baseline: 30 rollouts on the holdout.
  - Named-event eval (22 Nov 2022 = 177 cm): every trained checkpoint + both
    baselines, single-rollout episode trace captured for plotting.
  - 1992-12-08 failure-case eval: same shape as the named-event eval; this
    is the storm where session 1's policy missed one of two simultaneous
    mandates (per STATUS [M2-autoresearch-session1] sanity check).

Outputs at `runs/<sweep_id>/<config_name>/`:
  seed-K/checkpoint.pt
  seed-K/training_metrics.csv
  seed-K/eval_holdout.json
  seed-K/eval_named_event_2022_11_22.json
  seed-K/eval_failure_case_1992_12_08.json
  baselines/random_masked/eval_holdout.json
  baselines/random_masked/eval_named_event_2022_11_22.json
  baselines/random_masked/eval_failure_case_1992_12_08.json
  baselines/rule_based/eval_holdout.json
  baselines/rule_based/eval_named_event_2022_11_22.json
  baselines/rule_based/eval_failure_case_1992_12_08.json

Plus top-level `runs/<sweep_id>/`:
  sweep_manifest.json   (config best-config, seeds, timesteps, all paths)
  summary.md            (human-readable headline numbers per config)

This script is launched by `scripts/autoresearch_launch.sh --mode production-sweep`
on an H100 droplet. Same provisioning, secrets, exfil, notify infrastructure
as the autoresearch loop session.

Usage:
    python scripts/sweep_v1.py \\
        --sweep-id sweep-v1 \\
        --total-timesteps 500000 \\
        --seeds 3 \\
        --out-dir runs/sweep-v1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.env import EWSEnv
from gnn_drl_ews.eval.run_eval import (
    run_eval,
    _rollout_one_episode,
    _compose_seed,
    _config_for_window,
)
from gnn_drl_ews.baselines.rule_based import build_rule_based_policy_fn
from gnn_drl_ews.plan import load_plan


# Best config from autoresearch session-003 (lido_real, reward-shaping).
# Iter 1 with `reward.weights.compliance: 1.0` (default HPs otherwise) hit
# compliance 0.908 / return -249.7 on its first trained seed — vs sweep-v2's
# bimodal PPO mean of 0.436. Iters 2-3 with weights {2.0, 1.5} both
# under-performed iter 1, confirming the sweet spot. Variable name kept
# for code-history continuity; provenance is now session-003.
BEST_HYPERPARAMS_FROM_SESSION1: dict[str, float] = {
    "reward.weights.compliance": 1.0,
}

# Named-event paper figures.
NAMED_EVENT_22_NOV_2022 = "2022-11-22 00:00:00"   # 177 cm peak — paper §6 figure
FAILURE_CASE_1992_12_08 = "1992-12-08 03:00:00"   # 157 cm — session 1's single miss


@dataclass
class SweepConfig:
    sweep_id: str
    out_dir: Path
    total_timesteps: int
    seeds: int
    n_baseline_rollouts: int
    configs: list[tuple[str, Path]]  # (name, base_config_path)


def _apply_hyperparam_overrides(base_cfg: dict, overrides: dict[str, float]) -> dict:
    """Apply dotted-path overrides into a deepcopy of base_cfg."""
    import copy
    cfg = copy.deepcopy(base_cfg)
    for path, value in overrides.items():
        keys = path.split(".")
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return cfg


def _train_one_seed(applied_cfg_path: Path, seed: int, total_timesteps: int,
                    out_dir: Path) -> Path:
    """Run `python -m gnn_drl_ews.train` and return the checkpoint path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pt"
    # Per-seed skip: if checkpoint already exists from a prior aborted run,
    # don't re-train. The caller is responsible for the eval pass against it.
    if ckpt.exists():
        print(f"[sweep] train seed={seed}: checkpoint present, skipping", flush=True)
        return ckpt
    cmd = [
        sys.executable, "-m", "gnn_drl_ews.train",
        "--config", str(applied_cfg_path),
        "--seed", str(seed),
        "--total-timesteps", str(total_timesteps),
        "--out-dir", str(out_dir),
    ]
    print(f"[sweep] train seed={seed} -> {out_dir}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"train.py failed for seed={seed}, rc={result.returncode}")
    dt = time.time() - t0
    print(f"[sweep] train seed={seed} done in {dt:.0f}s", flush=True)
    if not ckpt.exists():
        raise FileNotFoundError(f"expected checkpoint at {ckpt}, not found")
    return ckpt


def _train_seeds_parallel(applied_cfg_path: Path, seeds: list[int],
                          total_timesteps: int, cfg_dir: Path,
                          max_concurrent: int | None = None) -> dict[int, Path]:
    """Train multiple seeds concurrently as independent subprocesses.

    Returns {seed: checkpoint_path}. Subprocesses don't share Python state
    so each gets its own torch process with its own GPU memory slice. On
    a single droplet, the GPU is shared (~600 MiB per process); the CPU
    bottleneck (env loop) parallelises across vCPUs.

    `max_concurrent` defaults to len(seeds). Cap it if you want to limit
    GPU memory pressure (each subprocess holds ~600 MiB on the Ada 6000).
    """
    if max_concurrent is None:
        max_concurrent = len(seeds)
    out: dict[int, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as ex:
        futures = {
            ex.submit(_train_one_seed, applied_cfg_path, s, total_timesteps,
                      cfg_dir / f"seed-{s}"): s
            for s in seeds
        }
        for fut in concurrent.futures.as_completed(futures):
            s = futures[fut]
            ckpt = fut.result()  # re-raises subprocess errors here
            out[s] = ckpt
    return out


def _eval_holdout(checkpoint_path: Path | None, config: dict,
                  policy_fn=None, k_seeds: int = 3,
                  n_rollouts: int = 5) -> dict:
    """Wrap run_eval; either checkpoint OR explicit policy_fn (for baselines)."""
    return run_eval(
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
        config=config,
        k_seeds=k_seeds,
        n_rollouts=n_rollouts,
        policy_fn=policy_fn,
    )


def _eval_one_window(config: dict, window_iso: str, env_seed: int,
                     policy_fn) -> dict:
    """Run one episode against a specific window. Captures full trajectory.

    Builds an env on demand. For multi-rollout callers (e.g. named-event
    eval over k seeds) the env is rebuilt per call — fine because that
    path is k=3 to 5 episodes total, not the 300-episode holdout loop
    where caching matters.
    """
    env = EWSEnv(_config_for_window(config, window_iso))
    return _rollout_one_episode(
        env=env,
        env_seed=env_seed,
        policy_fn=policy_fn,
    )


def _build_policy_fn_for_checkpoint(checkpoint_path: Path):
    """Wrap _build_real_policy_fn so we can call it with our error context."""
    from gnn_drl_ews.eval.run_eval import _build_real_policy_fn
    return _build_real_policy_fn(checkpoint_path)


def _named_event_eval(config: dict, window_iso: str, policy_fn,
                      tag: str, k_seeds: int = 3) -> dict:
    """Run k seeds × 1 rollout on a single named window. Returns per-seed
    trajectory + plan_compliance + return."""
    from gnn_drl_ews.eval.plan_compliance import compliance as plan_compliance_fn
    plan = load_plan(config["plan"]["path"])

    out = {"window_iso": window_iso, "tag": tag, "per_seed": []}
    for k in range(k_seeds):
        env_seed = _compose_seed(k, window_iso, 0)
        ep = _eval_one_window(config, window_iso, env_seed, policy_fn)
        comp = plan_compliance_fn(ep["trajectory"], plan)
        out["per_seed"].append({
            "k": k,
            "env_seed": env_seed,
            "compliance": float(comp),
            "return": float(ep["return"]),
            "success_rate": float(ep["success_rate"]),
            "trajectory": ep["trajectory"],
        })
    return out


def _process_one_config(name: str, base_cfg_path: Path,
                        sweep_cfg: SweepConfig) -> dict[str, Any]:
    """Train K seeds + run baselines + run named events for one base config."""
    cfg_dir = sweep_cfg.out_dir / name
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Per-config skip: if all expected outputs already exist (K seeds with
    # checkpoints + baselines + named events), reconstruct the summary from
    # disk and return without re-running. Lets us re-run the sweep for one
    # config without burning compute on a previously-completed config.
    expected_seed_files = ["checkpoint.pt", "eval_holdout.json",
                           "eval_named_event_2022_11_22.json",
                           "eval_failure_case_1992_12_08.json"]
    expected_baseline_files = ["eval_holdout.json",
                               "eval_named_event_2022_11_22.json",
                               "eval_failure_case_1992_12_08.json"]
    seeds_complete = all(
        all((cfg_dir / f"seed-{s}" / fn).exists() for fn in expected_seed_files)
        for s in range(sweep_cfg.seeds)
    )
    baselines_complete = all(
        all((cfg_dir / "baselines" / b / fn).exists() for fn in expected_baseline_files)
        for b in ("random_masked", "rule_based")
    )
    if seeds_complete and baselines_complete:
        print(f"[sweep] {name}: all outputs present, skipping (use rm -rf "
              f"{cfg_dir} to force re-run)", flush=True)
        # Reconstruct summary block from on-disk evals.
        summary = {"config_name": name, "base_config": str(base_cfg_path),
                   "seeds": [], "baselines": {}, "named_events": {
                       "22_nov_2022": NAMED_EVENT_22_NOV_2022,
                       "1992_12_08": FAILURE_CASE_1992_12_08,
                   }}
        for seed in range(sweep_cfg.seeds):
            ev = json.loads((cfg_dir / f"seed-{seed}" / "eval_holdout.json").read_text(encoding="utf-8"))
            summary["seeds"].append({
                "seed": seed,
                "checkpoint": str(cfg_dir / f"seed-{seed}" / "checkpoint.pt"),
                "eval_holdout": ev["mean"],
                "eval_holdout_pooled_std": ev["pooled_std"],
            })
        for b in ("random_masked", "rule_based"):
            ev = json.loads((cfg_dir / "baselines" / b / "eval_holdout.json").read_text(encoding="utf-8"))
            summary["baselines"][b] = ev["mean"]
        return summary

    base_cfg = load_config(base_cfg_path)
    applied_cfg = _apply_hyperparam_overrides(base_cfg, BEST_HYPERPARAMS_FROM_SESSION1)
    applied_cfg_path = cfg_dir / "applied_config.yaml"
    with open(applied_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(applied_cfg, f, sort_keys=False)
    print(f"[sweep] {name}: applied config -> {applied_cfg_path}", flush=True)

    summary = {"config_name": name, "base_config": str(base_cfg_path),
               "seeds": [], "baselines": {}, "named_events": {}}

    # ---- Train K seeds in parallel (single-droplet within-droplet parallelism) ----
    seed_list = list(range(sweep_cfg.seeds))
    print(f"[sweep] {name}: training {len(seed_list)} seeds in parallel", flush=True)
    ckpts = _train_seeds_parallel(applied_cfg_path, seed_list,
                                  sweep_cfg.total_timesteps, cfg_dir)

    # ---- Eval each trained checkpoint (sequential — fast vs training) ----
    for seed in seed_list:
        seed_dir = cfg_dir / f"seed-{seed}"
        ckpt = ckpts[seed]
        eval_path = seed_dir / "eval_holdout.json"
        if eval_path.exists():
            print(f"[sweep] eval seed={seed}: results present, skipping", flush=True)
            eval_holdout = json.loads(eval_path.read_text(encoding="utf-8"))
        else:
            eval_holdout = _eval_holdout(ckpt, applied_cfg)
            eval_path.write_text(json.dumps(eval_holdout, indent=2, default=str),
                                 encoding="utf-8")
        # Per-trained-policy named-event results (skip if present).
        ne22_path = seed_dir / "eval_named_event_2022_11_22.json"
        ne92_path = seed_dir / "eval_failure_case_1992_12_08.json"
        if not (ne22_path.exists() and ne92_path.exists()):
            policy_fn = _build_policy_fn_for_checkpoint(ckpt)
            if not ne22_path.exists():
                ne_22 = _named_event_eval(applied_cfg, NAMED_EVENT_22_NOV_2022,
                                          policy_fn, tag="ppo_22nov2022")
                ne22_path.write_text(json.dumps(ne_22, indent=2, default=str),
                                     encoding="utf-8")
            if not ne92_path.exists():
                ne_92 = _named_event_eval(applied_cfg, FAILURE_CASE_1992_12_08,
                                          policy_fn, tag="ppo_1992_12_08")
                ne92_path.write_text(json.dumps(ne_92, indent=2, default=str),
                                     encoding="utf-8")
        summary["seeds"].append({
            "seed": seed,
            "checkpoint": str(ckpt),
            "eval_holdout": eval_holdout["mean"],
            "eval_holdout_pooled_std": eval_holdout["pooled_std"],
        })

    # ---- Baselines (random-masked + rule-based) ----
    plan = load_plan(applied_cfg["plan"]["path"])
    baselines_dir = cfg_dir / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)

    # Random-masked: pass `checkpoint_path=None` to fall through to random.
    rm_dir = baselines_dir / "random_masked"
    rm_dir.mkdir(parents=True, exist_ok=True)
    rm_eval = _eval_holdout(None, applied_cfg,
                            k_seeds=sweep_cfg.n_baseline_rollouts // 5 or 1,
                            n_rollouts=5)
    with open(rm_dir / "eval_holdout.json", "w", encoding="utf-8") as f:
        json.dump(rm_eval, f, indent=2, default=str)
    summary["baselines"]["random_masked"] = rm_eval["mean"]

    # Rule-based: build policy_fn from plan thresholds.
    rb_dir = baselines_dir / "rule_based"
    rb_dir.mkdir(parents=True, exist_ok=True)
    rb_policy = build_rule_based_policy_fn(plan)
    rb_eval = _eval_holdout(None, applied_cfg, policy_fn=rb_policy,
                            k_seeds=sweep_cfg.n_baseline_rollouts // 5 or 1,
                            n_rollouts=5)
    with open(rb_dir / "eval_holdout.json", "w", encoding="utf-8") as f:
        json.dump(rb_eval, f, indent=2, default=str)
    summary["baselines"]["rule_based"] = rb_eval["mean"]

    # Baseline named-event traces.
    for tag, window_iso, fname in [
        ("rm_22nov2022", NAMED_EVENT_22_NOV_2022, "eval_named_event_2022_11_22.json"),
        ("rm_1992_12_08", FAILURE_CASE_1992_12_08, "eval_failure_case_1992_12_08.json"),
    ]:
        rm_named = _named_event_eval(applied_cfg, window_iso,
                                     _build_random_masked_for_baseline(),
                                     tag=tag)
        with open(rm_dir / fname, "w", encoding="utf-8") as f:
            json.dump(rm_named, f, indent=2, default=str)

    for tag, window_iso, fname in [
        ("rb_22nov2022", NAMED_EVENT_22_NOV_2022, "eval_named_event_2022_11_22.json"),
        ("rb_1992_12_08", FAILURE_CASE_1992_12_08, "eval_failure_case_1992_12_08.json"),
    ]:
        rb_named = _named_event_eval(applied_cfg, window_iso, rb_policy, tag=tag)
        with open(rb_dir / fname, "w", encoding="utf-8") as f:
            json.dump(rb_named, f, indent=2, default=str)

    summary["named_events"] = {
        "22_nov_2022": NAMED_EVENT_22_NOV_2022,
        "1992_12_08": FAILURE_CASE_1992_12_08,
    }
    return summary


def _build_random_masked_for_baseline():
    """Reuse run_eval's random-masked policy with a fresh closure (so each
    baseline call is independent)."""
    from gnn_drl_ews.eval.run_eval import _random_masked_policy
    return _random_masked_policy


def _write_summary_md(manifest: dict, out: Path) -> None:
    lines = [
        f"# Sweep `{manifest['sweep_id']}` — summary",
        "",
        f"- Total timesteps per seed: **{manifest['total_timesteps']:,}**",
        f"- Seeds per config: **{manifest['seeds']}**",
        f"- Baseline rollouts per (config, baseline): **{manifest['n_baseline_rollouts']}**",
        f"- Best hyperparameters (from session 1): `{manifest['best_hyperparams']}`",
        "",
        "## Per-config headline",
        "",
    ]
    for cfg in manifest["configs"]:
        cname = cfg["config_name"]
        seed_pcs = [s["eval_holdout"]["plan_compliance"] for s in cfg["seeds"]]
        seed_rets = [s["eval_holdout"]["return"] for s in cfg["seeds"]]
        rm = cfg["baselines"].get("random_masked", {}) or {}
        rb = cfg["baselines"].get("rule_based", {}) or {}
        lines.extend([
            f"### {cname}",
            f"- PPO compliance per seed: {[f'{x:.3f}' for x in seed_pcs]} → mean **{np.mean(seed_pcs):.3f}**",
            f"- PPO return per seed: {[f'{x:.1f}' for x in seed_rets]} → mean **{np.mean(seed_rets):.1f}**",
            f"- Random-masked baseline compliance: **{rm.get('plan_compliance', 'n/a')}**",
            f"- Rule-based baseline compliance: **{rb.get('plan_compliance', 'n/a')}**",
            "",
        ])
    out.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-id", default="sweep-v1")
    ap.add_argument("--total-timesteps", type=int, default=500_000,
                    help="env steps per seed (per config). Default 500k.")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-baseline-rollouts", type=int, default=30,
                    help="Total per-baseline rollouts on the holdout. Will be "
                         "split as ceil(N/5) seeds × 5 rollouts under run_eval's "
                         "per_seed schema.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "sweep-v1")
    ap.add_argument("--configs", default="lido_real",
                    help="Comma-separated config names under configs/. "
                         "Each must exist as configs/<name>.yaml. "
                         "Default is lido_real only (synthetic is dev "
                         "scaffolding, not a paper subject).")
    args = ap.parse_args()

    configs = []
    for name in args.configs.split(","):
        name = name.strip()
        path = REPO_ROOT / "configs" / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"config not found: {path}")
        configs.append((name, path))

    sweep_cfg = SweepConfig(
        sweep_id=args.sweep_id,
        out_dir=args.out_dir,
        total_timesteps=args.total_timesteps,
        seeds=args.seeds,
        n_baseline_rollouts=args.n_baseline_rollouts,
        configs=configs,
    )
    sweep_cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Done-sentinel: if a prior invocation completed successfully (manifest
    # written), this run is a no-op. Mirrors autoresearch_loop's
    # --resume-if-journaled. The systemd unit's Restart=always would
    # otherwise re-run the sweep on clean exit and overwrite checkpoints.
    sentinel = sweep_cfg.out_dir / "sweep_manifest.json"
    if sentinel.exists():
        print(f"[sweep] {sweep_cfg.sweep_id}: sweep_manifest.json already exists at "
              f"{sentinel}; assuming complete. Exit 0 without re-running.", flush=True)
        return

    print(f"[sweep] starting {sweep_cfg.sweep_id}", flush=True)
    print(f"[sweep] configs: {[name for name, _ in configs]}", flush=True)
    print(f"[sweep] timesteps={args.total_timesteps:,} seeds={args.seeds}", flush=True)

    manifest = {
        "sweep_id": sweep_cfg.sweep_id,
        "total_timesteps": sweep_cfg.total_timesteps,
        "seeds": sweep_cfg.seeds,
        "n_baseline_rollouts": sweep_cfg.n_baseline_rollouts,
        "best_hyperparams": BEST_HYPERPARAMS_FROM_SESSION1,
        "configs": [],
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for name, base_path in configs:
        cfg_summary = _process_one_config(name, base_path, sweep_cfg)
        manifest["configs"].append(cfg_summary)

    manifest["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(sweep_cfg.out_dir / "sweep_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    _write_summary_md(manifest, sweep_cfg.out_dir / "summary.md")

    print(f"[sweep] DONE: {sweep_cfg.out_dir}", flush=True)


if __name__ == "__main__":
    main()
