"""Reward-v2 retrain sweep: train K seeds per config variant in parallel
subprocesses, then evaluate every checkpoint on the tune and test window sets.

    python scripts/sweep_v2.py --sweep-id v2-main --seeds 5 \
        --variant default \
        --variant wd0.1:reward.weights_v2.displaced=0.1 \
        --variant wd0.4:reward.weights_v2.displaced=0.4 \
        --variant nomsg \
        --total-timesteps 500000 --max-concurrent 16

Variant syntax: `name[:dotted.key=value,...]`; values are parsed with
yaml.safe_load, so `policy.num_layers=0` is the int 0, `reward.weights_v2.
displaced=0.1` a float, `plan.mandate_mode=shaped` a string. Names listed in
NAMED_VARIANTS (e.g. `nomsg` = no message passing, `policy.num_layers=0`)
expand to their overrides when given without an explicit override list.

Outputs under runs/<sweep-id>/<variant>/seed-<k>/{checkpoint.pt,metrics.json,
train.log,eval_tune.json,eval_test.json} (per-seed, per-window results),
runs/<sweep-id>/summary.json and runs/<sweep-id>/summary.md (variant × set:
mean ± std across seeds of return, success, harm_person_hours,
displaced_person_hours, peak_unsafe_pop, evac_lead_h). Resumable: existing
checkpoints / eval JSONs are skipped.

Evaluation is STRICT: a checkpoint that fails to load raises instead of
being silently replaced by a random-masked policy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config  # noqa: E402
from gnn_drl_ews.eval.run_eval import json_safe, run_eval  # noqa: E402

SETS = {"tune": REPO_ROOT / "data" / "eval" / "tune.csv",
        "test": REPO_ROOT / "data" / "eval" / "test.csv"}

# Variant names that carry their own overrides when none are given on the
# command line (`--variant nomsg` == `--variant nomsg:policy.num_layers=0`).
NAMED_VARIANTS: dict[str, dict[str, str]] = {
    "default": {},
    "nomsg": {"policy.num_layers": "0"},     # ablation: no message passing (design §8)
}

# Metrics reported in summary.md (key, header, format for mean ± std).
SUMMARY_METRICS: tuple[tuple[str, str, str], ...] = (
    ("return", "return", "{:.3f}"),
    ("success", "success", "{:.3f}"),
    ("harm_person_hours", "harm_person_h", "{:,.0f}"),
    ("displaced_person_hours", "displaced_person_h", "{:,.0f}"),
    ("peak_unsafe_pop", "peak_unsafe_pop", "{:,.0f}"),
    ("evac_lead_h", "evac_lead_h", "{:.2f}"),
)


# ---------------------------------------------------------------------------
# Config overrides
# ---------------------------------------------------------------------------

def _apply(cfg: dict, overrides: dict[str, str]) -> dict:
    """Deep-copy `cfg` and set each dotted key to yaml.safe_load(value)
    (so "0" -> 0, "0.1" -> 0.1, "true" -> True, "abc" -> "abc")."""
    cfg = copy.deepcopy(cfg)
    for path, raw in overrides.items():
        node = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            nxt = node.get(k)
            if not isinstance(nxt, dict):
                nxt = {}
                node[k] = nxt
            node = nxt
        node[keys[-1]] = yaml.safe_load(str(raw))
    return cfg


def _parse_variant(spec: str) -> tuple[str, dict[str, str]]:
    """`name` or `name:key=val,key=val`. A bare name in NAMED_VARIANTS
    expands to its canonical overrides; explicit overrides win."""
    if ":" not in spec:
        return spec, dict(NAMED_VARIANTS.get(spec, {}))
    name, rest = spec.split(":", 1)
    ov: dict[str, str] = {}
    for kv in rest.split(","):
        kv = kv.strip()
        if not kv:
            continue
        if "=" not in kv:
            raise ValueError(f"variant override {kv!r} must be dotted.key=value")
        k, v = kv.split("=", 1)
        ov[k.strip()] = v.strip()
    return name, ov


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

def _train(applied_cfg: Path, seed: int, steps: int, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        print(f"[sweep] seed={seed} {out.parent.name}: checkpoint present, skip", flush=True)
        return ckpt
    cmd = [sys.executable, "-m", "gnn_drl_ews.train", "--config", str(applied_cfg),
           "--seed", str(seed), "--total-timesteps", str(steps), "--out-dir", str(out)]
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not ckpt.exists():
        raise RuntimeError(f"train failed seed={seed} variant={out.parent.name} rc={rc} (see {out/'train.log'})")
    print(f"[sweep] seed={seed} {out.parent.name}: trained in {time.time()-t0:.0f}s", flush=True)
    return ckpt


def _eval(ckpt: Path, cfg: dict, set_name: str, out: Path, sets: dict[str, Path] = SETS, k_seeds: int = 1) -> dict:
    """Evaluate one checkpoint on one window set; cached as eval_<set>.json
    (per-seed, per-window results in `per_window` / `per_episode`)."""
    p = out / f"eval_{set_name}.json"
    if p.exists():
        return json.loads(p.read_text())
    ecfg = copy.deepcopy(cfg)
    ecfg.setdefault("hazards", {})["mode"] = "named_event"
    res = run_eval(checkpoint_path=str(ckpt), config=ecfg, holdout_csv=sets[set_name],
                   k_seeds=k_seeds, n_rollouts=1, strict=True)
    res["checkpoint"] = str(ckpt)
    res["set"] = set_name
    res["windows_csv"] = str(sets[set_name])
    p.write_text(json.dumps(json_safe(res), indent=1, allow_nan=False))
    return res


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _mean_std(values: list[Any]) -> tuple[float | None, float | None, int]:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and np.isfinite(float(v))]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals, ddof=0)), len(vals)


def summarise(variants: dict[str, list[dict]], set_names: list[str]) -> dict:
    """variants: name -> [{"seed": s, "<set>": mean-metrics-dict, ...}, ...].
    Returns {variant: {set: {metric: {"mean", "std", "n"}}}} over seeds."""
    out: dict = {}
    for name, rows in variants.items():
        out[name] = {}
        for set_name in set_names:
            per_seed = [r[set_name] for r in rows if isinstance(r.get(set_name), dict)]
            if not per_seed:
                continue
            keys: list[str] = []
            for d in per_seed:
                for k in d:
                    if k not in keys:
                        keys.append(k)
            block: dict = {}
            for k in keys:
                m, s, n = _mean_std([d.get(k) for d in per_seed])
                block[k] = {"mean": m, "std": s, "n": n}
            out[name][set_name] = block
    return out


def _fmt_ms(cell: dict | None, fmt: str) -> str:
    if not cell or cell.get("mean") is None:
        return "—"
    m = fmt.format(cell["mean"])
    s = fmt.format(cell["std"]) if cell.get("std") is not None else "—"
    return f"{m} ± {s}"


def render_summary_md(sweep_id: str, stats: dict, set_names: list[str],
                      total_timesteps: int | None = None) -> str:
    header = ["variant", "set", "seeds"] + [h for _, h, _ in SUMMARY_METRICS]
    lines = [
        f"# Sweep {sweep_id} — variant × set, mean ± std across seeds",
        "",
    ]
    if total_timesteps is not None:
        lines += [f"total_timesteps per seed = {total_timesteps:,}", ""]
    lines += [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", "---", "---:"] + ["---:"] * len(SUMMARY_METRICS)) + "|",
    ]
    for name, by_set in stats.items():
        for set_name in set_names:
            block = by_set.get(set_name)
            if not block:
                continue
            n = max((c.get("n", 0) for c in block.values()), default=0)
            cells = [name, set_name, str(n)] + [_fmt_ms(block.get(k), fmt) for k, _, fmt in SUMMARY_METRICS]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Each cell: mean ± std (population std, ddof=0) of the per-seed window-mean across the seeds "
        "that produced a checkpoint. harm_person_h / displaced_person_h = person-hours (normalised × P); "
        "peak_unsafe_pop = persons exposed at the worst hour; evac_lead_h averaged over episodes where "
        "both a flood and an evacuation occurred. Eval is deterministic (named_event, k_seeds=1).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-id", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "lido_real.yaml"))
    ap.add_argument("--variant", action="append", default=[],
                    help="name[:dotted.key=val,...]; bare `nomsg` = policy.num_layers=0")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--total-timesteps", type=int, default=500_000)
    ap.add_argument("--max-concurrent", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-k-seeds", type=int, default=1, help="forecast replicas per window at eval (instance B: 5)")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS),
                    help="window sets to evaluate on (default: tune test)")
    args = ap.parse_args(argv)
    variants = [_parse_variant(v) for v in (args.variant or ["default"])]
    base = load_config(args.config)
    root = REPO_ROOT / "runs" / args.sweep_id
    root.mkdir(parents=True, exist_ok=True)
    set_names = [s for s in args.sets if SETS[s].exists()]
    missing_sets = [s for s in args.sets if not SETS[s].exists()]
    if missing_sets:
        print(f"[sweep] WARNING window sets missing (run scripts/build_split.py): "
              f"{[str(SETS[s]) for s in missing_sets]}", flush=True)

    jobs = []
    for name, ov in variants:
        vdir = root / name
        vdir.mkdir(parents=True, exist_ok=True)
        cfg = _apply(base, ov)
        applied = vdir / "applied_config.yaml"
        applied.write_text(yaml.safe_dump(cfg, sort_keys=False))
        (vdir / "overrides.json").write_text(json.dumps(ov, indent=1))
        for s in range(args.seed_offset, args.seed_offset + args.seeds):
            jobs.append((name, applied, cfg, s, vdir / f"seed-{s}"))
    print(f"[sweep] {len(jobs)} train jobs, max_concurrent={args.max_concurrent}; "
          f"variants={[(n, ov) for n, ov in variants]}", flush=True)

    if not args.eval_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
            futs = {ex.submit(_train, applied, s, args.total_timesteps, out): (name, s)
                    for name, applied, cfg, s, out in jobs}
            for f in concurrent.futures.as_completed(futs):
                f.result()

    summary: dict = {"sweep_id": args.sweep_id, "total_timesteps": args.total_timesteps,
                     "sets": {s: str(SETS[s]) for s in set_names},
                     "variant_overrides": {n: ov for n, ov in variants},
                     "variants": {}}
    for name, applied, cfg, s, out in jobs:
        ckpt = out / "checkpoint.pt"
        if not ckpt.exists():
            print(f"[sweep] {name} seed={s}: no checkpoint, skipped in summary", flush=True)
            continue
        row: dict = {"seed": s}
        for set_name in set_names:
            res = _eval(ckpt, cfg, set_name, out, k_seeds=args.eval_k_seeds)
            row[set_name] = res["mean"]
        summary["variants"].setdefault(name, []).append(row)
        print(f"[sweep] eval {name} seed={s}: " + " | ".join(
            f"{k}: ret={_f(v.get('return'), '{:+.3f}')} succ={_f(v.get('success'), '{:.2f}')} "
            f"harm_ph={_f(v.get('harm_person_hours'), '{:,.0f}')} "
            f"disp_ph={_f(v.get('displaced_person_hours'), '{:,.0f}')}"
            for k, v in row.items() if isinstance(v, dict)), flush=True)

    stats = summarise(summary["variants"], set_names)
    summary["stats"] = stats
    # Legacy flat keys kept for wave-1 readers.
    for name, by_set in stats.items():
        for set_name, block in by_set.items():
            summary["variants"][f"{name}__{set_name}_mean"] = {
                k: c["mean"] for k, c in block.items() if c["mean"] is not None}
            summary["variants"][f"{name}__{set_name}_std"] = {
                k: c["std"] for k, c in block.items() if c["std"] is not None}
    (root / "summary.json").write_text(json.dumps(json_safe(summary), indent=1, allow_nan=False))
    md = render_summary_md(args.sweep_id, stats, set_names, args.total_timesteps)
    (root / "summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    print(f"[sweep] DONE -> {root/'summary.json'}  {root/'summary.md'}", flush=True)


def _f(v: Any, fmt: str) -> str:
    return "—" if not isinstance(v, (int, float)) else fmt.format(v)


if __name__ == "__main__":
    main()
