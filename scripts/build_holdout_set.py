"""Build the frozen held-out evaluation set for the autoresearch loop.

Samples 20 hazard windows from the ISPRA Diga Sud Lido hourly water-level
archive (open-sea tide gauge on the south breakwater of Bocca di Porto del
Lido, Adriatic side; see scripts/ingest_lido_hazards.py for the sensor
provenance and BLOCKED.md [B3] for sensor-vs-inlet rationale),
severity-stratified into 4 bins of 5 each:

    low      peak < 110 cm
    medium   110 <= peak < 130
    high     130 <= peak < 150
    severe   peak >= 150

Deterministic (seed=42). Excludes any window starting within +/- 48 h of
2022-11-22 00:00 (the 22 Nov 2022 surge is reserved for the section 6
paper figure and must not appear in the holdout — that would leak the
headline event into per-iteration eval).

Outputs:
    data/eval/lido_holdout.csv     start_iso, peak_cm, bin
    data/eval/metadata.json        provenance + bin definitions + counts

Idempotent: re-running with the same source produces byte-identical CSV.
Pass --refresh to overwrite an existing CSV. Run with no args from the
repo root.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = REPO_ROOT / "data" / "cache" / "lido" / "hazards" / "water_level_hourly.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "eval"

WINDOW_HOURS = 24
N_PER_BIN = 5
SEED = 42

# Minimum separation (hours) between any two sampled windows in the same bin.
# At 24 h this guarantees no temporal overlap between any pair of evaluations.
MIN_SEP_HOURS = 24

NAMED_EVENT_ISO = "2022-11-22 00:00"
EXCLUSION_BUFFER_H = 48

BIN_EDGES = {
    "low":    (-np.inf, 110.0),
    "medium": (110.0, 130.0),
    "high":   (130.0, 150.0),
    "severe": (150.0, np.inf),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help="Path to water_level_hourly.csv")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="Output directory for lido_holdout.csv + metadata.json")
    ap.add_argument("--refresh", action="store_true",
                    help="Overwrite existing outputs")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out)
    out_csv = out_dir / "lido_holdout.csv"
    out_meta = out_dir / "metadata.json"

    if not src.exists():
        print(f"[FAIL] source not found: {src}")
        print("       Run `python scripts/ingest_lido_hazards.py` first.")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    if out_csv.exists() and not args.refresh:
        print(f"[skip] {out_csv} (use --refresh to overwrite)")
        return 0

    print(f"src    : {src}")
    print(f"out    : {out_dir}")
    print(f"seed   : {SEED}  bins: {list(BIN_EDGES)}  per-bin: {N_PER_BIN}")
    print(f"exclude: +/- {EXCLUSION_BUFFER_H} h around {NAMED_EVENT_ISO}")
    print()

    holdout, stats = _build(src)

    holdout.to_csv(out_csv, index=False, lineterminator="\n")
    print(f"[ok] wrote {len(holdout)} windows -> {out_csv}")

    src_for_meta = (
        src.relative_to(REPO_ROOT).as_posix()
        if src.is_relative_to(REPO_ROOT)
        else src.as_posix()
    )
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_csv": src_for_meta,
        "seed": SEED,
        "window_hours": WINDOW_HOURS,
        "min_separation_hours": MIN_SEP_HOURS,
        "n_per_bin": N_PER_BIN,
        # JSON has no Infinity literal; emit nulls (open-ended on that side).
        "bin_edges_cm": {
            k: [None if v[0] == -np.inf else v[0],
                None if v[1] ==  np.inf else v[1]]
            for k, v in BIN_EDGES.items()
        },
        "exclusion": {
            "named_event_iso": NAMED_EVENT_ISO,
            "buffer_hours": EXCLUSION_BUFFER_H,
        },
        "archive": stats["archive"],
        "n_valid_windows_total": stats["n_valid_windows_total"],
        "n_excluded_by_named_event_buffer": stats["n_excluded"],
        "n_per_bin_available_after_exclusion": stats["per_bin_available"],
        "n_per_bin_sampled": {k: int((holdout["bin"] == k).sum()) for k in BIN_EDGES},
        "datum": "ZMPS (Zero Mareografico Punta della Salute)",
        "time": "ora_solare (UTC+1, no DST). Timestamps naive.",
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] wrote metadata    -> {out_meta}")
    print()
    print("per-bin counts:")
    for b in BIN_EDGES:
        print(f"  {b:7s}  available={stats['per_bin_available'][b]:>5d}  "
              f"sampled={(holdout['bin'] == b).sum():>2d}")

    return 0


def _build(src: Path) -> tuple[pd.DataFrame, dict]:
    """Load source, find valid windows, bin, exclude, sample."""
    wl = pd.read_csv(src, parse_dates=["timestamp_solar"])
    wl = wl.set_index("timestamp_solar").sort_index()
    # Re-index to a dense hourly grid (matches src/gnn_drl_ews/hazards/real.py),
    # so gaps become NaN and the window picker can avoid them.
    full = pd.date_range(wl.index.min().floor("h"),
                         wl.index.max().ceil("h"),
                         freq="h")
    wl = wl.reindex(full)
    levels = wl["level_cm"].values
    timestamps = wl.index

    # Find all valid 24-hour windows (no NaN in window).
    # Mirrors `_valid_window_starts` in src/gnn_drl_ews/hazards/real.py.
    counts = pd.Series(levels).rolling(WINDOW_HOURS).count().values
    valid_end_mask = counts >= WINDOW_HOURS
    valid_start_idx = np.where(valid_end_mask)[0] - (WINDOW_HOURS - 1)
    valid_start_idx = valid_start_idx[valid_start_idx >= 0]

    # Window peak (max level over the 24-hour window) at each valid start.
    rolling_max = pd.Series(levels).rolling(WINDOW_HOURS).max().values
    peaks = rolling_max[valid_start_idx + (WINDOW_HOURS - 1)]

    n_valid_total = len(valid_start_idx)

    # Apply named-event exclusion zone.
    excluded_mask = _within_named_event_buffer(timestamps[valid_start_idx])
    keep_mask = ~excluded_mask
    valid_start_idx = valid_start_idx[keep_mask]
    peaks = peaks[keep_mask]
    n_excluded = int(excluded_mask.sum())

    # Bin assignment.
    bin_labels = _assign_bins(peaks)

    # Per-bin stratified sampling with a minimum-separation constraint, so
    # that no two sampled windows in the same bin overlap (or share a single
    # storm event peaking at the same hour). Important for the `severe` bin
    # where ~5-6 distinct historical events each generate ~24 candidate
    # 24-hour windows containing them — naive sampling would draw multiple
    # near-duplicate windows from the same surge.
    rng = np.random.default_rng(SEED)
    rows = []
    per_bin_available: dict[str, int] = {}
    for bin_name in BIN_EDGES:
        bin_idx_in_filtered = np.where(bin_labels == bin_name)[0]
        per_bin_available[bin_name] = int(len(bin_idx_in_filtered))
        if len(bin_idx_in_filtered) < N_PER_BIN:
            raise RuntimeError(
                f"Bin '{bin_name}' has only {len(bin_idx_in_filtered)} candidate "
                f"windows after exclusion (need {N_PER_BIN}). "
                f"Source: {src}"
            )
        bin_idx_sorted = np.sort(bin_idx_in_filtered)
        # Translate filtered-index back to absolute hourly position so
        # separation is in real hours.
        absolute_positions = valid_start_idx[bin_idx_sorted]
        chosen_filtered_idx = _sample_with_min_separation(
            bin_idx_sorted, absolute_positions, N_PER_BIN, MIN_SEP_HOURS, rng,
        )
        for j in chosen_filtered_idx:
            absolute_start_idx = int(valid_start_idx[j])
            rows.append({
                "start_iso": timestamps[absolute_start_idx].strftime("%Y-%m-%d %H:%M:%S"),
                "peak_cm":   round(float(peaks[j]), 2),
                "bin":       bin_name,
            })

    holdout = pd.DataFrame(rows, columns=["start_iso", "peak_cm", "bin"])

    stats = {
        "archive": {
            "first_timestamp": timestamps[0].strftime("%Y-%m-%d %H:%M:%S"),
            "last_timestamp":  timestamps[-1].strftime("%Y-%m-%d %H:%M:%S"),
            "n_hourly_rows":   int(len(wl)),
            "level_cm_range":  [float(np.nanmin(levels)), float(np.nanmax(levels))],
        },
        "n_valid_windows_total": int(n_valid_total),
        "n_excluded": n_excluded,
        "per_bin_available": per_bin_available,
    }
    return holdout, stats


def _sample_with_min_separation(
    bin_idx_sorted: np.ndarray,
    absolute_positions: np.ndarray,
    n: int,
    min_sep_hours: int,
    rng: np.random.Generator,
) -> list[int]:
    """Greedy random sample with minimum hourly separation between picks.

    Shuffles a permutation of the bin's candidate indices (deterministic
    given rng), then walks through and accepts each candidate only if it is
    at least `min_sep_hours` from every previously accepted pick. Raises if
    we can't reach n picks.
    """
    order = np.arange(len(bin_idx_sorted))
    rng.shuffle(order)
    chosen_indices: list[int] = []
    chosen_positions: list[int] = []
    for k in order:
        pos = int(absolute_positions[k])
        if all(abs(pos - cp) >= min_sep_hours for cp in chosen_positions):
            chosen_indices.append(int(bin_idx_sorted[k]))
            chosen_positions.append(pos)
            if len(chosen_indices) == n:
                break
    if len(chosen_indices) < n:
        raise RuntimeError(
            f"Could not find {n} windows with at least {min_sep_hours} h "
            f"separation; only {len(chosen_indices)} acceptable picks found. "
            f"Consider relaxing MIN_SEP_HOURS."
        )
    # Stable output ordering (chronological) so the CSV reads naturally.
    paired = sorted(zip(chosen_positions, chosen_indices))
    return [idx for _, idx in paired]


def _within_named_event_buffer(starts: pd.DatetimeIndex) -> np.ndarray:
    """Boolean mask: True for window starts within +/- buffer hours of named event."""
    event = pd.Timestamp(NAMED_EVENT_ISO)
    delta = pd.Timedelta(hours=EXCLUSION_BUFFER_H)
    lo = event - delta
    hi = event + delta
    return (starts >= lo) & (starts <= hi)


def _assign_bins(peaks: np.ndarray) -> np.ndarray:
    """Vectorised bin assignment. Returns a 1-D array of bin name strings."""
    out = np.empty(len(peaks), dtype=object)
    for name, (lo, hi) in BIN_EDGES.items():
        mask = (peaks >= lo) & (peaks < hi)
        out[mask] = name
    if (out == None).any():  # noqa: E711  (numpy mask comparison)
        raise RuntimeError("Bin coverage gap; some peaks did not match any bin.")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
