"""Build the frozen TUNE / TEST split for reward-v2 evaluation (design §4, §8).

Reads the ISPRA Diga Sud Lido hourly water-level archive
(data/cache/lido/hazards/water_level_hourly.csv, ZMPS cm, ora_solare) and
produces two disjoint window sets:

    bin      peak (cm)        tune  test   how
    severe   >= 150           1     3      fixed assignment by event date
    high     [130, 150)       5     5      seeded sample of storm EVENTS
    medium   [110, 130)       5     5      seeded sample of storm EVENTS
    low      < 110            5     5      seeded uniform window starts
                              ----  ----
                              16    18

Of the 6 severe events in the archive, 2 (2008-12-01, 2013-02-11) are
left to TRAINING — they are not in either CSV, so the mixture sampler may
draw them — and recorded under `severe_train_events` in the metadata.

Window geometry (wave 2): each window must be gap-free for WINDOW_HOURS = 37
consecutive hours = hazards.T: a 25-hour episode window (hour 0 is the
initial state, hours 1..24 are the 24 scored transitions) plus a 12-hour
forecast horizon the env exposes as lookahead features. The event peak sits
at hour PEAK_OFFSET_HOURS = 10 (10 h of lead time inside the scored part).

Storm EVENTS are contiguous runs of hours at or above a bin threshold,
merged when the gap between runs is <= 72 h; each event is assigned to the
highest bin its peak reaches (so a 130-threshold event peaking at 152 cm is
severe, not high). Event windows start at peak_hour - 10; if that window is
not gap-free the nearest gap-free start is used instead.

High/medium candidates are drawn only from events whose window keeps
>= 72 h clear of every severe event run (severe events dominate the tail; a
"high" window that is really the shoulder of a severe surge would leak).
Low windows are drawn uniformly among gap-free windows whose 37-h maximum is
< 110 cm and that are >= 72 h from every other chosen window (both sets).

Outputs (data/eval/ by default):
    tune.csv, test.csv        start_iso, peak_cm, bin, event_peak_iso
    split_metadata.json       seed, definitions, event counts, exclusions

Deterministic (seed=42), idempotent (byte-identical CSVs on re-run). Existing
outputs are left alone unless --refresh is given. Run from the repo root:

    python scripts/build_split.py [--refresh] [--src ...] [--out ...]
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

SEED = 42
EPISODE_HOURS = 25            # hours 0..24: initial state + 24 scored transitions
FORECAST_HORIZON_HOURS = 12   # lookahead the env exposes as forecast features
WINDOW_HOURS = EPISODE_HOURS + FORECAST_HORIZON_HOURS   # 37 = hazards.T; gap-free hours required
PEAK_OFFSET_HOURS = 10        # window start = peak_hour - 10
EVENT_GAP_HOURS = 72          # runs closer than this merge into one event
MIN_SEP_HOURS = 72            # minimum separation between any two chosen windows

BIN_ORDER = ["low", "medium", "high", "severe"]
BIN_EDGES = {
    "low":    (-np.inf, 110.0),
    "medium": (110.0, 130.0),
    "high":   (130.0, 150.0),
    "severe": (150.0, np.inf),
}
EVENT_THRESHOLDS = {"severe": 150.0, "high": 130.0, "medium": 110.0}
N_SAMPLED = {"high": 5, "medium": 5, "low": 5}   # per set

# Severe events are too few (6 in the archive) to sample: fixed assignment
# by DATE (design §8). A date matches an event if it is the date of the
# event peak OR the date of the window start (peak - 10 h) — the 1986 event
# peaks at 02:00 on 1 Feb, so its window starts on 31 Jan and the design
# names it "1986-01-31".
SEVERE_TRAIN_DATES = ["2008-12-01", "2013-02-11"]   # NOT in tune/test; sampler may draw them
SEVERE_TUNE_DATES = ["1986-01-31"]
SEVERE_TEST_DATES = ["1992-12-08", "2022-11-22", "2023-10-30"]

EXPECTED_PER_SET = {
    "tune": {"low": 5, "medium": 5, "high": 5, "severe": len(SEVERE_TUNE_DATES)},
    "test": {"low": 5, "medium": 5, "high": 5, "severe": len(SEVERE_TEST_DATES)},
}

CSV_COLUMNS = ["start_iso", "peak_cm", "bin", "event_peak_iso"]
TS_FMT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help="Path to water_level_hourly.csv")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="Output directory for tune.csv, test.csv, split_metadata.json")
    ap.add_argument("--refresh", action="store_true",
                    help="Overwrite existing outputs")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out)
    out_tune = out_dir / "tune.csv"
    out_test = out_dir / "test.csv"
    out_meta = out_dir / "split_metadata.json"

    if not src.exists():
        print(f"[FAIL] source not found: {src}")
        print("       Run `python scripts/ingest_lido_hazards.py` first.")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    if out_tune.exists() and out_test.exists() and not args.refresh:
        print(f"[skip] {out_tune} and {out_test} exist (use --refresh to overwrite)")
        return 0

    print(f"src  : {src}")
    print(f"out  : {out_dir}")
    print(f"seed : {SEED}  window: {WINDOW_HOURS} h gap-free ({EPISODE_HOURS} h episode + "
          f"{FORECAST_HORIZON_HOURS} h forecast)  peak at hour {PEAK_OFFSET_HOURS}  "
          f"event gap: {EVENT_GAP_HOURS} h  min separation: {MIN_SEP_HOURS} h")
    print()

    tune, test, meta = build_split(src)

    tune.to_csv(out_tune, index=False, lineterminator="\n")
    test.to_csv(out_test, index=False, lineterminator="\n")
    meta["generated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta["source_csv"] = (src.relative_to(REPO_ROOT).as_posix()
                          if src.is_relative_to(REPO_ROOT) else src.as_posix())
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    _print_table("TUNE", tune)
    _print_table("TEST", test)
    print("severe events left to TRAIN:",
          [f"{e['event_peak_iso']} ({e['peak_cm']:.0f} cm)" for e in meta["severe_train_events"]])
    print("events per bin (archive):", meta["n_events_per_bin"])
    print("eligible after severe-proximity exclusion:", meta["n_events_eligible"])
    print("excluded by severe proximity:", meta["n_events_excluded_near_severe"])
    print(f"[ok] wrote {len(tune)} windows -> {out_tune}")
    print(f"[ok] wrote {len(test)} windows -> {out_test}")
    print(f"[ok] wrote metadata     -> {out_meta}")
    return 0


def _print_table(name: str, df: pd.DataFrame) -> None:
    print(f"{name} ({len(df)} windows)")
    print(f"  {'start_iso':19s}  {'peak_cm':>7s}  {'bin':7s}  event_peak_iso")
    for r in df.itertuples(index=False):
        print(f"  {r.start_iso:19s}  {r.peak_cm:7.1f}  {r.bin:7s}  {r.event_peak_iso}")
    print()


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def build_split(src: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (tune, test, metadata). Pure function of the source file."""
    levels, timestamps = _load_dense(src)
    n = len(levels)

    valid_starts = _valid_window_starts(levels, WINDOW_HOURS)
    valid_set = {int(s) for s in valid_starts}
    rolling_max = pd.Series(levels).rolling(WINDOW_HOURS).max().values
    window_peak = rolling_max[valid_starts + (WINDOW_HOURS - 1)]

    # --- storm events per threshold, assigned to the highest bin reached ---
    events: dict[str, list[dict]] = {}
    n_events_raw: dict[str, int] = {}
    for bin_name, thr in EVENT_THRESHOLDS.items():
        runs = _events_above(levels, thr, EVENT_GAP_HOURS)
        n_events_raw[bin_name] = len(runs)
        lo, hi = BIN_EDGES[bin_name]
        kept = []
        for (s, e, p, pk) in runs:
            if not (lo <= pk < hi):
                continue   # reaches a higher bin; it is that bin's event
            start = _window_start_for_peak(p, valid_starts, valid_set, n)
            kept.append({
                "run_start": s, "run_end": e, "peak_pos": p, "peak_cm": float(pk),
                "start": start,
            })
        events[bin_name] = kept

    severe = events["severe"]
    severe_by_date = _severe_lookup(severe, timestamps)
    all_fixed = SEVERE_TRAIN_DATES + SEVERE_TUNE_DATES + SEVERE_TEST_DATES
    for d in all_fixed:
        if d not in severe_by_date:
            raise RuntimeError(
                f"Severe event with peak or window start on {d} not found in archive; "
                f"available severe events (peak dates): "
                f"{sorted({timestamps[ev['peak_pos']].strftime('%Y-%m-%d') for ev in severe})}"
            )
    assigned = {id(severe_by_date[d]) for d in all_fixed}
    if len(assigned) != len(all_fixed):
        raise RuntimeError(f"Severe date labels map onto the same event: {all_fixed}")
    if len(severe) != len(all_fixed):
        raise RuntimeError(
            f"Archive has {len(severe)} severe events but the fixed assignment "
            f"names {len(all_fixed)} (train {SEVERE_TRAIN_DATES}, tune {SEVERE_TUNE_DATES}, "
            f"test {SEVERE_TEST_DATES})"
        )

    rng = np.random.default_rng(SEED)
    tune_rows: list[dict] = []
    test_rows: list[dict] = []
    n_excluded_near_severe: dict[str, int] = {}
    n_eligible: dict[str, int] = {}

    # --- severe: fixed ---
    for d in SEVERE_TUNE_DATES:
        tune_rows.append(_row(severe_by_date[d], "severe", levels, timestamps))
    for d in SEVERE_TEST_DATES:
        test_rows.append(_row(severe_by_date[d], "severe", levels, timestamps))
    severe_train_events = []
    for d in SEVERE_TRAIN_DATES:
        r = _row(severe_by_date[d], "severe", levels, timestamps)
        severe_train_events.append({
            "label": d,
            "event_peak_iso": r["event_peak_iso"],
            "peak_cm": r["peak_cm"],
            "window_start_iso_if_replayed": r["start_iso"],
            "run_start_iso": timestamps[severe_by_date[d]["run_start"]].strftime(TS_FMT),
            "run_end_iso": timestamps[severe_by_date[d]["run_end"]].strftime(TS_FMT),
        })

    # --- high / medium: seeded event sample, clear of every severe event ---
    for bin_name in ("high", "medium"):
        cands = [ev for ev in events[bin_name] if _clear_of_severe(ev, severe)]
        n_excluded_near_severe[bin_name] = len(events[bin_name]) - len(cands)
        n_eligible[bin_name] = len(cands)
        k = N_SAMPLED[bin_name]
        if len(cands) < 2 * k:
            raise RuntimeError(
                f"Bin '{bin_name}': only {len(cands)} eligible events, need {2 * k}"
            )
        cands.sort(key=lambda ev: ev["peak_pos"])          # stable order before draw
        pick = rng.choice(len(cands), size=2 * k, replace=False)
        for j in pick[:k]:
            tune_rows.append(_row(cands[int(j)], bin_name, levels, timestamps))
        for j in pick[k:]:
            test_rows.append(_row(cands[int(j)], bin_name, levels, timestamps))

    # --- low: uniform window starts, >= 72 h from everything already chosen ---
    low_starts = valid_starts[window_peak < BIN_EDGES["low"][1]]
    n_eligible["low"] = len(low_starts)
    chosen_starts = [r["_start"] for r in tune_rows + test_rows]
    k = N_SAMPLED["low"]
    accepted: list[int] = []
    n_rejected = 0
    max_tries = 100_000
    for _ in range(max_tries):
        if len(accepted) == 2 * k:
            break
        s = int(rng.choice(low_starts))
        if all(abs(s - c) >= MIN_SEP_HOURS for c in chosen_starts):
            accepted.append(s)
            chosen_starts.append(s)
        else:
            n_rejected += 1
    if len(accepted) < 2 * k:
        raise RuntimeError(f"Could not place {2 * k} low windows in {max_tries} tries")
    for s in accepted[:k]:
        tune_rows.append(_low_row(s, levels, timestamps))
    for s in accepted[k:]:
        test_rows.append(_low_row(s, levels, timestamps))

    tune = _frame(tune_rows)
    test = _frame(test_rows)
    _check(tune, test, levels, timestamps)

    meta = {
        "seed": SEED,
        "window_hours": WINDOW_HOURS,
        "episode_hours": EPISODE_HOURS,
        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
        "scored_transitions": EPISODE_HOURS - 1,
        "peak_offset_hours": PEAK_OFFSET_HOURS,
        "event_gap_hours": EVENT_GAP_HOURS,
        "min_separation_hours": MIN_SEP_HOURS,
        "bin_edges_cm": {
            b: [None if lo == -np.inf else lo, None if hi == np.inf else hi]
            for b, (lo, hi) in BIN_EDGES.items()
        },
        "definitions": {
            "window": (f"{WINDOW_HOURS} gap-free hourly levels from start_iso = hazards.T: a "
                       f"{EPISODE_HOURS}-h episode window (hour 0 = initial state, hours 1..{EPISODE_HOURS - 1} = "
                       f"{EPISODE_HOURS - 1} scored transitions) + a {FORECAST_HORIZON_HOURS}-h forecast horizon "
                       f"exposed to the policy as lookahead features, never scored"),
            "event": (f"contiguous run of hours >= bin threshold, runs merged when the gap "
                      f"between them is <= {EVENT_GAP_HOURS} h; event assigned to the highest "
                      f"bin its peak reaches"),
            "window_start": (f"event peak hour - {PEAK_OFFSET_HOURS} h (peak at hour "
                             f"{PEAK_OFFSET_HOURS}); nearest gap-free start if that window has gaps"),
            "high_medium_eligibility": (f"event window ({WINDOW_HOURS} h) keeps >= {MIN_SEP_HOURS} h "
                                        f"clear of every severe event run"),
            "low": (f"uniform over gap-free {WINDOW_HOURS} h windows whose {WINDOW_HOURS}-h maximum is < "
                    f"{BIN_EDGES['low'][1]:.0f} cm and >= {MIN_SEP_HOURS} h from every other "
                    f"chosen window (both sets)"),
            "severe": ("fixed assignment by event date (peak date or window-start date): "
                       "2 events to TRAIN (not in either CSV), 1 to tune, 3 to test"),
            "peak_cm": (f"max level over the {WINDOW_HOURS}-h window (ZMPS cm); for event bins "
                        f"this is the event peak at hour {PEAK_OFFSET_HOURS}"),
            "event_peak_iso": "timestamp of the event peak (window argmax for low)",
        },
        "severe_assignment": {
            "train": SEVERE_TRAIN_DATES, "tune": SEVERE_TUNE_DATES, "test": SEVERE_TEST_DATES,
        },
        "severe_train_events": severe_train_events,
        "n_events_raw_per_threshold": {b: int(v) for b, v in n_events_raw.items()},
        "n_events_per_bin": {b: len(events[b]) for b in ("severe", "high", "medium")},
        "n_events_excluded_near_severe": n_excluded_near_severe,
        "n_events_eligible": n_eligible,
        "n_low_draws_rejected": n_rejected,
        "n_valid_windows_total": len(valid_starts),
        "n_per_bin_per_set": {
            "tune": {b: int((tune["bin"] == b).sum()) for b in BIN_ORDER},
            "test": {b: int((test["bin"] == b).sum()) for b in BIN_ORDER},
        },
        "n_windows_per_set": {"tune": int(len(tune)), "test": int(len(test))},
        "archive": {
            "first_timestamp": timestamps[0].strftime(TS_FMT),
            "last_timestamp": timestamps[-1].strftime(TS_FMT),
            "n_hourly_rows": int(n),
            "n_nan_hours": int(np.isnan(levels).sum()),
            "level_cm_range": [float(np.nanmin(levels)), float(np.nanmax(levels))],
        },
        "datum": "ZMPS (Zero Mareografico Punta della Salute)",
        "time": "ora_solare (UTC+1, no DST). Timestamps naive.",
    }
    return tune, test, meta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_dense(src: Path) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Hourly levels on a dense grid (gaps -> NaN), mirroring hazards/real.py."""
    wl = pd.read_csv(src, parse_dates=["timestamp_solar"])
    wl = wl.set_index("timestamp_solar").sort_index()
    full = pd.date_range(wl.index.min().floor("h"), wl.index.max().ceil("h"), freq="h")
    wl = wl.reindex(full)
    return wl["level_cm"].values.astype(float), wl.index


def _valid_window_starts(levels: np.ndarray, T: int) -> np.ndarray:
    counts = pd.Series(levels).rolling(T).count().values
    starts = np.where(counts >= T)[0] - (T - 1)
    return starts[starts >= 0]


def _events_above(levels: np.ndarray, thr: float, gap_h: int) -> list[tuple[int, int, int, float]]:
    """(run_start, run_end, peak_pos, peak_cm) for runs of hours >= thr,
    merged when consecutive runs are <= gap_h apart. NaN hours never qualify."""
    idx = np.where(levels >= thr)[0]
    if len(idx) == 0:
        return []
    groups: list[tuple[int, int]] = []
    s = e = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - e <= gap_h:
            e = i
        else:
            groups.append((s, e))
            s = e = i
    groups.append((s, e))
    out = []
    for s, e in groups:
        seg = levels[s:e + 1]
        p = s + int(np.nanargmax(seg))       # first occurrence on ties
        out.append((s, e, p, float(levels[p])))
    return out


def _window_start_for_peak(peak_pos: int, valid_starts: np.ndarray,
                           valid_set: set[int], n: int) -> int:
    want = int(np.clip(peak_pos - PEAK_OFFSET_HOURS, 0, n - WINDOW_HOURS))
    if want in valid_set:
        return want
    # Nearest gap-free start (ties -> earlier).
    j = int(np.searchsorted(valid_starts, want))
    cands = [int(valid_starts[k]) for k in (j - 1, j) if 0 <= k < len(valid_starts)]
    return min(cands, key=lambda s: (abs(s - want), s))


def _severe_lookup(severe: list[dict], timestamps: pd.DatetimeIndex) -> dict[str, dict]:
    """Map 'YYYY-MM-DD' -> severe event, keyed by BOTH the peak date and the
    window-start date (peak - PEAK_OFFSET_HOURS). Raises if two events would
    claim the same label."""
    out: dict[str, dict] = {}
    for ev in severe:
        for pos in (ev["peak_pos"], ev["start"]):
            d = timestamps[pos].strftime("%Y-%m-%d")
            if d in out and out[d] is not ev:
                raise RuntimeError(f"Severe date label {d} is ambiguous between two events")
            out[d] = ev
    return out


def _clear_of_severe(ev: dict, severe: list[dict]) -> bool:
    """True if the event's window keeps >= MIN_SEP_HOURS clear of every severe run."""
    w0 = ev["start"]
    w1 = ev["start"] + WINDOW_HOURS - 1
    for sv in severe:
        gap = max(sv["run_start"] - w1, w0 - sv["run_end"])
        if gap < MIN_SEP_HOURS:
            return False
    return True


def _row(ev: dict, bin_name: str, levels: np.ndarray, timestamps: pd.DatetimeIndex) -> dict:
    s = int(ev["start"])
    wpeak = float(np.max(levels[s:s + WINDOW_HOURS]))
    return {
        "start_iso": timestamps[s].strftime(TS_FMT),
        "peak_cm": round(wpeak, 2),
        "bin": bin_name,
        "event_peak_iso": timestamps[ev["peak_pos"]].strftime(TS_FMT),
        "_start": s,
    }


def _low_row(s: int, levels: np.ndarray, timestamps: pd.DatetimeIndex) -> dict:
    seg = levels[s:s + WINDOW_HOURS]
    p = s + int(np.argmax(seg))
    return {
        "start_iso": timestamps[s].strftime(TS_FMT),
        "peak_cm": round(float(seg.max()), 2),
        "bin": "low",
        "event_peak_iso": timestamps[p].strftime(TS_FMT),
        "_start": s,
    }


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["_bin_rank"] = df["bin"].map({b: i for i, b in enumerate(BIN_ORDER)})
    df = df.sort_values(["_bin_rank", "_start"]).reset_index(drop=True)
    return df[CSV_COLUMNS]


def _check(tune: pd.DataFrame, test: pd.DataFrame,
           levels: np.ndarray, timestamps: pd.DatetimeIndex) -> None:
    pos_of = {ts: i for i, ts in enumerate(timestamps.strftime(TS_FMT))}
    for name, df in (("tune", tune), ("test", test)):
        counts = df["bin"].value_counts().to_dict()
        expected = EXPECTED_PER_SET[name]
        assert counts == expected, f"{name} bin counts {counts} != {expected}"
        for r in df.itertuples(index=False):
            lo, hi = BIN_EDGES[r.bin]
            assert lo <= r.peak_cm < hi, f"{name}: {r.start_iso} peak {r.peak_cm} not in bin {r.bin}"
            s = pos_of[r.start_iso]
            seg = levels[s:s + WINDOW_HOURS]
            assert len(seg) == WINDOW_HOURS and not np.isnan(seg).any(), (
                f"{name}: {r.start_iso} is not gap-free for {WINDOW_HOURS} h"
            )
    overlap = set(tune["event_peak_iso"]) & set(test["event_peak_iso"])
    assert not overlap, f"tune/test share events: {sorted(overlap)}"
    starts = pd.to_datetime(pd.concat([tune["start_iso"], test["start_iso"]]))
    hrs = (starts.values.astype("datetime64[h]").astype(np.int64))
    d = np.abs(hrs[:, None] - hrs[None, :])
    np.fill_diagonal(d, MIN_SEP_HOURS)
    assert d.min() >= MIN_SEP_HOURS, (
        f"window pair closer than {MIN_SEP_HOURS} h: min separation {d.min()} h"
    )


if __name__ == "__main__":
    raise SystemExit(main())
