"""Tests for the reward-v2 TUNE/TEST split (scripts/build_split.py, design §4 + §8)
and the `mixture` hazard sampler (hazards/real.py, design §1).

Split contract (wave 2):
  - tune = 16 windows: low 5 / medium 5 / high 5 / severe 1
  - test = 18 windows: low 5 / medium 5 / high 5 / severe 3
  - severe = fixed assignment by event date; 2 severe events (2008-12-01,
    2013-02-11) stay with TRAINING: absent from both CSVs, recorded in
    split_metadata.json under `severe_train_events`
  - every window is gap-free for 37 h from start_iso (25-h episode + 12-h
    forecast horizon = hazards.T), event peak at hour 10
  - sets disjoint by storm event (event_peak_iso)
  - every pair of windows across BOTH sets >= 72 h apart
  - byte-identical CSVs on re-run (frozen eval set)
Sampler contract (lido_real.yaml, mode=mixture):
  - exclusion buffer is 72 h; never draws within +/- 72 h of any tune/test window
  - oversamples surges: >= 30% of draws have peak >= mixture.min_peak_cm
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gnn_drl_ews.config import load_config
from gnn_drl_ews.hazards.real import generate_real_hazard

SPLIT_SCRIPT = REPO_ROOT / "scripts" / "build_split.py"
EVAL_DIR = REPO_ROOT / "data" / "eval"
TUNE_CSV = EVAL_DIR / "tune.csv"
TEST_CSV = EVAL_DIR / "test.csv"
SPLIT_META = EVAL_DIR / "split_metadata.json"
ARCHIVE_CSV = REPO_ROOT / "data" / "cache" / "lido" / "hazards" / "water_level_hourly.csv"

CSV_COLUMNS = ["start_iso", "peak_cm", "bin", "event_peak_iso"]
EXPECTED_BINS = {
    "tune": {"low": 5, "medium": 5, "high": 5, "severe": 1},
    "test": {"low": 5, "medium": 5, "high": 5, "severe": 3},
}
EXPECTED_SIZES = {"tune": 16, "test": 18}
# Event PEAK dates. The 1986 event peaks 1986-02-01 02:00 (window starts 31 Jan;
# the design labels it "1986-01-31").
SEVERE_TUNE_PEAK_DATES = {"1986-02-01"}
SEVERE_TEST_PEAK_DATES = {"1992-12-08", "2022-11-22", "2023-10-30"}
SEVERE_TRAIN_PEAK_DATES = {"2008-12-01", "2013-02-11"}
WINDOW_HOURS = 37
EPISODE_HOURS = 25
FORECAST_HORIZON_HOURS = 12
MIN_SEP_HOURS = 72
BUFFER_HOURS = 72


# ---------------------------------------------------------------------------
# Builder (run twice into a tmp dir; module-scoped so it costs ~2 runs total)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("split")
    cmd = [sys.executable, str(SPLIT_SCRIPT), "--out", str(out), "--refresh"]
    r1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r1.returncode == 0, f"first run failed:\n{r1.stdout}\n{r1.stderr}"
    bytes1 = ((out / "tune.csv").read_bytes(), (out / "test.csv").read_bytes())
    r2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r2.returncode == 0, f"second run failed:\n{r2.stdout}\n{r2.stderr}"
    bytes2 = ((out / "tune.csv").read_bytes(), (out / "test.csv").read_bytes())
    return out, bytes1, bytes2


@pytest.fixture(scope="module")
def archive_levels() -> pd.Series:
    """Dense hourly archive (gaps -> NaN), indexed by naive timestamp."""
    wl = pd.read_csv(ARCHIVE_CSV, parse_dates=["timestamp_solar"])
    wl = wl.set_index("timestamp_solar").sort_index()
    full = pd.date_range(wl.index.min().floor("h"), wl.index.max().ceil("h"), freq="h")
    return wl["level_cm"].reindex(full).astype(float)


def _sets(out: Path) -> dict[str, pd.DataFrame]:
    return {"tune": pd.read_csv(out / "tune.csv"), "test": pd.read_csv(out / "test.csv")}


def _peak_dates(df: pd.DataFrame) -> set[str]:
    return set(pd.to_datetime(df.loc[df["bin"] == "severe", "event_peak_iso"]).dt.strftime("%Y-%m-%d"))


def test_split_sizes_columns_and_bins(built):
    out, _, _ = built
    for name, df in _sets(out).items():
        assert list(df.columns) == CSV_COLUMNS
        assert len(df) == EXPECTED_SIZES[name], f"{name}: {len(df)} windows"
        assert df["bin"].value_counts().to_dict() == EXPECTED_BINS[name]


def test_split_peaks_match_bins(built):
    out, _, _ = built
    edges = {"low": (-np.inf, 110), "medium": (110, 130), "high": (130, 150), "severe": (150, np.inf)}
    for df in _sets(out).values():
        for r in df.itertuples(index=False):
            lo, hi = edges[r.bin]
            assert lo <= r.peak_cm < hi, f"{r.start_iso}: peak {r.peak_cm} not in {r.bin}"


def test_split_severe_fixed_assignment(built):
    out, _, _ = built
    sets = _sets(out)
    assert _peak_dates(sets["tune"]) == SEVERE_TUNE_PEAK_DATES
    assert _peak_dates(sets["test"]) == SEVERE_TEST_PEAK_DATES
    # The design labels the tune severe window by its START date (31 Jan 1986).
    tune_sev = sets["tune"][sets["tune"]["bin"] == "severe"].iloc[0]
    assert tune_sev["start_iso"].startswith("1986-01-31")


def test_split_severe_train_events_absent_from_both_sets(built):
    """2008-12-01 and 2013-02-11 are TRAIN severe events: not in tune/test,
    and no tune/test window sits within the 72-h exclusion of their peak
    (so they stay drawable by the training sampler)."""
    out, _, _ = built
    sets = _sets(out)
    for df in sets.values():
        assert not (_peak_dates(df) & SEVERE_TRAIN_PEAK_DATES)
    meta = json.loads((out / "split_metadata.json").read_text(encoding="utf-8"))
    train_events = meta["severe_train_events"]
    assert {e["event_peak_iso"][:10] for e in train_events} == SEVERE_TRAIN_PEAK_DATES
    for e in train_events:
        assert e["peak_cm"] >= 150.0
        peak = pd.Timestamp(e["event_peak_iso"])
        for df in sets.values():
            for s in pd.to_datetime(df["start_iso"]):
                assert abs((s - peak).total_seconds()) / 3600 > BUFFER_HOURS, (
                    f"window {s} is within {BUFFER_HOURS} h of train severe event {peak}"
                )


def test_split_peak_sits_at_hour_10_for_event_bins(built):
    out, _, _ = built
    for df in _sets(out).values():
        ev = df[df["bin"] != "low"]
        lead = (pd.to_datetime(ev["event_peak_iso"]) - pd.to_datetime(ev["start_iso"])).dt.total_seconds() / 3600
        # 10 h lead unless the window had to shift to dodge a gap; always inside the scored episode.
        assert ((lead >= 0) & (lead <= EPISODE_HOURS - 1)).all()
        assert (lead == 10).mean() >= 0.9, f"peaks not at hour 10: {ev[lead != 10]}"


def test_split_windows_are_gap_free_for_37h(built, archive_levels):
    """Every window must have 37 consecutive non-NaN hourly levels from
    start_iso (25-h episode + 12-h forecast horizon = hazards.T), and the
    CSV peak_cm must be the max over those 37 h."""
    out, _, _ = built
    for name, df in _sets(out).items():
        for r in df.itertuples(index=False):
            start = pd.Timestamp(r.start_iso)
            seg = archive_levels.loc[start: start + pd.Timedelta(hours=WINDOW_HOURS - 1)]
            assert len(seg) == WINDOW_HOURS, f"{name} {r.start_iso}: only {len(seg)} hours in archive"
            assert not seg.isna().any(), f"{name} {r.start_iso}: gap inside the {WINDOW_HOURS}-h window"
            assert float(seg.max()) == pytest.approx(r.peak_cm), f"{name} {r.start_iso}: peak_cm mismatch"
            # The scored 25-h episode holds the event peak for event bins.
            if r.bin != "low":
                ep = seg.iloc[:EPISODE_HOURS]
                assert float(ep.max()) == pytest.approx(r.peak_cm)


def test_split_disjoint_by_event(built):
    out, _, _ = built
    sets = _sets(out)
    assert not (set(sets["tune"]["event_peak_iso"]) & set(sets["test"]["event_peak_iso"]))
    assert not (set(sets["tune"]["start_iso"]) & set(sets["test"]["start_iso"]))


def test_split_pairwise_separation_72h(built):
    out, _, _ = built
    sets = _sets(out)
    starts = pd.to_datetime(pd.concat([sets["tune"]["start_iso"], sets["test"]["start_iso"]])).values
    hrs = starts.astype("datetime64[h]").astype(np.int64)
    d = np.abs(hrs[:, None] - hrs[None, :])
    np.fill_diagonal(d, MIN_SEP_HOURS)
    assert d.min() >= MIN_SEP_HOURS, f"closest pair is {d.min()} h apart"
    # 72 h apart with 37-h windows: the windows themselves never overlap.
    assert MIN_SEP_HOURS > WINDOW_HOURS


def test_split_byte_identical_on_rerun(built):
    _, b1, b2 = built
    assert b1 == b2, "build_split.py is not byte-deterministic"


def test_split_metadata(built):
    out, _, _ = built
    meta = json.loads((out / "split_metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["window_hours"] == WINDOW_HOURS
    assert meta["episode_hours"] == EPISODE_HOURS
    assert meta["forecast_horizon_hours"] == FORECAST_HORIZON_HOURS
    assert meta["scored_transitions"] == 24
    assert meta["peak_offset_hours"] == 10
    assert meta["event_gap_hours"] == 72
    assert meta["min_separation_hours"] == 72
    assert meta["n_events_per_bin"]["severe"] == 6
    assert meta["n_events_per_bin"]["high"] >= 10
    assert meta["n_events_per_bin"]["medium"] >= 10
    assert meta["n_per_bin_per_set"] == EXPECTED_BINS
    assert meta["n_windows_per_set"] == EXPECTED_SIZES
    assert meta["severe_assignment"] == {
        "train": ["2008-12-01", "2013-02-11"],
        "tune": ["1986-01-31"],
        "test": sorted(SEVERE_TEST_PEAK_DATES),
    }
    assert len(meta["severe_train_events"]) == 2
    assert "37" in meta["definitions"]["window"] and "12" in meta["definitions"]["window"]


def test_committed_split_matches_builder(built):
    """data/eval/tune.csv + test.csv (what lido_real.yaml excludes and the
    eval harness reads) must be exactly what the builder produces today."""
    _, b1, _ = built
    assert TUNE_CSV.exists() and TEST_CSV.exists(), "run scripts/build_split.py"
    assert TUNE_CSV.read_bytes() == b1[0], "data/eval/tune.csv is stale; re-run build_split.py --refresh"
    assert TEST_CSV.read_bytes() == b1[1], "data/eval/test.csv is stale; re-run build_split.py --refresh"
    meta = json.loads(SPLIT_META.read_text(encoding="utf-8"))
    assert meta["window_hours"] == WINDOW_HOURS
    assert {e["event_peak_iso"][:10] for e in meta["severe_train_events"]} == SEVERE_TRAIN_PEAK_DATES


# ---------------------------------------------------------------------------
# Mixture sampler on lido_real
# ---------------------------------------------------------------------------

def test_lido_real_exclusion_buffer_is_72h():
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    exc = cfg["hazards"]["holdout_exclusions"]
    assert int(exc["buffer_hours"]) == BUFFER_HOURS


def test_mixture_sampler_excludes_split_and_oversamples_surges():
    cfg = load_config(REPO_ROOT / "configs" / "lido_real.yaml")
    assert cfg["hazards"]["mode"] == "mixture"
    exc = cfg["hazards"]["holdout_exclusions"]
    csvs = exc["csv"]
    assert isinstance(csvs, list) and len(csvs) == 2, "lido_real must exclude both tune.csv and test.csv"
    assert {Path(c).name for c in csvs} == {"tune.csv", "test.csv"}
    buffer_h = int(exc.get("buffer_hours", 48))
    assert buffer_h == BUFFER_HOURS
    p_sev = float(cfg["hazards"]["mixture"]["p_severity"])
    min_peak = float(cfg["hazards"]["mixture"]["min_peak_cm"])
    assert p_sev == 0.5
    assert min_peak >= 100.0
    T = int(cfg["hazards"]["T"])

    forbidden = []
    for c in csvs:
        forbidden.extend(pd.to_datetime(pd.read_csv(REPO_ROOT / c)["start_iso"]))
    for ev in exc.get("named_events", []):
        forbidden.append(pd.Timestamp(ev))
    assert len(forbidden) >= EXPECTED_SIZES["tune"] + EXPECTED_SIZES["test"]

    n_draws = 40
    violations = 0
    n_severe = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(n_draws):
            cfg["seed"] = s
            out = generate_real_hazard(cfg, T=T)
            start = pd.Timestamp(out["_meta"]["window_start"])
            assert out["tide"].shape == (T,) and not np.isnan(out["tide"]).any()
            if out["_meta"]["peak_cm"] >= min_peak:
                n_severe += 1
            if any(abs((start - f).total_seconds()) <= buffer_h * 3600 for f in forbidden):
                violations += 1
    assert violations == 0, f"{violations}/{n_draws} mixture draws fell inside the +/-{buffer_h} h exclusion zone"
    assert n_severe / n_draws >= 0.30, (
        f"only {n_severe}/{n_draws} mixture draws peak >= {min_peak} cm (expected ~{p_sev:.0%})"
    )
