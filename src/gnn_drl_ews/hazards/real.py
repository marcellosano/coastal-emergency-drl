"""Real hazard sampling from the ISPRA Diga Sud Lido cache (open-sea tide
gauge on the south breakwater of Bocca di Porto del Lido, Adriatic side;
distinct from the Faro Rocchetta lagoon-side station — see
scripts/ingest_lido_hazards.py for provenance, BLOCKED.md [B3] for the
sensor-vs-inlet rationale).

Reads the unified hourly series produced by `scripts/ingest_lido_hazards.py`
and returns T-hour windows in the same shape as `hazards.synthetic`:

    {"tide": np.ndarray[T] in cm above ZMPS,
     "wind_wave": np.ndarray[T] in m/s}     (optional)

Sampling modes (config['hazards']['mode']):
    uniform        — pick a random T-hour window with no gaps in water level.
    named_event    — start window at config['hazards']['named_event'] (ISO date).
    severity       — pick uniformly from windows whose peak level >= min_peak_cm.
    mixture        — w.p. hazards.mixture.p_severity a severity draw (peak >=
                     hazards.mixture.min_peak_cm), else a uniform draw. The
                     reward-v2 training default: uniform alone yields
                     P(peak >= 110 cm) ~ 1.7% per episode.

uniform / severity / mixture all honour `hazards.holdout_exclusions`
(csv: one path or a list of paths with a `start_iso` column; named_events;
buffer_hours); named_event bypasses it.

Wind: if a chosen window predates 2012 (no wind data), wind is filled with
the archive-mean wind speed and a one-shot warning is issued.

The cache is loaded lazily and memoised at module level — repeated env
resets only pay disk I/O once per process.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level cache (loaded on first call).
# ---------------------------------------------------------------------------

_LOADED: dict[str, pd.DataFrame] = {}
_WIND_FALLBACK: float | None = None
_VALID_STARTS: dict[str, np.ndarray] = {}   # cache_dir::T -> array of valid window-start positions
_WINDOW_PEAKS: dict[str, np.ndarray] = {}   # cache_dir::T -> rolling T-hour max (per end position)
_EXCLUDED_POSITIONS: dict[str, set[int]] = {}  # exclusion-config key -> set of excluded hour positions

# Repo root (…/gnn_drl_ews) — fallback base for cwd-relative exclusion CSVs
# when the process is not started from the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def generate_real_hazard(config: dict, T: int) -> dict[str, np.ndarray]:
    cache_dir = Path(config["hazards"].get("cache_dir") or
                     "data/cache/lido/hazards")
    mode = config["hazards"].get("mode", "uniform")
    seed = int(config.get("seed", 0))
    include_wind = bool(config["hazards"].get("include_wind", True))

    wl, wd = _load(cache_dir)
    valid_starts = _valid_window_starts(wl, T, str(cache_dir))

    # Holdout exclusion: training samplers (uniform, severity, mixture) skip
    # windows near any timestamp listed in config.hazards.holdout_exclusions
    # (the tune/test split CSVs + the §6 named event), so evaluation windows
    # are never seen during training. `named_event` mode bypasses (it is the
    # explicit way to ask for a specific window — e.g. the 22 Nov 2022 surge
    # for the paper figure, or the eval harness replaying a split window).
    if mode in ("uniform", "severity", "mixture"):
        valid_starts = _filter_excluded_windows(valid_starts, wl, config["hazards"])
        if len(valid_starts) == 0:
            raise RuntimeError(f"No gap-free {T}h windows in cache {cache_dir} "
                               "after holdout exclusion")

    if mode == "named_event":
        start_iso = config["hazards"].get("named_event")
        if not start_iso:
            raise ValueError("hazards.mode='named_event' requires hazards.named_event (ISO date)")
        start_idx = _locate_named(wl, start_iso)
    elif mode == "severity":
        min_peak = float(config["hazards"].get("min_peak_cm", 100.0))
        start_idx = _pick_severity(wl, valid_starts, T, min_peak,
                                   np.random.default_rng(seed), str(cache_dir))
    elif mode == "mixture":
        mix_cfg = config["hazards"].get("mixture") or {}
        p_severity = float(mix_cfg.get("p_severity", 0.5))
        min_peak = float(mix_cfg.get("min_peak_cm",
                                     config["hazards"].get("min_peak_cm", 100.0)))
        # One generator per call: the branch coin and the window choice share
        # the stream, so consecutive seeds give independent draws in both
        # branches (a fresh rng(seed) inside the picker would re-use the
        # same stream position as the coin).
        rng = np.random.default_rng(seed)
        if rng.random() < p_severity:
            start_idx = _pick_severity(wl, valid_starts, T, min_peak, rng, str(cache_dir))
        else:
            start_idx = int(rng.choice(valid_starts))
    elif mode == "uniform":
        rng = np.random.default_rng(seed)
        start_idx = int(rng.choice(valid_starts))
    else:
        raise ValueError(
            f"Unknown hazards.mode {mode!r}; expected uniform | severity | mixture | named_event"
        )

    return _build_window(wl, wd, start_idx, T, include_wind)


# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------

def _load(cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = str(cache_dir.resolve())
    if key in _LOADED:
        return _LOADED[key], _LOADED[key + ":wind"]
    wl_path = cache_dir / "water_level_hourly.csv"
    wd_path = cache_dir / "wind_hourly.csv"
    if not wl_path.exists():
        raise FileNotFoundError(
            f"Real-hazard cache not found at {wl_path}. "
            f"Run `python scripts/ingest_lido_hazards.py` first."
        )
    wl = pd.read_csv(wl_path, parse_dates=["timestamp_solar"])
    wl = wl.set_index("timestamp_solar").sort_index()
    # Re-index to a dense hourly grid; gaps become NaN so the window picker
    # can avoid them.
    full = pd.date_range(wl.index.min().floor("h"), wl.index.max().ceil("h"), freq="h")
    wl = wl.reindex(full)

    wd = pd.DataFrame(columns=["wind_speed_ms"])
    if wd_path.exists():
        wd = pd.read_csv(wd_path, parse_dates=["timestamp_solar"])
        wd = wd.set_index("timestamp_solar").sort_index()
        wd = wd.reindex(full)

    global _WIND_FALLBACK
    if _WIND_FALLBACK is None and "wind_speed_ms" in wd.columns:
        _WIND_FALLBACK = float(np.nanmean(wd["wind_speed_ms"].values))

    _LOADED[key] = wl
    _LOADED[key + ":wind"] = wd
    return wl, wd


def _valid_window_starts(wl: pd.DataFrame, T: int, cache_key: str) -> np.ndarray:
    """Hour positions where wl[start:start+T] has no NaN."""
    key = f"{cache_key}::T={T}"
    if key in _VALID_STARTS:
        return _VALID_STARTS[key]
    levels = wl["level_cm"].values
    # Rolling NaN check — `pd.Series.rolling(T).count()` counts non-NaN.
    valid = pd.Series(levels).rolling(T).count().values >= T
    starts = np.where(valid)[0] - (T - 1)
    starts = starts[starts >= 0]
    _VALID_STARTS[key] = starts
    return starts


def _filter_excluded_windows(
    valid_starts: np.ndarray,
    wl: pd.DataFrame,
    hazards_cfg: dict,
) -> np.ndarray:
    """Drop window starts within +/- buffer hours of any excluded timestamp.

    Reads `hazards.holdout_exclusions` from config:
        csv:           ONE path or a LIST of paths (cwd-relative, falling back
                       to repo-root-relative) to CSVs with a `start_iso` column;
                       every start in every listed CSV is excluded
        named_events:  list of ISO timestamps
        buffer_hours:  +/- buffer applied to each excluded timestamp (default 48)

    Returns a (possibly shorter) array. If no exclusions configured, returns
    the input unchanged.
    """
    exc_cfg = hazards_cfg.get("holdout_exclusions")
    if not exc_cfg:
        return valid_starts

    # Cache excluded-position set per (resolved csv list + named events +
    # buffer + cache-shape) so repeated env resets don't re-read the CSVs or
    # recompute the buffer math.
    cache_key = _exclusion_cache_key(exc_cfg, len(wl))
    if cache_key not in _EXCLUDED_POSITIONS:
        _EXCLUDED_POSITIONS[cache_key] = _build_excluded_positions(exc_cfg, wl)
    excluded = _EXCLUDED_POSITIONS[cache_key]
    if not excluded:
        return valid_starts

    keep = np.array([int(s) not in excluded for s in valid_starts], dtype=bool)
    return valid_starts[keep]


def _exclusion_csv_paths(exc_cfg: dict) -> list[Path]:
    """`holdout_exclusions.csv` may be a single path or a list of paths.
    Each is resolved cwd-relative first, then repo-root-relative."""
    ref = exc_cfg.get("csv")
    if not ref:
        return []
    refs = [ref] if isinstance(ref, (str, Path)) else list(ref)
    out: list[Path] = []
    for r in refs:
        p = Path(r)
        if not p.is_absolute() and not p.exists() and (_REPO_ROOT / p).exists():
            p = _REPO_ROOT / p
        out.append(p)
    return out


def _exclusion_cache_key(exc_cfg: dict, n_hours: int) -> str:
    key = {
        "csv": [str(p.resolve()) for p in _exclusion_csv_paths(exc_cfg)],
        "named_events": [str(x) for x in (exc_cfg.get("named_events") or [])],
        "buffer_hours": int(exc_cfg.get("buffer_hours", 48)),
    }
    return json.dumps(key, sort_keys=True) + f"::n={n_hours}"


def _build_excluded_positions(exc_cfg: dict, wl: pd.DataFrame) -> set[int]:
    """Convert the exclusion config to a set of hour-grid positions to exclude."""
    buffer_h = int(exc_cfg.get("buffer_hours", 48))

    excluded_iso: list[str] = []

    for csv_path in _exclusion_csv_paths(exc_cfg):
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if "start_iso" in df.columns:
                    excluded_iso.extend(df["start_iso"].astype(str).tolist())
                else:
                    warnings.warn(
                        f"holdout_exclusions.csv {csv_path} has no 'start_iso' "
                        "column; ignoring that CSV."
                    )
            except Exception as e:
                warnings.warn(f"failed to read holdout_exclusions.csv {csv_path}: {e}")
        else:
            warnings.warn(
                f"holdout_exclusions.csv not found: {csv_path}. "
                "Training will NOT exclude these windows. "
                "Run `python scripts/build_split.py` (tune/test split) or "
                "`python scripts/build_holdout_set.py` (legacy holdout) to populate."
            )

    for iso in (exc_cfg.get("named_events") or []):
        excluded_iso.append(str(iso))

    if not excluded_iso:
        return set()

    positions: set[int] = set()
    n = len(wl)
    for iso in excluded_iso:
        try:
            ts = pd.Timestamp(iso)
        except Exception:
            warnings.warn(f"holdout_exclusions: cannot parse timestamp {iso!r}; skipped.")
            continue
        # Find the nearest hour index for this timestamp; expand by +/- buffer_h.
        idx = int(wl.index.get_indexer([ts], method="nearest")[0])
        lo = max(0, idx - buffer_h)
        hi = min(n - 1, idx + buffer_h)
        positions.update(range(lo, hi + 1))
    return positions


# ---------------------------------------------------------------------------
# Mode-specific selection
# ---------------------------------------------------------------------------

def _locate_named(wl: pd.DataFrame, start_iso: str) -> int:
    ts = pd.Timestamp(start_iso)
    if ts not in wl.index:
        # Snap to nearest available index.
        i = wl.index.get_indexer([ts], method="nearest")[0]
        warnings.warn(f"named_event {start_iso} not exact; snapped to {wl.index[i]}")
        return int(i)
    return int(wl.index.get_indexer([ts])[0])


def _window_peaks(wl: pd.DataFrame, T: int, cache_key: str | None) -> np.ndarray:
    """Rolling T-hour max indexed by window END position (memoised per cache/T)."""
    key = f"{cache_key}::T={T}"
    if cache_key is not None and key in _WINDOW_PEAKS:
        return _WINDOW_PEAKS[key]
    rolling_max = pd.Series(wl["level_cm"].values).rolling(T).max().values
    if cache_key is not None:
        _WINDOW_PEAKS[key] = rolling_max
    return rolling_max


def _pick_severity(wl: pd.DataFrame, valid_starts: np.ndarray, T: int,
                   min_peak: float, rng: np.random.Generator | int,
                   cache_key: str | None = None) -> int:
    """Uniform draw among `valid_starts` whose window peak >= min_peak.

    `rng` is a Generator (shared with the caller so the mixture mode's coin
    and window choice come from one stream) or an int seed."""
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(int(rng))
    rolling_max = _window_peaks(wl, T, cache_key)
    candidate_max = rolling_max[valid_starts + (T - 1)]
    keep = valid_starts[candidate_max >= min_peak]
    if len(keep) == 0:
        warnings.warn(
            f"No windows with peak >= {min_peak} cm; falling back to uniform."
        )
        keep = valid_starts
    return int(rng.choice(keep))


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------

def _build_window(wl: pd.DataFrame, wd: pd.DataFrame, start: int, T: int,
                  include_wind: bool) -> dict[str, np.ndarray]:
    end = start + T
    tide = wl["level_cm"].values[start:end].astype(np.float32)
    # Forward-fill any residual NaNs (shouldn't happen if start came from
    # _valid_window_starts, but be safe for named_event).
    if np.isnan(tide).any():
        tide = pd.Series(tide).ffill().bfill().fillna(0.0).values.astype(np.float32)

    out: dict[str, np.ndarray] = {"tide": tide}

    if include_wind and "wind_speed_ms" in wd.columns:
        wind = wd["wind_speed_ms"].values[start:end].astype(np.float32)
        if np.isnan(wind).all():
            wind = np.full(T, _WIND_FALLBACK or 4.0, dtype=np.float32)
        else:
            wind = pd.Series(wind).ffill().bfill().fillna(_WIND_FALLBACK or 4.0).values.astype(np.float32)
        out["wind_wave"] = wind

    # Stash the window timestamp on the array as an attribute for
    # downstream HITL traces. NumPy doesn't allow arbitrary attrs on
    # ndarrays so we attach via a sidecar dict in the returned dict.
    out["_meta"] = {
        "window_start": str(wl.index[start]),
        "window_end":   str(wl.index[end - 1]),
        "peak_cm":      float(np.max(tide)),
        "datum":        "ZMPS",
        "time":         "ora_solare (UTC+1, no DST)",
    }
    return out
