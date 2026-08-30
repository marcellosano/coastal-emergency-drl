"""Ingest the ISPRA Diga Sud Lido tide-gauge archive.

Station: **Diga Sud Lido** — open-sea tide gauge on the south breakwater
of Bocca di Porto del Lido (lat 45.42° N, lon 12.424° E), Adriatic side.
Captures astronomical tide + meteorological surge + wave setup BEFORE the
inlet attenuates the signal — the operative reference for Venice-lagoon
mareggiata research and the right sensor for the PCE §4.1.5 hazard regime
(open-sea storm surge attacking the seaward defences).

Note on the input zip name: the archive is shipped as `lido_diga_faro.zip`;
the "faro" suffix refers to the lighthouse on the Diga Sud breakwater
itself, NOT the Faro Rocchetta lighthouse (which is a different,
inside-the-lagoon station and is not the source here). See BLOCKED.md
[B3] for the canonical sensor-vs-inlet discussion.

Reads `DATA_ROOT/data/raw/lido_diga_faro.zip` (or any
override path), parses the *five* hourly-water-level CSV formats and the
three wind formats catalogued, and emits unified hourly series under
`data/cache/lido/hazards/`:

  water_level_hourly.csv   timestamp_solar, level_cm           (hourly)
  wind_hourly.csv          timestamp_solar, wind_speed_ms,
                           wind_dir_deg, wind_gust_ms          (hourly)
  daily_extremes.csv       timestamp_solar, level_cm, kind     (min/max sidecar)
  metadata.json            datum, source, conversions, coverage

Datum: **ZMPS** (Zero Mareografico Punta della Salute, 1897). PRESERVED.
We do not transform to any other vertical reference. We only convert metres
-> centimetres for downstream compatibility with the synthetic generator
and the env (which expresses water levels in cm). The conversion is
recorded in `metadata.json`.

Time: **ora_solare** = fixed UTC+1, no DST, never converted. All emitted
timestamps are naive; the metadata records the offset.

Idempotent: re-running skips outputs that already exist unless --refresh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = Path(
    r"DATA_ROOT/"
    r"Active/Data/Hazards/lido_diga_faro.zip"
)
DEFAULT_OUT = REPO_ROOT / "data" / "cache" / "lido" / "hazards"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(DEFAULT_ZIP))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"zip : {args.zip}")
    print(f"out : {out}")

    # 1. Stage the archive into a working dir outside any cloud-sync folder.
    # Cloud sync can lock the staged subdirectories, so an in-place rmtree fails.
    # Fingerprint the zip path so different archives don't clash.
    fp = hashlib.md5(str(Path(args.zip).resolve()).encode()).hexdigest()[:8]
    work = Path(tempfile.gettempdir()) / f"gnn_drl_ews_lido_{fp}"
    if work.exists() and not args.refresh:
        print(f"[skip] already unzipped at {work}")
    else:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        print(f"[unzip] {Path(args.zip).name} -> {work}")
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(work)
    root = next(work.iterdir())  # lido_diga_faro/
    assert root.is_dir(), f"unexpected zip layout: {list(work.iterdir())}"

    # 2. Parse each hourly water-level file -----------------------------
    wl_path = out / "water_level_hourly.csv"
    if wl_path.exists() and not args.refresh:
        print(f"[skip] {wl_path.name}")
        wl = pd.read_csv(wl_path, parse_dates=["timestamp_solar"])
    else:
        wl_files = _list_water_files(root)
        print(f"[parse] {len(wl_files)} water-level files")
        frames = []
        skipped: list[tuple[str, str]] = []
        for f in wl_files:
            try:
                df = _parse_water_file(f)
            except Exception as e:
                skipped.append((f.name, str(e)[:80]))
                continue
            if df is None or df.empty:
                skipped.append((f.name, "empty after parse"))
                continue
            frames.append(df)
        if not frames:
            print("[FAIL] no water-level data parsed", file=sys.stderr)
            return 2
        wl = pd.concat(frames, ignore_index=True)
        wl = wl.dropna(subset=["timestamp_solar", "level_cm"])
        wl = wl.drop_duplicates(subset=["timestamp_solar"]).sort_values("timestamp_solar")
        wl.to_csv(wl_path, index=False)
        print(f"          {len(wl):>7d} hourly rows; {len(skipped)} files skipped")
        for name, why in skipped[:5]:
            print(f"          skip: {name:<30s} {why}")

    # 3. Wind ------------------------------------------------------------
    wd_path = out / "wind_hourly.csv"
    if wd_path.exists() and not args.refresh:
        print(f"[skip] {wd_path.name}")
        wd = pd.read_csv(wd_path, parse_dates=["timestamp_solar"])
    else:
        wd_files = _list_wind_files(root)
        print(f"[parse] {len(wd_files)} wind files")
        frames = []
        for f in wd_files:
            try:
                df = _parse_wind_file(f)
                if df is not None and not df.empty:
                    frames.append(df)
            except Exception as e:
                print(f"          skip: {f.name}: {str(e)[:80]}")
        wd = (
            pd.concat(frames, ignore_index=True)
            .dropna(subset=["timestamp_solar", "wind_speed_ms"])
            .drop_duplicates(subset=["timestamp_solar"])
            .sort_values("timestamp_solar")
            if frames
            else pd.DataFrame(columns=["timestamp_solar", "wind_speed_ms",
                                        "wind_dir_deg", "wind_gust_ms"])
        )
        wd.to_csv(wd_path, index=False)
        print(f"          {len(wd):>7d} hourly wind rows")

    # 4. Daily extremes -------------------------------------------------
    ex_path = out / "daily_extremes.csv"
    if ex_path.exists() and not args.refresh:
        print(f"[skip] {ex_path.name}")
        ex = pd.read_csv(ex_path, parse_dates=["timestamp_solar"])
    else:
        maxmin_dir = root / "maxmin"
        ex_files = sorted(maxmin_dir.glob("*.csv")) if maxmin_dir.exists() else []
        # 2018 / 2019 root files are also min/max only.
        ex_files += [root / "lidoDS2018.csv", root / "lidoDS2019.csv"]
        ex_files = [p for p in ex_files if p.exists()]
        print(f"[parse] {len(ex_files)} daily-extremes files")
        frames = []
        for f in ex_files:
            try:
                df = _parse_extremes_file(f)
                if df is not None and not df.empty:
                    frames.append(df)
            except Exception as e:
                print(f"          skip: {f.name}: {str(e)[:80]}")
        ex = (
            pd.concat(frames, ignore_index=True)
            .dropna(subset=["timestamp_solar", "level_cm"])
            .drop_duplicates(subset=["timestamp_solar", "kind"])
            .sort_values("timestamp_solar")
            if frames
            else pd.DataFrame(columns=["timestamp_solar", "level_cm", "kind"])
        )
        ex.to_csv(ex_path, index=False)
        print(f"          {len(ex):>7d} extremes rows")

    # 5. Metadata --------------------------------------------------------
    meta = {
        "source_archive": str(args.zip),
        "station": "Diga Sud Lido",
        "station_note": "Open-sea ISPRA tide gauge on the south breakwater of Bocca di Porto del Lido, Adriatic side. Distinct from the Faro Rocchetta lagoon-side station (south of Lido) — do not conflate.",
        "approximate_position": {"lat_N": 45.42, "lon_E": 12.424},
        "inlet": "Bocca di Porto del Lido",
        "exposure": "open-sea (Adriatic), pre-inlet — captures astronomical tide + meteorological surge + wave setup",
        "datum": "ZMPS (Zero Mareografico Punta della Salute, 1897)",
        "datum_note": "PRESERVED. Source values are metres above ZMPS. "
                      "Cache stores level_cm = level_m * 100. No vertical "
                      "transform applied.",
        "time": "ora_solare = fixed UTC+1, no DST. Timestamps naive.",
        "files": {
            "water_level_hourly": {
                "rows": int(len(wl)),
                "year_range": (
                    [int(wl["timestamp_solar"].min().year),
                     int(wl["timestamp_solar"].max().year)]
                    if len(wl) else [None, None]
                ),
                "level_cm_range": (
                    [float(wl["level_cm"].min()), float(wl["level_cm"].max())]
                    if len(wl) else [None, None]
                ),
            },
            "wind_hourly": {
                "rows": int(len(wd)),
                "year_range": (
                    [int(wd["timestamp_solar"].min().year),
                     int(wd["timestamp_solar"].max().year)]
                    if len(wd) else [None, None]
                ),
            },
            "daily_extremes": {
                "rows": int(len(ex)),
                "year_range": (
                    [int(ex["timestamp_solar"].min().year),
                     int(ex["timestamp_solar"].max().year)]
                    if len(ex) else [None, None]
                ),
            },
        },
        "skipped_for_hourly": ["lidoDS2018.csv", "lidoDS2019.csv (min/max only)"],
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print()
    print("done. cache populated at:")
    for p in sorted(out.iterdir()):
        if p.is_file():
            size_kb = p.stat().st_size / 1024
            print(f"  {p.name:<26s}  {size_kb:8.1f} KB")
    return 0


# ---------------------------------------------------------------------------
# File listings
# ---------------------------------------------------------------------------

def _list_water_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(root.glob("*.csv")):
        n = p.name.lower()
        if any(s in n for s in ("vento", "wind")):
            continue
        # Skip the min/max-only years from hourly index.
        if n in ("lidods2018.csv", "lidods2019.csv"):
            continue
        out.append(p)
    return out


def _list_wind_files(root: Path) -> list[Path]:
    vento = root / "vento"
    if not vento.exists():
        return []
    return sorted(vento.glob("*.csv"))


# ---------------------------------------------------------------------------
# Format sniffer + parsers
# ---------------------------------------------------------------------------

def _sniff(path: Path) -> dict:
    """Return {sep, format} where format ∈ {giorno_ora, two_line_header, unknown}."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline().strip()
    if first.startswith(("GIORNO,", "GIORNO;")):
        sep = "," if first.startswith("GIORNO,") else ";"
        return {"sep": sep, "format": "giorno_ora", "has_header_row": False}
    # Otherwise assume two-line header (station metadata, then column names).
    sep = ";" if ";" in first else ","
    return {"sep": sep, "format": "two_line_header", "has_header_row": True}


def _parse_water_file(path: Path) -> pd.DataFrame | None:
    """Returns a DataFrame [timestamp_solar, level_cm] or None."""
    info = _sniff(path)
    if info["format"] == "giorno_ora":
        df = pd.read_csv(path, sep=info["sep"], header=0, dtype=str, engine="python")
        df.columns = [c.strip() for c in df.columns]
        # Pick the water-level column. Preference: idrometrico mean1m, then idrometrico raw.
        level_col = _pick_first(df.columns, [
            r"Liv_?\s*idrom_?\s*medio\s*1m",
            r"Idrometrico",
            r"L_?\s*Idrometrico",
        ])
        if level_col is None:
            return None
        ts = _join_giorno_ora(df["GIORNO"], df["ORA"])
        level_m = pd.to_numeric(df[level_col].str.replace(",", "."), errors="coerce")
        return _frame(ts, level_m)
    # Two-line header.
    df = pd.read_csv(path, sep=info["sep"], header=1, dtype=str, engine="python",
                     on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    ts_col = next((c for c in df.columns if c.lower().startswith("data_ora")), None)
    level_col = next((c for c in df.columns if "livello" in c.lower()), None)
    if ts_col is None or level_col is None:
        return None
    # Skip rows that are min/max sidecar (have a 3rd column with "min"/"max")
    third_cols = [c for c in df.columns if c not in (ts_col, level_col)]
    if third_cols:
        tag_col = third_cols[0]
        if df[tag_col].astype(str).str.lower().isin(["min", "max"]).any():
            return None  # sidecar, not hourly
    ts = _to_dt(df[ts_col])
    level_m = pd.to_numeric(df[level_col].str.replace(",", "."), errors="coerce")
    return _frame(ts, level_m)


def _parse_wind_file(path: Path) -> pd.DataFrame | None:
    info = _sniff(path)
    if info["format"] == "giorno_ora":
        df = pd.read_csv(path, sep=info["sep"], header=0, dtype=str, engine="python")
        df.columns = [c.strip() for c in df.columns]
        speed_col = _pick_first(df.columns, [
            r"V_?\s*Vento\s*med", r"V_?\s*Vento(?!\s*med)", r"Velocita_vento",
        ])
        gust_col = _pick_first(df.columns, [r"V_?\s*Vento\s*max", r"raffica"])
        dir_col = _pick_first(df.columns, [r"D_?\s*Vento\s*med", r"D_?\s*Vento(?!\s*med)",
                                            r"Direzione_vento"])
        if speed_col is None or "GIORNO" not in df.columns or "ORA" not in df.columns:
            return None
        ts = _join_giorno_ora(df["GIORNO"], df["ORA"])
        return pd.DataFrame({
            "timestamp_solar": ts,
            "wind_speed_ms": pd.to_numeric(df[speed_col].str.replace(",", "."), errors="coerce"),
            "wind_dir_deg":  pd.to_numeric(df[dir_col].str.replace(",", "."), errors="coerce")
                              if dir_col else pd.NA,
            "wind_gust_ms":  pd.to_numeric(df[gust_col].str.replace(",", "."), errors="coerce")
                              if gust_col else pd.NA,
        })
    # Two-line header.
    df = pd.read_csv(path, sep=info["sep"], header=1, dtype=str, engine="python",
                     on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    ts_col = next((c for c in df.columns if c.lower().startswith("data_ora")), None)
    speed_col = next((c for c in df.columns if "velocita_vento" in c.lower()), None)
    gust_col = next((c for c in df.columns if "raffica" in c.lower()), None)
    dir_col = next((c for c in df.columns if "direzione" in c.lower()), None)
    if ts_col is None or speed_col is None:
        return None
    ts = _to_dt(df[ts_col])
    return pd.DataFrame({
        "timestamp_solar": ts,
        "wind_speed_ms": pd.to_numeric(df[speed_col].str.replace(",", "."), errors="coerce"),
        "wind_dir_deg":  pd.to_numeric(df[dir_col].str.replace(",", "."), errors="coerce")
                          if dir_col else pd.NA,
        "wind_gust_ms":  pd.to_numeric(df[gust_col].str.replace(",", "."), errors="coerce")
                          if gust_col else pd.NA,
    })


def _parse_extremes_file(path: Path) -> pd.DataFrame | None:
    info = _sniff(path)
    sep = info["sep"]
    df = pd.read_csv(path, sep=sep, header=1, dtype=str, engine="python",
                     on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    ts_col = next((c for c in df.columns if c.lower().startswith("data_ora")), None)
    level_col = next((c for c in df.columns if "livello" in c.lower()), None)
    if ts_col is None or level_col is None:
        return None
    third_cols = [c for c in df.columns if c not in (ts_col, level_col)]
    tag_col = third_cols[0] if third_cols else None
    ts = _to_dt(df[ts_col])
    level_m = pd.to_numeric(df[level_col].str.replace(",", "."), errors="coerce")
    out = pd.DataFrame({
        "timestamp_solar": ts,
        "level_cm": level_m * 100.0,
        "kind": df[tag_col].astype(str).str.lower().str.strip() if tag_col else "unknown",
    })
    out = out[out["kind"].isin(["min", "max"])]
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_dt(s: pd.Series) -> pd.Series:
    """Auto-detect ISO vs European date format and parse accordingly.

    The archive mixes `1985-01-01 01:00` (ISO) and `01/01/2000 01:00`
    (DD/MM/YYYY). pd.to_datetime with `dayfirst=True` mangles ISO inputs
    (~60% NaT on year-first strings), so we sniff the first non-empty
    value and pick the right strategy.
    """
    s = s.astype(str).str.strip()
    sample = next((v for v in s.head(50) if v and v.lower() != "nan"), "")
    if re.match(r"^\d{4}-\d{2}-\d{2}", sample):
        return pd.to_datetime(s, errors="coerce")               # ISO
    return pd.to_datetime(s, errors="coerce", dayfirst=True)    # DD/MM/...


def _frame(ts: pd.Series, level_m: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp_solar": ts,
        "level_cm": level_m * 100.0,
    })


def _pick_first(columns, patterns: list[str]) -> str | None:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in columns:
            if rx.search(c):
                return c
    return None


def _join_giorno_ora(giorno: pd.Series, ora: pd.Series) -> pd.Series:
    """Combine 'DD/MM/YY' and 'HH:MM' into a naive timestamp.

    Years come back as 2-digit (24 = 2024). Anything < 70 is treated as 2000+,
    >=70 as 1900+. Lido archive starts in 1983 so this heuristic is safe.
    """
    g = giorno.astype(str).str.strip()
    o = ora.astype(str).str.strip()
    combined = g + " " + o
    ts = pd.to_datetime(combined, format="%d/%m/%y %H:%M", errors="coerce")
    # If many failed, try 4-digit year as fallback.
    if ts.isna().mean() > 0.5:
        ts2 = pd.to_datetime(combined, format="%d/%m/%Y %H:%M", errors="coerce")
        ts = ts.fillna(ts2)
    return ts


if __name__ == "__main__":
    raise SystemExit(main())
