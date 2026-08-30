"""Pull and cache ISTAT 2021 census data for Lido di Venezia.

Two ISTAT downloads (open data, CC-BY 3.0 IT):
  - Geometry  : Basi Territoriali 2021 (definitivi), Veneto bundle (R05).
                Shapefile of `sezioni di censimento`, EPSG:32632 (UTM 32N) —
                same CRS as our Tinitaly DEM, no reprojection needed.
  - Variables : Censimento Permanente Popolazione 2021, dati per sezione.
                Per-region xlsx files; we use R05 for Veneto.

Raw zips live under `DATA_ROOT/Active/Data/Census/` alongside the DEM and
ISPRA archive (consistent with the project's read-only inputs pattern).
If they're absent, the script downloads them there from the canonical
ISTAT URLs. Override with `--census-dir <path>` if needed.

Derived cache (`data/cache/lido/census/` in the local repo):
  sezioni_lido.gpkg              (~300 KB) — Lido-clipped sezioni joined
                                              with P1 (total) + P27..P29 (65+)
  metadata.json                  provenance + headline numbers

Scope filter: comune di Venezia (PRO_COM = 27042); centroid-in-Lido test
against the OSM boundary already in `data/cache/lido/boundary.gpkg`.

Idempotent: re-runs skip downloads and processing unless --refresh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = REPO_ROOT / "data" / "cache" / "lido" / "census"
DEFAULT_BOUNDARY = REPO_ROOT / "data" / "cache" / "lido" / "boundary.gpkg"

# Raw inputs live under DATA_ROOT/Active/Data/Census/, alongside
# the DEM and ISPRA archive. If they're not there, the script downloads them
# there (so they end up in the canonical place, not in the local cache).
DEFAULT_CENSUS_DIR = Path(
    r"DATA_ROOT/"
    r"Active/Data/Census"
)

GEOM_URL = "https://www.istat.it/storage/cartografia/basi_territoriali/2021/R05_21.zip"
VARS_URL = ("https://esploradati.istat.it/databrowser/DWL/PERMPOP/SUBCOM/"
            "Dati_regionali_2021.zip")

PROCOM_VENEZIA = 27042


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE),
                    help="local derived cache (gpkg + metadata)")
    ap.add_argument("--census-dir", default=str(DEFAULT_CENSUS_DIR),
                    help="raw-zip directory (DATA_ROOT/Active/Data/Census/)")
    ap.add_argument("--boundary", default=str(DEFAULT_BOUNDARY),
                    help="OSM Lido boundary used to spatially clip sezioni")
    ap.add_argument("--refresh", action="store_true",
                    help="re-pull and re-process even if outputs exist")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    raw = Path(args.census_dir)
    raw.mkdir(parents=True, exist_ok=True)
    print(f"cache dir  : {cache}")
    print(f"raw inputs : {raw}")

    boundary_p = Path(args.boundary)
    if not boundary_p.exists():
        print(f"[FAIL] OSM boundary not found at {boundary_p}.\n"
              f"        Run `python scripts/pull_lido_gis.py` first.",
              file=sys.stderr)
        return 2

    # 1. Download zips ---------------------------------------------------
    geom_zip = raw / "R05_21.zip"
    vars_zip = raw / "Dati_regionali_2021.zip"
    _ensure_download(GEOM_URL, geom_zip, "geometry  (~71 MB)", args.refresh)
    _ensure_download(VARS_URL, vars_zip, "variables (~255 MB)", args.refresh)

    out_gpkg = cache / "sezioni_lido.gpkg"
    out_meta = cache / "metadata.json"
    if out_gpkg.exists() and out_meta.exists() and not args.refresh:
        print(f"[skip] {out_gpkg.name} + metadata.json")
        _print_summary(out_meta)
        return 0

    # 2. Stage extraction in TEMP (raw zips are local, but staging keeps
    #    the cache dir tidy and avoids accidental partial extracts).
    fp = hashlib.md5(str(cache.resolve()).encode()).hexdigest()[:8]
    work = Path(tempfile.gettempdir()) / f"gnn_drl_ews_census_{fp}"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    geom_dir = work / "geom"; geom_dir.mkdir()
    vars_dir = work / "vars"; vars_dir.mkdir()

    print(f"[unzip] geometry -> {geom_dir}")
    with zipfile.ZipFile(geom_zip) as zf:
        zf.extractall(geom_dir)
    print(f"[unzip] variables -> {vars_dir}")
    with zipfile.ZipFile(vars_zip) as zf:
        zf.extractall(vars_dir)

    # 3. Load Veneto shapefile + variables -------------------------------
    shp = next(geom_dir.rglob("R05_21_WGS84.shp"))
    xlsx = vars_dir / "R05_indicatori_2021_sezioni.xlsx"
    if not xlsx.exists():
        # newer drops sometimes use a slightly different name; pick the R05 one
        xlsx = next(vars_dir.glob("R05_*sezioni*.xlsx"))

    print(f"[load] {shp.name}")
    sez = gpd.read_file(shp)
    print(f"       {len(sez):,} Veneto sezioni; CRS = {sez.crs}")

    print(f"[load] {xlsx.name}")
    v = pd.read_excel(xlsx)
    print(f"       {len(v):,} rows in variables")

    # 4. Filter to Venezia, then to Lido (centroid-in-boundary) ---------
    boundary = gpd.read_file(boundary_p).to_crs(sez.crs)
    poly = boundary.geometry.iloc[0]

    sez_ven = sez[sez["PRO_COM"] == PROCOM_VENEZIA].copy()
    sez_ven["_centroid"] = sez_ven.geometry.centroid
    on_lido = sez_ven[sez_ven["_centroid"].within(poly)].drop(columns=["_centroid"]).copy()
    print(f"[clip] sezioni in Venezia: {len(sez_ven):,}; centroid in Lido: {len(on_lido):,}")

    v_ven = v[v["PROCOM"] == PROCOM_VENEZIA][["SEZ21_ID", "P1", "P27", "P28", "P29"]].copy()
    joined = on_lido.merge(v_ven, on="SEZ21_ID", how="left")
    n_missing = int(joined["P1"].isna().sum())

    # Derived columns we'll consume in osm.py.
    joined["pop_total"] = joined["P1"].fillna(joined["POP21"]).astype("Int64")
    joined["pop_65plus"] = joined[["P27", "P28", "P29"]].sum(axis=1).fillna(0).astype("Int64")

    keep = ["SEZ21_ID", "PRO_COM", "POP21", "FAM21", "EDI21",
            "P1", "P27", "P28", "P29", "pop_total", "pop_65plus",
            "SHAPE_Area", "geometry"]
    out = joined[keep]

    # 5. Write outputs ---------------------------------------------------
    out.to_file(out_gpkg, driver="GPKG")

    total_pop = int(out["pop_total"].sum())
    total_65 = int(out["pop_65plus"].sum())
    meta = {
        "source": {
            "geometry": {
                "document": "ISTAT Basi Territoriali 2021 (definitivi)",
                "layer": "Sezioni di censimento — Veneto (R05)",
                "crs": str(sez.crs),
                "url": GEOM_URL,
                "authority": "Istituto Nazionale di Statistica",
            },
            "variables": {
                "document": "Censimento Permanente Popolazione 2021 — dati per sezione",
                "reference_date": "2021-12-31",
                "url": VARS_URL,
                "authority": "Istituto Nazionale di Statistica",
            },
            "license": "CC-BY 3.0 IT (ISTAT)",
        },
        "scope": {
            "comune": "Venezia",
            "pro_com_code": PROCOM_VENEZIA,
            "clip_boundary": str(boundary_p),
            "lido_area_km2": float(boundary.area.iloc[0] / 1e6),
        },
        "sezioni_count": int(len(joined)),
        "sezioni_missing_variables": n_missing,
        "totals": {
            "pop_total_2021": total_pop,
            "pop_65plus_2021": total_65,
            "share_65plus": float(total_65 / total_pop) if total_pop else None,
            "families_FAM21": int(joined["FAM21"].sum()),
            "buildings_EDI21": int(joined["EDI21"].sum()),
        },
        "sezione_population_distribution": {
            "mean": float(joined["pop_total"].mean()),
            "median": float(joined["pop_total"].median()),
            "max": int(joined["pop_total"].max()),
            "p90": float(joined["pop_total"].quantile(0.9)),
        },
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print()
    print("done. cache populated at:")
    for p in sorted(cache.iterdir()):
        if p.is_file():
            size_kb = p.stat().st_size / 1024
            print(f"  {p.name:<26s}  {size_kb:8.1f} KB")
    print()
    _print_summary(out_meta)
    return 0


def _ensure_download(url: str, dest: Path, label: str, refresh: bool) -> None:
    if dest.exists() and not refresh:
        size_mb = dest.stat().st_size / 1e6
        print(f"[skip ] {label}: {dest.name} ({size_mb:.0f} MB)")
        return
    print(f"[fetch] {label}: {url}")
    import urllib.request
    with urllib.request.urlopen(url, timeout=600) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    size_mb = dest.stat().st_size / 1e6
    print(f"        -> {dest.name} ({size_mb:.0f} MB)")


def _print_summary(meta_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    t = meta["totals"]
    d = meta["sezione_population_distribution"]
    print(f"Headline numbers:")
    print(f"  Lido sezioni (centroid in OSM boundary): {meta['sezioni_count']}")
    print(f"  Sezioni missing from variables file:     {meta['sezioni_missing_variables']}")
    print(f"  Total population (P1, ISTAT 2021):        {t['pop_total_2021']:,}")
    print(f"  Population 65+ (P27+P28+P29):             {t['pop_65plus_2021']:,}")
    print(f"  Share 65+ on Lido:                        {t['share_65plus']:.1%}")
    print(f"  Per-sezione pop: mean={d['mean']:.0f}, median={d['median']:.0f}, "
          f"max={d['max']}, p90={d['p90']:.0f}")


if __name__ == "__main__":
    raise SystemExit(main())
