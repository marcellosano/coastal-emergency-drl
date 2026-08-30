"""Pull and cache real GIS data for Lido di Venezia.

Caches everything under `data/cache/lido/` (configurable):
  - boundary.gpkg        : island polygon from OSM Nominatim
  - roads_nodes.gpkg     : OSM road junctions
  - roads_edges.gpkg     : OSM road links
  - buildings.gpkg       : OSM building footprints
  - amenities.gpkg       : schools / fire stations / hospitals / townhalls
  - dem_lido.tif         : Tinitaly DEM clipped to the island bbox

This script is idempotent: re-running skips any cached layer that already
exists. Pass `--refresh` to force a full re-pull.

Tinitaly tile path defaults to the canonical project copy at
   NEURIPS/Active/Data/DEM/w50075_s10.tif
override with `--dem-tile <path>`.

Downstream consumers (`src/gnn_drl_ews/data/osm.py`) construct the
HeteroData from the cache — this script does no graph construction itself.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import box

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = REPO_ROOT / "data" / "cache" / "lido"
DEFAULT_DEM = Path(
    r"DATA_ROOT/"
    r"Active/Data/DEM/w50075_s10.tif"
)
PLACE_NAME = "Isola del Lido, Venezia, Italy"
AMENITY_TAGS = {"amenity": ["school", "fire_station", "hospital", "townhall"]}


def _have(p: Path, refresh: bool) -> bool:
    return p.exists() and not refresh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--dem-tile", default=str(DEFAULT_DEM))
    ap.add_argument("--refresh", action="store_true", help="re-pull everything")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    print(f"cache dir : {cache}")
    print(f"DEM tile  : {args.dem_tile}")

    # 1. Boundary polygon ------------------------------------------------
    boundary_p = cache / "boundary.gpkg"
    if _have(boundary_p, args.refresh):
        print(f"[skip] boundary  -> {boundary_p.name}")
        boundary = gpd.read_file(boundary_p)
    else:
        print(f"[pull] boundary  -> {PLACE_NAME!r}")
        boundary = ox.geocode_to_gdf(PLACE_NAME)
        boundary.to_file(boundary_p, driver="GPKG")
    poly = boundary.geometry.iloc[0]
    print(
        f"          area = {boundary.to_crs(32632).area.iloc[0]/1e6:.2f} km^2, "
        f"bbox = {[round(b, 4) for b in boundary.total_bounds.tolist()]}"
    )

    # 2. Road graph ------------------------------------------------------
    nodes_p = cache / "roads_nodes.gpkg"
    edges_p = cache / "roads_edges.gpkg"
    if _have(nodes_p, args.refresh) and _have(edges_p, args.refresh):
        print(f"[skip] roads     -> {nodes_p.name} + {edges_p.name}")
    else:
        print("[pull] roads     -> osmnx graph_from_polygon(network_type='drive')")
        G = ox.graph_from_polygon(poly, network_type="drive")
        nodes, edges = ox.graph_to_gdfs(G)
        nodes.to_file(nodes_p, driver="GPKG")
        edges.reset_index().to_file(edges_p, driver="GPKG")
        print(f"          {len(nodes)} junctions, {len(edges)} links")

    # 3. Buildings -------------------------------------------------------
    buildings_p = cache / "buildings.gpkg"
    if _have(buildings_p, args.refresh):
        print(f"[skip] buildings -> {buildings_p.name}")
    else:
        print("[pull] buildings -> osmnx features_from_polygon(building=True)")
        b = ox.features_from_polygon(poly, tags={"building": True})
        # Drop columns that are not serialisable to GPKG.
        b = b.reset_index()
        b = b[[c for c in b.columns if c == "geometry" or b[c].dtype != object or b[c].apply(lambda x: isinstance(x, (str, int, float, type(None)))).all()]]
        b.to_file(buildings_p, driver="GPKG")
        print(f"          {len(b)} buildings")

    # 4. Amenities (shelter/depot candidates) ----------------------------
    amenities_p = cache / "amenities.gpkg"
    if _have(amenities_p, args.refresh):
        print(f"[skip] amenities -> {amenities_p.name}")
    else:
        print(f"[pull] amenities -> {sorted(sum(AMENITY_TAGS.values(), []))}")
        a = ox.features_from_polygon(poly, tags=AMENITY_TAGS).reset_index()
        a = a[[c for c in a.columns if c == "geometry" or a[c].dtype != object or a[c].apply(lambda x: isinstance(x, (str, int, float, type(None)))).all()]]
        a.to_file(amenities_p, driver="GPKG")
        print(f"          {len(a)} amenities  ->  {a['amenity'].value_counts().to_dict()}")

    # 5. Clip Tinitaly DEM to Lido bbox ----------------------------------
    dem_clip_p = cache / "dem_lido.tif"
    if _have(dem_clip_p, args.refresh):
        print(f"[skip] DEM clip  -> {dem_clip_p.name}")
    else:
        dem_src = Path(args.dem_tile)
        if not dem_src.exists():
            print(f"[FAIL] DEM tile not found at {dem_src}", file=sys.stderr)
            return 2
        print(f"[clip] DEM       -> {dem_src.name}")
        with rasterio.open(dem_src) as src:
            # Project boundary into the DEM CRS.
            bounds_dem = boundary.to_crs(src.crs).total_bounds
            buffer_m = 200.0  # leave a small margin so coastline buffers fit
            clip_geom = box(
                bounds_dem[0] - buffer_m,
                bounds_dem[1] - buffer_m,
                bounds_dem[2] + buffer_m,
                bounds_dem[3] + buffer_m,
            )
            out_img, out_tx = rio_mask(src, [clip_geom], crop=True)
            meta = src.meta.copy()
            meta.update(
                {"height": out_img.shape[1], "width": out_img.shape[2], "transform": out_tx}
            )
            with rasterio.open(dem_clip_p, "w", **meta) as dst:
                dst.write(out_img)
        print(f"          shape = {out_img.shape[1]}x{out_img.shape[2]}, CRS preserved (UTM 32N)")

    print()
    print("done. cache populated at:")
    for p in sorted(cache.iterdir()):
        size_mb = p.stat().st_size / 1e6
        print(f"  {p.name:<22s}  {size_mb:6.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
