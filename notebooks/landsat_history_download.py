"""Inventory and download every Landsat 8 and 9 overpass over the PIG FFT grid.

Same rules as stack_2019_20_download.py (USGS LandsatLook Collection 2 L1, red
band, overpasses reaching at least 30% of the ROI with the sun at least 8 deg up, night-side paths 155-159
left out), but over the whole Sentinel-2 FFT grid (fft_stack_download.BBOX,
120 x 100 km) and every date from the start of Landsat 8 operations to now.
Each 30 m band is read into a temporary file, turned into its per-overpass
cache entry (spectra and display image on the 60 m grid, see
fft_landsat_history.one) and deleted: the cache is ~1.8 MB an overpass, the
bands ~15 MB, and any band can be read again from S3 in a few seconds.
Overpasses already in the cache are skipped, so a stopped run can be restarted.

Run from notebooks/:  MALLOC_ARENA_MAX=2 python landsat_history_download.py [workers] [--inventory-only]

MALLOC_ARENA_MAX=2 keeps each worker at ~1 GB: without it glibc holds on to
memory after GDAL's multithreaded warps and a worker grows ~80 MB an overpass,
until the OOM killer breaks the pool.  Each overpass is ~6 s of download and
~22 s of spectra, so use about one worker per core.

With AWS credentials the bands come from the requester-pays usgs-landsat
bucket (see downloader._asset_href), ~4 s an overpass.  Over LandsatLook HTTPS
instead, keep to 2 workers: USGS drops the session under heavier load.
"""
import logging
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pystac_client
from pyproj import Transformer
from pystac_client.stac_api_io import StacApiIO
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
from urllib3.util.retry import Retry

BBOX = (-1_640_000, -310_000, -1_520_000, -210_040)
WINDOW = f"2013-03-01/{pd.Timestamp.now('UTC'):%Y-%m-%d}"
OUT = Path("downloads/landsat_history")
INVENTORY = Path("results/landsat_history_inventory.csv")
MIN_SUN = 8.0   # deg; the sun fit of texture is measured on 9-31 deg


def inventory() -> pd.DataFrame:
    roi = box(*BBOX)
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    geo = transform(to_ll.transform, roi).__geo_interface__
    # LandsatLook answers some search pages with 500; retry those (the search is a POST).
    retry = Retry(total=8, backoff_factor=2, status_forcelist=[500, 502, 503, 504], allowed_methods=None)
    usgs = pystac_client.Client.open("https://landsatlook.usgs.gov/stac-server",
                                     stac_io=StacApiIO(max_retries=retry))
    rows = []
    for it in usgs.search(collections=["landsat-c2l1"], intersects=geo, datetime=WINDOW,
                          query={"platform": {"in": ["LANDSAT_8", "LANDSAT_9"]}}).items():
        rows.append(dict(sensor=it.id[:4], id=it.id, date=it.datetime, path=it.id[10:13],
                         geom=transform(to_ps.transform, shape(it.geometry)),
                         cc=it.properties.get("eo:cloud_cover"),
                         sun_el=it.properties.get("view:sun_elevation"),
                         key=f"{it.id[:4]} {it.datetime:%Y-%m-%d} p{it.id[10:13]}"))
    df = pd.DataFrame(rows).drop_duplicates("id")
    groups = []
    for key, g in df.groupby("key"):
        cover = unary_union(list(g.geom)).intersection(roi).area / roi.area
        groups.append(dict(key=key, sensor=g.sensor.iloc[0], date=g.date.min(), path=g.path.iloc[0],
                           n_scenes=len(g), roi_cover=cover, catalog_cc=g.cc.median(),
                           sun_el=g.sun_el.median(), ids=";".join(sorted(g.id))))
    inv = pd.DataFrame(groups).sort_values("date").reset_index(drop=True)
    night = inv.path.astype(str).str.match(r"15[5-9]")
    inv["use"] = (inv.roi_cover >= 0.3) & ~night & inv.sensor.isin(["LC08", "LC09"]) & (inv.sun_el >= MIN_SUN)
    return inv


def fetch(key: str, ids: str) -> tuple[str, str]:
    """Download one overpass's red band, cache its spectra, drop the band."""
    logging.basicConfig(level=logging.WARNING)
    from cloudFreeImages.downloader import download_scenes_mosaic
    from fft_landsat_history import CACHE, one
    cached = CACHE / (key.replace(" ", "_") + ".npz")
    if cached.exists():
        return key, str(cached)
    tmp = Path(tempfile.mkdtemp(prefix="landsat_history_"))
    try:
        got = download_scenes_mosaic(ids.split(";"), bbox=BBOX, bbox_crs=3031, dst_crs=3031,
                                     bands=["red"], out_dir=tmp)
        if "red" not in got:
            return key, "FAILED: no red band"
        out = one(got["red"])
        if Path(out) != cached:
            return key, f"FAILED: cached as {out}, not under the inventory key"
        return key, out
    except Exception as exc:                                   # keep going
        return key, f"FAILED: {type(exc).__name__}: {exc}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    inv = inventory()
    todo = inv[inv.use]
    print(f"{len(inv)} overpasses, {len(todo)} to fetch ({todo.sensor.value_counts().to_dict()})", flush=True)
    if "--inventory-only" in sys.argv:
        inv.to_csv(INVENTORY, index=False)
        sys.exit()
    paths = {}
    with ProcessPoolExecutor(int(args[0]) if args else 2) as pool:
        futs = [pool.submit(fetch, r.key, r.ids) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, path = f.result()
            paths[key] = path
            print(f"[{i}/{len(futs)}] {key}: {path}", flush=True)
    inv["file"] = inv.key.map(paths)
    inv.to_csv(INVENTORY, index=False)
    print("wrote", INVENTORY)
