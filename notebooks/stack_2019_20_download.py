"""Inventory and download the 2019-20 austral-summer stack over PIG.

Every Landsat 8 (USGS LandsatLook, Collection 2 L1) and Sentinel-2
(Earth Search L1C inventory; top-of-atmosphere pixels from the public
Google Cloud bucket, not L2A) acquisition between 2019-10-01 and 2020-03-15
whose footprints reach at least 30% of the ROI, grouped into overpasses,
red band only.  The night-side Landsat paths (155-159, sun ~6-9 deg) are
left out: their shading is too different from the daytime passes to share
a texture reference.

Catalog cloud cover is recorded but not used to filter: it is unreliable
here (LC08 p231 2019-12-27 reports 0.14% and is thin-cloudy throughout).

Run from notebooks/:  python stack_2019_20_download.py [workers]

Keep to 2 workers (the default) while Landsat is still to fetch: USGS drops
the session under heavier load.
"""
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pystac_client
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

BBOX = (-1_608_886 - 1e4, -286_925 - 1e4, -1_569_486 + 1e4, -251_379 + 1e4)
WINDOW = "2019-10-01/2020-03-15"
OUT = Path("downloads/stack_2019_20")
INVENTORY = Path("results/stack_2019_20_inventory.csv")


def inventory() -> pd.DataFrame:
    roi = box(*BBOX)
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    geo = transform(to_ll.transform, roi).__geo_interface__
    rows = []
    usgs = pystac_client.Client.open("https://landsatlook.usgs.gov/stac-server")
    for it in usgs.search(collections=["landsat-c2l1"], intersects=geo, datetime=WINDOW).items():
        rows.append(dict(sensor=it.id[:4], id=it.id, date=it.datetime,
                         path=it.id[10:13], geom=transform(to_ps.transform, shape(it.geometry)),
                         cc=it.properties.get("eo:cloud_cover"),
                         sun_el=it.properties.get("view:sun_elevation"),
                         key=f"{it.id[:4]} {it.datetime:%Y-%m-%d} p{it.id[10:13]}"))
    es = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")
    for it in es.search(collections=["sentinel-2-l1c"], intersects=geo, datetime=WINDOW).items():
        uri = it.properties.get("s2:product_uri", "").replace(".SAFE", "")
        rows.append(dict(sensor=uri[:3], id=uri, date=it.datetime, path=uri[33:37],
                         geom=transform(to_ps.transform, shape(it.geometry)),
                         cc=it.properties.get("eo:cloud_cover"), sun_el=np.nan,
                         key=f"{uri[:3]} {uri[11:26]}"))
    df = pd.DataFrame(rows).drop_duplicates("id")
    groups = []
    for key, g in df.groupby("key"):
        cover = unary_union(list(g.geom)).intersection(roi).area / roi.area
        groups.append(dict(key=key, sensor=g.sensor.iloc[0], date=g.date.min(),
                           path=g.path.iloc[0], n_scenes=len(g), roi_cover=cover,
                           catalog_cc=g.cc.median(), sun_el=g.sun_el.median(),
                           ids=";".join(sorted(g.id))))
    inv = pd.DataFrame(groups).sort_values("date").reset_index(drop=True)
    night = inv.sensor.str.startswith("L") & inv.path.astype(str).str.match(r"15[5-9]")
    inv["use"] = (inv.roi_cover >= 0.3) & ~night & inv.sensor.isin(["LC08", "S2B", "S2A"])
    return inv


def fetch(key: str, ids: str) -> tuple[str, str]:
    logging.basicConfig(level=logging.WARNING)
    from cloudFreeImages.downloader import download_scenes_mosaic
    try:
        # Reprocessed Sentinel-2 products (N04xx on) duplicate the originals and
        # carry a +1000 DN offset; a few of them are in the L1C bucket too.
        scenes = [i for i in ids.split(";") if not (i.startswith("S2") and i.split("_")[3] >= "N0400")]
        got = download_scenes_mosaic(scenes, bbox=BBOX, bbox_crs=3031, dst_crs=3031,
                                     bands=["red"], out_dir=OUT)
        return key, str(got.get("red", "FAILED: no red band"))
    except Exception as exc:                                   # keep going
        return key, f"FAILED: {type(exc).__name__}: {exc}"[:300]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    todo = inv[inv.use]
    print(f"{len(inv)} overpasses, {len(todo)} to fetch "
          f"({todo.sensor.value_counts().to_dict()})", flush=True)
    paths = {}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        futs = [pool.submit(fetch, r.key, r.ids) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, path = f.result()
            paths[key] = path
            print(f"[{i}/{len(futs)}] {key}: {path}", flush=True)
    inv["file"] = inv.key.map(paths)
    inv.to_csv(INVENTORY, index=False)
    print("wrote", INVENTORY)
