"""Sentinel-2 L1C red band at 60 m over the expanded PIG ROI, 2017-10 .. 2021-03.

Each overpass (satellite + datatake date and hour) is mosaicked and warped
in one gdal.Warp onto a fixed 60 m EPSG:3031 grid, area-averaging from the
JPEG2000 resolution levels of whole-file local copies.  The pixels are top-of-atmosphere reflectance
from the public Google Cloud bucket: Earth Search L2A is unreliable over
ice (the reprocessed baseline imprints scene-classification patches and
flattens thin-cloud texture).  Earth Search's L1C collection supplies the
footprints only.  The bucket holds the original baselines (N0206-N0209),
which predate the baseline-04 offset, so DNs are comparable across the
record.  Landsat is left out.

Run from notebooks/:  python fft_stack_download.py
"""
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pystac_client
import requests
from osgeo import gdal
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

from cloudFreeImages.downloader import _s2_l1c_item

BBOX = (-1_640_000, -310_000, -1_520_000, -210_040)     # 2000 x 1666 at 60 m
RES = 60.0
WINDOW = "2017-10-01/2021-03-31"
OUT = Path("downloads/fft_stack")
INVENTORY = Path("results/spectral_fft/s2_inventory.csv")
SCRATCH = tempfile.gettempdir()        # local disk: ~1 GB per overpass in flight

gdal.UseExceptions()
for k, v in dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                 GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                 VSI_CACHE="TRUE", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2").items():
    gdal.SetConfigOption(k, v)


def _href(product: str):
    item = _s2_l1c_item(product)
    return item.assets["red"].href if item is not None and "red" in item.assets else None


def inventory() -> pd.DataFrame:
    roi = box(*BBOX)
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    geo = transform(to_ll.transform, roi).__geo_interface__
    es = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")
    rows = []
    for it in es.search(collections=["sentinel-2-l1c"], intersects=geo, datetime=WINDOW).items():
        uri = it.properties.get("s2:product_uri", "").replace(".SAFE", "")
        parts = uri.split("_")                  # S2B_MSIL1C_<datatake>_<baseline>_<orbit>_<tile>_<processed>
        if len(parts) < 7:
            continue
        rows.append(dict(id=uri, sat=parts[0], datatake=parts[2], pb=parts[3], tile=parts[5],
                         cc=it.properties.get("eo:cloud_cover"),
                         geom=transform(to_ps.transform, shape(it.geometry)).intersection(roi)))
    df = pd.DataFrame(rows)
    # reprocessed duplicates (N05xx) are not in the bucket: keep the original
    df = df[(df.pb < "N0400") & ~df.geom.map(lambda g: g.is_empty)]
    df = df.sort_values("pb").drop_duplicates(["sat", "tile", "datatake"], keep="last")
    with ThreadPoolExecutor(16) as pool:
        df["href"] = list(pool.map(_href, df.id))
    df = df.dropna(subset=["href"])
    df["key"] = df.sat + " " + df.datatake.str[:11]
    groups = []
    for key, g in df.groupby("key"):
        groups.append(dict(key=key, sat=g.sat.iloc[0],
                           date=pd.to_datetime(g.datatake.min(), format="%Y%m%dT%H%M%S"),
                           n_tiles=len(g),
                           roi_cover=unary_union(list(g.geom)).area / roi.area,
                           catalog_cc=g.cc.median(), hrefs=";".join(g.href)))
    inv = pd.DataFrame(groups).sort_values("date").reset_index(drop=True)
    inv["file"] = [str(OUT / f"{k.replace(' ', '_')}_B04_60m.tif") for k in inv.key]
    return inv


def _get(href: str, dst: Path) -> Path:
    """One whole-file GET, retried.  See fetch() for why not /vsicurl/."""
    for attempt in range(3):
        try:
            with requests.get(href, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            return dst
        except Exception:
            if attempt == 2:
                raise
    return dst


def fetch(row) -> tuple[str, str]:
    """Download an overpass's JP2s whole, then warp from the local copies.

    These JP2s have no index of where each tile and resolution level sits,
    so reading the 40 m level through /vsicurl/ fetches the entire file
    anyway, in ~230 sequential range requests (64 s for a 124 MB tile).
    One GET takes ~6 s, and decoding the reduced level locally under 1 s.
    """
    out = Path(row.file)
    if out.exists():
        return row.key, "exists"
    tmp = out.with_suffix(".part.tif")
    work = Path(tempfile.mkdtemp(prefix="s2jp2_", dir=SCRATCH))
    try:
        hrefs = row.hrefs.split(";")
        with ThreadPoolExecutor(4) as pool:
            srcs = list(pool.map(lambda kh: str(_get(kh[1], work / f"{kh[0]}.jp2")), enumerate(hrefs)))
        ds = gdal.Warp(str(tmp), srcs, options=gdal.WarpOptions(
            format="GTiff", outputBounds=BBOX, dstSRS="EPSG:3031", xRes=RES, yRes=RES,
            srcNodata=0, dstNodata=0, resampleAlg="average", outputType=gdal.GDT_UInt16,
            creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "PREDICTOR=2"]))
        ds = None                                   # flush and close before the rename
        tmp.rename(out)
        return row.key, "ok"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return row.key, f"FAILED: {exc}"[:200]
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    inv["use"] = inv.roi_cover >= 0.3
    inv.drop(columns="hrefs").to_csv(INVENTORY, index=False)
    todo = inv[inv.use]
    if len(sys.argv) > 1:
        todo = todo.head(int(sys.argv[1]))
    print(f"{len(inv)} overpasses, {len(todo)} to fetch", flush=True)
    with ThreadPoolExecutor(4) as pool:
        futs = [pool.submit(fetch, r) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, msg = f.result()
            print(f"[{i}/{len(futs)}] {key}: {msg}", flush=True)
