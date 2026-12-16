"""Landsat history of one named ROI polygon, on a 60 m grid, as windowed-FFT spectra.

The same cache that ``fft_landsat_history.py`` builds for the PIG grid, but for
any polygon in ``P7F907_916_ROI_polys.geojson``:  every Landsat 8/9 overpass
covering the polygon is read from the requester-pays ``usgs-landsat`` bucket,
its red band (TOA reflectance) averaged onto a 60 m EPSG:3031 grid, and turned
into octave-band log power in 7.68 km windows every 480 m
(:func:`cloudFreeImages.fftcloud.spectra`, ``N_LW=64``).  The band is then
dropped: the cache entry is ~2 MB against ~20 MB for the band, and any band
can be read again from S3 in a few seconds.

The grid is the polygon's bounding box, padded by half a window so that every
cell whose centre lies inside the polygon has a full window of data, and
snapped so its pixel edges fall on Landsat's own (multiples of 30 m offset by
15 m, EPSG:3031 being the native projection of these scenes): a 60 m cell is
then the average of exactly 2 x 2 native pixels, with no resampling blur.

Run from notebooks/:

    MALLOC_ARENA_MAX=2 python roi_fft.py Crosson [workers] [--inventory-only]

MALLOC_ARENA_MAX=2 keeps each worker near 1 GB; without it glibc holds on to
memory after GDAL's warps and a worker grows ~80 MB an overpass until the OOM
killer breaks the pool.  Overpasses already cached are skipped, so a stopped
run can be restarted.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROI_FILE = Path(__file__).with_name("P7F907_916_ROI_polys.geojson")
RESULTS = Path("results")
RES = 60.0          # m, the grid the spectra are computed on
N_LW = 64           # largest scale in pixels: 7.68 km windows, six octave bands from 120-240 m
DEC = 8             # output cells every 480 m
PAD = N_LW * RES    # half a window, so cells inside the polygon are never cut by the grid edge
DISP = 2            # display pixels are DISP x 60 m
PHASE = 15.0        # Landsat's own pixel-edge phase in EPSG:3031 (x, y both 15 mod 30)
MIN_SUN = 5.0       # deg; below this the descending paths are done and only the night side is lit
MIN_COVER = 0.98    # share of the polygon a usable overpass must reach
WINDOW = "2013-03-01/{today}"
# Night-side paths: imaged near local midnight in midsummer, so the sun is low and ~110 deg round
# from where it is on the descending paths.  Kept, but flagged, because that is a different image.
ASCENDING_ROWS = ("130", "131")


# ------------------------------------------------------------------ the ROI and its grids
@lru_cache
def polygon(name: str):
    """The named polygon from ROI_FILE, in EPSG:3031."""
    from shapely.geometry import shape
    feats = json.loads(ROI_FILE.read_text())["features"]
    try:
        f = next(f for f in feats if f["properties"]["name"] == name)
    except StopIteration:
        raise SystemExit(f"{name!r} is not in {ROI_FILE}: "
                         f"{[f['properties']['name'] for f in feats]}")
    return shape(f["geometry"])


@lru_cache
def grid(name: str):
    """``(bbox, transform, shape)`` of the padded, Landsat-phased 60 m grid."""
    from affine import Affine
    x0, y0, x1, y1 = polygon(name).bounds

    def snap(v, up):
        k = (v - PHASE) / RES
        return PHASE + RES * (np.ceil(k) if up else np.floor(k))

    bbox = (snap(x0 - PAD, False), snap(y0 - PAD, False), snap(x1 + PAD, True), snap(y1 + PAD, True))
    shp = (int(round((bbox[3] - bbox[1]) / RES)), int(round((bbox[2] - bbox[0]) / RES)))
    return bbox, Affine(RES, 0, bbox[0], 0, -RES, bbox[3]), shp


@lru_cache
def cells(name: str):
    """``(transform, shape, inside)`` of the 480 m spectral cells; *inside* is the polygon mask."""
    from shapely import contains_xy

    from cloudFreeImages.fftspectra import geometry, output_transform
    _, T, shp = grid(name)
    g = geometry(N_LW, DEC)
    Tc = output_transform(T, g)
    ny, nx = shp[0] // DEC, shp[1] // DEC
    x = Tc.c + (np.arange(nx) + 0.5) * Tc.a
    y = Tc.f + (np.arange(ny) + 0.5) * Tc.e
    inside = contains_xy(polygon(name), *np.meshgrid(x, y))
    return Tc, (ny, nx), inside


def cache_dir(name: str) -> Path:
    return RESULTS / name.lower() / "cache"


def inventory_file(name: str) -> Path:
    return RESULTS / name.lower() / "inventory.csv"


# ------------------------------------------------------------------ inventory
def inventory(name: str) -> pd.DataFrame:
    """One row per overpass (sensor, date and path) of the polygon, with its sun angles.

    ``roi_cover`` is the share of the *polygon* the overpass's scenes reach;
    ``use`` wants nearly all of it, with the sun up.  Sun elevation and azimuth
    are the catalogue's, averaged over the scenes; ``sun_el_roi`` is elevation
    recomputed at the polygon's centre, which is what the offset model is fitted
    against.
    """
    import pystac_client
    from pyproj import Transformer
    from pystac_client.stac_api_io import StacApiIO
    from shapely.geometry import shape
    from shapely.ops import transform, unary_union
    from urllib3.util.retry import Retry

    from cloudFreeImages import fftcloud as fc

    roi = polygon(name)
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    geo = transform(to_ll.transform, roi).__geo_interface__
    # LandsatLook answers some search pages with 5xx; retry those (the search is a POST).
    retry = Retry(total=8, backoff_factor=2, status_forcelist=[500, 502, 503, 504], allowed_methods=None)
    usgs = pystac_client.Client.open("https://landsatlook.usgs.gov/stac-server",
                                     stac_io=StacApiIO(max_retries=retry))
    rows = []
    for it in usgs.search(collections=["landsat-c2l1"], intersects=geo,
                          datetime=WINDOW.format(today=f"{pd.Timestamp.now('UTC'):%Y-%m-%d}"),
                          query={"platform": {"in": ["LANDSAT_8", "LANDSAT_9"]}}).items():
        p = it.properties
        rows.append(dict(sensor=it.id[:4], id=it.id, date=it.datetime, path=it.id[10:13], row=it.id[13:16],
                         geom=transform(to_ps.transform, shape(it.geometry)),
                         cc=p.get("eo:cloud_cover"), sun_el=p.get("view:sun_elevation"),
                         sun_az=p.get("view:sun_azimuth"),
                         key=f"{it.id[:4]} {it.datetime:%Y-%m-%d} p{it.id[10:13]}"))
    df = pd.DataFrame(rows).drop_duplicates("id")
    groups = []
    for key, g in df.groupby("key"):
        groups.append(dict(key=key, sensor=g.sensor.iloc[0], date=g.date.min(), path=int(g.path.iloc[0]),
                           rows=";".join(sorted(g.row.unique())), n_scenes=len(g),
                           roi_cover=unary_union(list(g.geom)).intersection(roi).area / roi.area,
                           catalog_cc=g.cc.median(), sun_el=g.sun_el.mean(), sun_az=g.sun_az.mean(),
                           ids=";".join(sorted(g.id))))
    inv = pd.DataFrame(groups).sort_values("date").reset_index(drop=True)
    c = polygon(name).centroid
    inv["sun_el_roi"] = fc.solar_elevation(inv.date.values, c.x, c.y)
    inv["ascending"] = inv.rows.str.startswith(ASCENDING_ROWS)
    inv["season"] = seasons(inv.date)
    inv["use"] = (inv.roi_cover >= MIN_COVER) & (inv.sun_el >= MIN_SUN)
    return inv


def seasons(dates):
    """Southern summer of each date (July-June), labelled by the year of its January."""
    t = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    return np.asarray(t.year + (t.month >= 7))


# ------------------------------------------------------------------ one overpass
def key_of(path) -> str:
    """'LC08_6-113_6-114_20231214_B4.tif' -> 'LC08 2023-12-14 p006' (the inventory key)."""
    parts = Path(path).name.split("_")
    date = next(x for x in parts if len(x) == 8 and x.isdigit())
    return f"{parts[0]} {date[:4]}-{date[4:6]}-{date[6:]} p{int(parts[1].split('-')[0]):03d}"


def one(band_file, name: str) -> str:
    """Cache one overpass: its spectra on the 480 m cells and a DISP x 60 m display image."""
    import warnings

    import rasterio
    from rasterio.warp import Resampling, reproject

    from cloudFreeImages import fftcloud as fc
    out_f = cache_dir(name) / (key_of(band_file).replace(" ", "_") + ".npz")
    if out_f.exists():
        return str(out_f)
    _, dst_T, shp = grid(name)
    with rasterio.open(band_file) as src:
        dn = src.read(1).astype("float32")
        refl = np.where(dn > 0, 2e-5 * dn - 0.1, np.nan).astype("float32")
        img = np.full(shp, np.nan, "float32")
        reproject(refl, img, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=dst_T, dst_crs=src.crs, dst_nodata=np.nan, resampling=Resampling.average)
    P = fc.spectra(np.where(np.isfinite(img) & (img > 0), img, 0), N_LW, dec=DEC)[0]
    ny, nx = (shp[0] // DISP) * DISP, (shp[1] // DISP) * DISP
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        disp = np.nanmean(img[:ny, :nx].reshape(ny // DISP, DISP, nx // DISP, DISP), (1, 3))
    # Write under a temporary name: a write cut short (full disk, killed worker) would
    # otherwise leave a truncated .npz that later runs skip as done.
    tmp = out_f.with_suffix(".part.npz")
    np.savez_compressed(tmp, P=P.astype("float32"), disp=disp.astype("float16"))
    tmp.replace(out_f)
    return str(out_f)


def fetch(key: str, ids: str, name: str) -> tuple[str, str]:
    """Download one overpass's red band, cache its spectra, drop the band."""
    logging.basicConfig(level=logging.WARNING)
    from cloudFreeImages.downloader import download_scenes_mosaic
    cached = cache_dir(name) / (key.replace(" ", "_") + ".npz")
    if cached.exists():
        return key, str(cached)
    tmp = Path(tempfile.mkdtemp(prefix="roi_fft_"))
    try:
        got = download_scenes_mosaic(ids.split(";"), bbox=grid(name)[0], bbox_crs=3031, dst_crs=3031,
                                     bands=["red"], out_dir=tmp)
        if "red" not in got:
            return key, "FAILED: no red band"
        out = one(got["red"], name)
        if Path(out) != cached:
            return key, f"FAILED: cached as {out}, not under the inventory key"
        return key, out
    except Exception as exc:                                   # keep going
        return key, f"FAILED: {type(exc).__name__}: {exc}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ reading the cache back
def load_cache(name: str, keys=None):
    """``(meta, P)``: the inventory rows that are cached, in date order, and their spectra."""
    inv = pd.read_csv(inventory_file(name)).set_index("key")
    inv["date"] = pd.to_datetime(inv.date, utc=True, format="ISO8601")
    have = {}
    for c in sorted(cache_dir(name).glob("*.npz")):
        k = c.stem.replace("_", " ")
        if k in inv.index and (keys is None or k in set(keys)):
            have[k] = c
    meta = inv.loc[list(have)].sort_values("date").reset_index()
    P = None
    for i, k in enumerate(meta.key):                  # filled in place: np.stack holds two copies
        p = np.load(have[k])["P"]
        if P is None:
            P = np.empty((len(meta),) + p.shape, p.dtype)
        P[i] = p
    return meta, P


def display_image(name: str, key: str):
    """The cached DISP x 60 m image of one overpass."""
    f = cache_dir(name) / (key.replace(" ", "_") + ".npz")
    return np.load(f)["disp"].astype("float32")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__.splitlines()[0] + "\n\nusage: roi_fft.py <polygon> [workers]")
    name = args[0]
    cache_dir(name).mkdir(parents=True, exist_ok=True)
    bbox, _, shp = grid(name)
    print(f"{name}: {polygon(name).area / 1e6:.0f} km2, grid {shp[1]} x {shp[0]} at {RES:.0f} m, "
          f"{cells(name)[1][1]} x {cells(name)[1][0]} cells ({int(cells(name)[2].sum())} inside)", flush=True)
    inv = inventory(name)
    inv.to_csv(inventory_file(name), index=False)
    todo = inv[inv.use]
    print(f"{len(inv)} overpasses, {len(todo)} usable "
          f"({todo.sensor.value_counts().to_dict()}, {todo.ascending.sum()} ascending); "
          f"wrote {inventory_file(name)}", flush=True)
    if "--inventory-only" in sys.argv:
        sys.exit()
    done = 0
    with ProcessPoolExecutor(int(args[1]) if len(args) > 1 else 3) as pool:
        futs = [pool.submit(fetch, r.key, r.ids, name) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, path = f.result()
            done += not path.startswith("FAILED")
            print(f"[{i}/{len(futs)}] {key}: {path}", flush=True)
    print(f"{done}/{len(todo)} cached", flush=True)
