"""Landsat 8/9 stack of a Greenland ROI in EPSG:3413: true-colour frames and red-band texture spectra.

The Greenland counterpart of ``roi_fft.py``.  For every Landsat 8/9 overpass
(sensor, date, path) of a polygon in ``greenland_ROI_polys.geojson`` during the
spring-summer windows in SEASONS, the red, green and blue bands and QA_PIXEL are
read from the requester-pays ``usgs-landsat`` bucket and warped in one pass onto
a 30 m EPSG:3413 grid.  Each overpass is cached as one ``.npz``:

- ``rgb``  (3, ny, nx) uint16: TOA reflectance / sin(sun elevation) x 10000, 0 = no data
- ``qa``   (ny, nx) uint16: QA_PIXEL (USGS Fmask bits), kept as a baseline to compare with
- ``P``    (5, my, mx) float32: octave-band log power of the red band, 60-120 m .. 960-1920 m,
  in 1.92 km windows every 240 m (:func:`cloudFreeImages.fftcloud.spectra`, N_LW=32 at 30 m)

The windows are smaller than Antarctica's 7.68 km at 60 m because the trunk here
is ~4 km wide between rock walls; a 7.68 km window would mix ice, rock and fjord.

Landsat is natively UTM here (zone 22N), so unlike EPSG:3031 there is no grid
phase to match and every pixel is resampled (cubic, to keep the finest band).

Run from notebooks/:

    MALLOC_ARENA_MAX=2 python gl_stack.py Umiamako [workers] [--inventory-only]

Overpasses that are not worth downloading are rejected first from their catalogue cloud cover
and their browse images (:func:`triage`).  Over interior ice pass ``--no-triage``: both rules
are set on coastal ice and both fail over smooth snow, the browse one by preferring the cloudy
passes.  ``--no-browse`` and ``--no-catalogue`` turn off one rule each.

Overpasses already cached are skipped, so a stopped run can be restarted.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# GDAL finds proj.db only through PROJ_DATA, which conda activation sets; this also runs unactivated.
os.environ.setdefault("PROJ_DATA", str(Path(sys.prefix) / "share" / "proj"))

ROI_FILE = Path(__file__).with_name("greenland_ROI_polys.geojson")
RESULTS = Path("results")
EPSG = 3413
RES = 30.0          # m
N_LW = 32           # largest scale in pixels: 1.92 km windows, five octave bands from 60-120 m
DEC = 8             # output cells every 240 m
PAD = N_LW * RES    # half a window, so cells inside the polygon are never cut by the grid edge
MIN_SUN = 10.0      # deg
MIN_COVER = 0.5     # share of the polygon an overpass must reach to be cached
# Astronomical spring and summer, equinox to equinox.
SEASONS = {2015: ("2015-03-20", "2015-09-23"), 2016: ("2016-03-20", "2016-09-22"),
           2017: ("2017-03-20", "2017-09-22"), 2018: ("2018-03-20", "2018-09-23"),
           2019: ("2019-03-20", "2019-09-23"), 2020: ("2020-03-20", "2020-09-22"),
           2021: ("2021-03-20", "2021-09-22"), 2022: ("2022-03-20", "2022-09-23"),
           2023: ("2023-03-20", "2023-09-23"), 2024: ("2024-03-20", "2024-09-22"),
           2025: ("2025-03-20", "2025-09-22"), 2026: ("2026-03-20", "2026-09-23")}
BANDS = {"red": "B4", "green": "B3", "blue": "B2"}
S3 = "s3://usgs-landsat/collection02/level-1/standard/oli-tirs"


# ------------------------------------------------------------------ the ROI and its grid
@lru_cache
def polygon(name: str):
    """The named polygon from ROI_FILE, in EPSG:3413."""
    from shapely.geometry import shape
    for f in json.loads(ROI_FILE.read_text())["features"]:
        if f["properties"]["name"] == name:
            return shape(f["geometry"])
    raise KeyError(f"{name} not in {ROI_FILE.name}")


@lru_cache
def grid(name: str):
    """``(bbox, transform, shape)`` of the padded 30 m grid, edges on multiples of RES."""
    from affine import Affine
    x0, y0, x1, y1 = polygon(name).bounds
    x0, y0 = np.floor((x0 - PAD) / RES) * RES, np.floor((y0 - PAD) / RES) * RES
    x1, y1 = np.ceil((x1 + PAD) / RES) * RES, np.ceil((y1 + PAD) / RES) * RES
    shp = (int(round((y1 - y0) / RES)), int(round((x1 - x0) / RES)))
    return (x0, y0, x1, y1), Affine(RES, 0, x0, 0, -RES, y1), shp


def configure(roi_file=None, seasons=None, results=None) -> None:
    """Point this module at another polygon file, list of seasons or results folder."""
    global ROI_FILE, SEASONS, RESULTS
    if roi_file is not None:
        ROI_FILE = Path(roi_file)
    if seasons is not None:
        SEASONS = dict(seasons)
    if results is not None:
        RESULTS = Path(results)
    polygon.cache_clear()
    grid.cache_clear()


def pool(workers: int) -> ProcessPoolExecutor:
    """A process pool whose workers see this module's ROI_FILE, SEASONS and RESULTS as they are now.

    The notebook sets those by assignment.  A worker forked from it inherits them, but under the
    'spawn' and 'forkserver' start methods -- the defaults on macOS and Windows, and on Linux
    from Python 3.14 -- a worker starts from a fresh import and would see this file's defaults.
    """
    return ProcessPoolExecutor(workers, initializer=configure,
                               initargs=(Path(ROI_FILE).resolve(), SEASONS, Path(RESULTS).resolve()))


def cache_dir(name: str) -> Path:
    return RESULTS / name.lower() / "cache"


def inventory_file(name: str) -> Path:
    return RESULTS / name.lower() / "inventory.csv"


# ------------------------------------------------------------------ inventory
def inventory(name: str, seasons=None) -> pd.DataFrame:
    """One row per overpass (sensor, date, path) in *seasons* (default: all SEASONS), with its sun angles and cover."""
    import pystac_client
    from pyproj import Transformer
    from pystac_client.stac_api_io import StacApiIO
    from shapely.geometry import shape
    from shapely.ops import transform, unary_union
    from urllib3.util.retry import Retry

    roi = polygon(name)
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, EPSG, always_xy=True)
    geo = transform(to_ll.transform, roi).__geo_interface__
    retry = Retry(total=8, backoff_factor=2, status_forcelist=[500, 502, 503, 504], allowed_methods=None)
    usgs = pystac_client.Client.open("https://landsatlook.usgs.gov/stac-server",
                                     stac_io=StacApiIO(max_retries=retry))
    rows = []
    for year in seasons or SEASONS:
        t0, t1 = SEASONS[year]
        for it in usgs.search(collections=["landsat-c2l1"], intersects=geo, datetime=f"{t0}/{t1}",
                              query={"platform": {"in": ["LANDSAT_8", "LANDSAT_9"]}}).items():
            p = it.properties
            rows.append(dict(sensor=it.id[:4], id=it.id, date=it.datetime, path=it.id[10:13], row=it.id[13:16],
                             level=it.id[5:9], geom=transform(to_ps.transform, shape(it.geometry)),
                             cc=p.get("eo:cloud_cover"), sun_el=p.get("view:sun_elevation"),
                             sun_az=p.get("view:sun_azimuth"), season=year,
                             key=f"{it.id[:4]} {it.datetime:%Y-%m-%d} p{it.id[10:13]}"))
    df = pd.DataFrame(rows).drop_duplicates("id")
    groups = []
    for key, g in df.groupby("key"):
        groups.append(dict(key=key, sensor=g.sensor.iloc[0], date=g.date.min(), season=g.season.iloc[0],
                           path=int(g.path.iloc[0]), rows=";".join(sorted(g.row.unique())), n_scenes=len(g),
                           levels=";".join(sorted(g.level.unique())),
                           roi_cover=unary_union(list(g.geom)).intersection(roi).area / roi.area,
                           catalog_cc=g.cc.median(), sun_el=g.sun_el.mean(), sun_az=g.sun_az.mean(),
                           ids=";".join(sorted(g.id))))
    inv = pd.DataFrame(groups).sort_values("date").reset_index(drop=True)
    inv["ascending"] = inv.rows.str.split(";").str[0].astype(int) > 122    # WRS-2 night side
    # The night-side paths (79-83 here) see the ice by a sun 6-12 deg up in the north-west, against
    # ~20-40 deg in the south on the daytime paths (11-15): shading flips, so they are left out.
    inv["use"] = ((inv.roi_cover >= MIN_COVER) & (inv.sun_el >= MIN_SUN) & ~inv.ascending
                  & ~inv.levels.str.contains("L1GS"))
    return inv


# ------------------------------------------------------------------ one overpass
def s3_href(scene_id: str, band: str) -> str:
    """'LC08_L1TP_011009_20200704_..._T1', 'B4' -> its COG in the usgs-landsat bucket (GDAL path)."""
    path, row, year = scene_id[10:13], scene_id[13:16], scene_id[17:21]
    return f"/vsis3/{S3[5:]}/{year}/{path}/{row}/{scene_id}/{scene_id}_{band}.TIF"


def warp(ids: list[str], band: str, name: str, resampling: str) -> np.ndarray:
    """One band of an overpass's scenes, mosaicked and warped onto the grid (0 = no data)."""
    from osgeo import gdal
    gdal.UseExceptions()
    bbox, _, shp = grid(name)
    opts = dict(AWS_REQUEST_PAYER="requester", AWS_NO_SIGN_REQUEST="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
    for k, v in opts.items():
        gdal.SetConfigOption(k, v)
    ds = gdal.Warp("", [s3_href(i, band) for i in ids], format="MEM", dstSRS=f"EPSG:{EPSG}",
                   outputBounds=bbox, width=shp[1], height=shp[0], resampleAlg=resampling,
                   srcNodata=0, dstNodata=0, outputType=gdal.GDT_UInt16, multithread=True)
    return ds.GetRasterBand(1).ReadAsArray()


# ------------------------------------------------------------------ triage, before downloading
# A band is ~90 MB and an overpass ~45 s; the browse JPEG beside it in the same bucket is 51 kB
# and 0.3 s, at 256 m a pixel.  That is too coarse to say which ground is clear, but ample to
# say that nothing here is worth 90 MB.  Two rules, both set so that they reject only what the
# full test would have thrown away anyway (measured over Umiamako 2023-24, 179 passes: together
# they reject 37% and lose none of the 57 usable images, nor any of the 68 reference images):
#
# - the catalogue's own cloud cover, which costs nothing since it is already in the inventory.
#   It describes the whole 180 km scene rather than the box, so it cannot say that a pass IS
#   clear here -- but no pass it calls more than 80% cloudy has ever been usable over the box,
#   with the worst kept one at 47.7% over the 784-pass record.
# - the texture of the browse image over the box, against the most textured browse within a
#   month.  Relative, not absolute, because the browse stretch is not calibrated: this is the
#   same idea as the classifier's own anchor rule, one resolution coarser.  The cut is set well
#   below where it starts to bite: over those 179 passes the least textured usable image sat at
#   0.41 of the best nearby, and 0.45 would have cost four of them, so 0.30 buys a margin for
#   the price of about five percentage points of rejection.
#
# KNOWN LIMIT of the browse rule: it weakens as the surface smooths, because it is a texture
# measurement and smooth snow has little.  Measured over the demo box, cloud drops the texture
# of the roughest ground by 7.5 times the clear-day scatter but of the smoothest by only 3.0;
# and the rule's rank correlation with the full verdict falls from 0.80 over a 24 km box that is
# all glacier to 0.53 over a 60 km box of which 30% is snow the classifier will not judge at
# all.  Over an interior ice-sheet box, expect it to say little: pass --no-browse there and let
# the catalogue cut, which makes no texture assumption and held at 0.82 on both boxes, do the
# work.  A reference-based browse score seeded from the catalogue's own clear passes held at
# 0.72 on the smooth box and is the thing to try if this is ever needed inland.
BROWSE_CC = 80.0         # reject a pass the catalogue calls at least this cloudy
BROWSE_REL = 0.30        # reject a pass whose browse texture is below this share of the best nearby
BROWSE_DAYS = 30         # ... within this many days
BROWSE_STEP = 250.0      # m between sample points: the browse pixel is ~256 m
BROWSE_EDGE = 4          # browse pixels (~1 km) left out along a scene boundary: see browse_texture


def _vsi_bytes(path: str) -> bytes | None:
    """Read a whole small file from the requester-pays bucket, or None if it is not there."""
    from osgeo import gdal
    gdal.UseExceptions()
    with gdal.config_options({"AWS_REQUEST_PAYER": "requester", "AWS_NO_SIGN_REQUEST": "NO",
                              "CPL_LOG": "/dev/null"}):
        f = gdal.VSIFOpenL(path, "rb")
        if f is None:
            return None
        try:
            gdal.VSIFSeekL(f, 0, 2)
            n = gdal.VSIFTellL(f)
            gdal.VSIFSeekL(f, 0, 0)
            return gdal.VSIFReadL(1, n, f)
        finally:
            gdal.VSIFCloseL(f)


def browse_grid(name: str):
    """Points on the ROI box at which the browse images are sampled, in the ROI's projection."""
    x0, y0, x1, y1 = polygon(name).bounds
    return np.meshgrid(np.arange(x0 + BROWSE_STEP / 2, x1, BROWSE_STEP),
                       np.arange(y1 - BROWSE_STEP / 2, y0, -BROWSE_STEP))


def browse_rgb(ids: str, name: str, trim: int = 0) -> np.ndarray:
    """An overpass's browse JPEGs in colour, sampled on :func:`browse_grid`: (ny, nx, 3), 0-255, NaN where none.

    The scenes of one overpass are stitched first come, first served, and a JPEG's fill is not
    exactly 0 near its edge: compression leaves a band of values 1-20 there, which wins over the
    next scene's real data and draws a dark seam across the box, where :func:`browse_texture`'s
    edge erosion cannot see it (nothing is missing).  *trim* > 0 drops that many browse pixels
    off each scene's own fill edge before stitching.  It is off in :func:`triage`: at Umiamako it
    moves the rank correlation only from 0.84 to 0.86 (6 px), see
    gl_water_workflow/triage_examples.py.
    """
    import io
    import json

    from PIL import Image
    from pyproj import Transformer
    from scipy import ndimage as ndi

    X, Y = browse_grid(name)
    rgb = np.full(X.shape + (3,), np.nan, "float32")
    for pid in ids.split(";"):
        p, r, y = pid[10:13], pid[13:16], pid[17:21]
        base = f"/vsis3/{S3[5:]}/{y}/{p}/{r}/{pid}/{pid}"
        jpg, meta = _vsi_bytes(base + "_thumb_large.jpeg"), _vsi_bytes(base + "_stac.json")
        if jpg is None or meta is None:
            continue
        d = json.loads(meta)["properties"]
        T, shape, epsg = d["proj:transform"], d["proj:shape"], d["proj:epsg"]
        im = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype="float32")
        valid = im.mean(-1) > 0                                            # 0 is the scene's fill
        if trim:
            valid = ndi.binary_erosion(ndi.binary_fill_holes(valid), iterations=trim)
        u, v = Transformer.from_crs(EPSG, epsg, always_xy=True).transform(X, Y)
        c = np.round((u - T[2]) / T[0] * (im.shape[1] / shape[1])).astype(int)
        rr = np.round((v - T[5]) / T[4] * (im.shape[0] / shape[0])).astype(int)
        ok = (c >= 0) & (c < im.shape[1]) & (rr >= 0) & (rr < im.shape[0])
        rc, cc = np.clip(rr, 0, im.shape[0] - 1), np.clip(c, 0, im.shape[1] - 1)
        new = ok & valid[rc, cc] & ~np.isfinite(rgb[..., 0])
        rgb[new] = im[rc[new], cc[new]]
    return rgb


def browse_grey(ids: str, name: str, trim: int = 0) -> np.ndarray:
    """:func:`browse_rgb` as the mean of its three channels: 0-255 grey, NaN where none."""
    return browse_rgb(ids, name, trim).mean(-1)


def browse_texture(args) -> tuple[str, float, float]:
    """``(key, texture, seen)`` of one overpass from its scenes' browse JPEGs.

    *args* is ``(key, ids, name)``, or ``(key, ids, name, trim)`` for :func:`browse_grey`'s *trim*.

    *texture* is the standard deviation of the browse grey values over the box after removing a
    smooth background, on the JPEG's own 0-255 scale; *seen* is the share of the box the browse
    images cover.  NaN when no browse image could be read, which never rejects the overpass.
    """
    from scipy import ndimage as ndi

    key, ids, name, *trim = args
    grey = browse_grey(ids, name, *trim)
    seen = np.isfinite(grey)
    if seen.mean() < 0.5:
        return key, np.nan, float(seen.mean())
    # Measure away from the scene boundary.  A swath edge is a hard dark step, and it carries
    # more contrast than anything on the snow: left in, it reports a cloud deck crossed by one
    # scene edge as the most textured pass of the month.  Eroding 4 browse pixels (~1 km) off
    # the valid area lifts the rank correlation with the full verdict from 0.80 to 0.89.
    m = ndi.binary_erosion(seen, iterations=BROWSE_EDGE)
    if m.mean() < 0.3:
        return key, np.nan, float(seen.mean())
    x = np.where(seen, grey, np.nanmean(grey))
    return key, float(np.std((x - ndi.gaussian_filter(x, 2.0))[m])), float(seen.mean())


def triage(inv: pd.DataFrame, name: str, workers: int = 8, browse: bool = True,
           catalogue: bool = True) -> pd.DataFrame:
    """Add ``skip`` and ``skip_why`` to the inventory: the overpasses not worth downloading.

    Only rows already marked ``use`` are considered, and a row with no evidence is kept.  Both
    rules can be turned off, and over interior ice both should be: see the note above.
    """
    inv = inv.copy()
    inv["skip_why"] = ""
    cand = inv.use.to_numpy() if "use" in inv else np.ones(len(inv), bool)
    if catalogue:
        inv.loc[cand & (inv.catalog_cc > BROWSE_CC), "skip_why"] = f"catalogue cc > {BROWSE_CC:.0f}%"

    if browse:
        todo = inv[cand & (inv.skip_why == "")]
        with pool(workers) as ex:
            got = dict()
            for key, tex, seen in ex.map(browse_texture,
                                         [(r.key, r.ids, name) for r in todo.itertuples()]):
                got[key] = tex
        inv["browse_texture"] = inv.key.map(got)
        t = pd.DatetimeIndex(pd.to_datetime(inv.date, utc=True, format="ISO8601")).asi8 / 86400e9
        tex = inv.browse_texture.to_numpy(dtype=float)
        best = np.array([np.nanmax(np.where(np.abs(t - ti) <= BROWSE_DAYS, tex, np.nan))
                         if np.isfinite(np.where(np.abs(t - ti) <= BROWSE_DAYS, tex, np.nan)).any()
                         else np.nan for ti in t])
        with np.errstate(invalid="ignore"):
            rel = tex / best
        inv["browse_rel"] = rel
        thin = cand & (inv.skip_why == "").to_numpy() & np.isfinite(rel) & (rel < BROWSE_REL)
        inv.loc[thin, "skip_why"] = f"browse texture < {BROWSE_REL:g} x the best within {BROWSE_DAYS} d"

    inv["skip"] = cand & (inv.skip_why != "").to_numpy()
    return inv


def selected(inv: pd.DataFrame) -> pd.DataFrame:
    """The overpasses to download: usable, and not rejected by :func:`triage`."""
    keep = inv.use.to_numpy() if "use" in inv else np.ones(len(inv), bool)
    if "skip" in inv:
        keep = keep & ~inv.skip.fillna(False).to_numpy()
    return inv[keep]


def fetch(key: str, ids: str, sun_el: float, name: str) -> tuple[str, str]:
    """Read one overpass from S3 and cache its frame, QA and red spectra."""
    logging.basicConfig(level=logging.WARNING)
    from cloudFreeImages import fftcloud as fc
    out_f = cache_dir(name) / (key.replace(" ", "_") + ".npz")
    if out_f.exists():
        return key, str(out_f)
    try:
        ids = ids.split(";")
        dn = {b: warp(ids, B, name, "cubic") for b, B in BANDS.items()}
        qa = warp(ids, "QA_PIXEL", name, "near")
        valid = (dn["red"] > 0) & (dn["green"] > 0) & (dn["blue"] > 0)
        gain = 1.0 / np.sin(np.radians(sun_el))
        rgb = np.zeros((3,) + valid.shape, "uint16")
        for i, b in enumerate(BANDS):
            refl = (2e-5 * dn[b].astype("float32") - 0.1) * gain        # C2 L1 reflectance scaling
            rgb[i] = np.where(valid, np.clip(refl * 1e4, 1, 65535), 0)
        red = np.where(valid, rgb[0].astype("float32") / 1e4, 0)
        P = fc.spectra(red, N_LW, dec=DEC, repair=False)[0]
        tmp = out_f.with_suffix(".part.npz")
        np.savez_compressed(tmp, rgb=rgb, qa=np.where(valid, qa, 1).astype("uint16"), P=P.astype("float32"))
        tmp.replace(out_f)
        return key, str(out_f)
    except Exception as exc:                                   # keep going
        return key, f"FAILED: {type(exc).__name__}: {exc}"[:300]


def cell_transform(name: str):
    """Affine of the spectra's 240 m cells (cell (i, j) centred on pixel edge (i DEC, j DEC))."""
    from cloudFreeImages.fftspectra import geometry, output_transform
    return output_transform(grid(name)[1], geometry(N_LW, DEC))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__.splitlines()[0] + "\n\nusage: gl_stack.py <polygon> [workers]")
    name = args[0]
    workers = int(args[1]) if len(args) > 1 else 3
    cache_dir(name).mkdir(parents=True, exist_ok=True)
    bbox, _, shp = grid(name)
    print(f"{name}: grid {shp[1]} x {shp[0]} at {RES:.0f} m, bbox {bbox}", flush=True)
    inv = pd.read_csv(inventory_file(name)) if inventory_file(name).exists() else None
    missing = [y for y in SEASONS if inv is None or y not in set(inv.season)]
    if missing:                                    # seasons added to SEASONS since the last run
        print(f"inventory of {', '.join(map(str, missing))}", flush=True)
        new = inventory(name, missing)
        if inv is not None:
            new["date"] = new.date.astype(str)
            new = pd.concat([inv, new]).sort_values("date").reset_index(drop=True)
        inv = new
        inv.to_csv(inventory_file(name), index=False)
    todo = inv[inv.use]
    print(f"{len(inv)} overpasses, {len(todo)} usable "
          f"({', '.join(f'{y}: {n}' for y, n in todo.groupby('season').size().items())})", flush=True)
    if "--inventory-only" in sys.argv:
        sys.exit()

    if "--no-triage" not in sys.argv and "skip" not in inv:     # ~1 min, saves a third of the download
        print(f"triage of {len(todo)} overpasses on their browse images", flush=True)
        inv = triage(inv, name, workers=max(workers, 8), browse="--no-browse" not in sys.argv,
                     catalogue="--no-catalogue" not in sys.argv)
        inv.to_csv(inventory_file(name), index=False)
        why = inv[inv.skip].skip_why.value_counts()
        print(f"  skipping {int(inv.skip.sum())} of {len(todo)}: "
              f"{'; '.join(f'{n} on {w}' for w, n in why.items()) or 'none'}", flush=True)
    todo = selected(inv)

    todo = todo[[not (cache_dir(name) / (k.replace(" ", "_") + ".npz")).exists() for k in todo.key]]
    print(f"{len(todo)} to fetch with {workers} workers", flush=True)
    n_fail = 0
    with pool(workers) as ex:
        futs = [ex.submit(fetch, r.key, r.ids, r.sun_el, name) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, out = f.result()
            n_fail += out.startswith("FAILED")
            print(f"{i}/{len(futs)} {key}: {out}", flush=True)
    print(f"done, {n_fail} failed", flush=True)
