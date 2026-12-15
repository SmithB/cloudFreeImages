"""Surface-variability rasters from clear panchromatic Landsat images around 1 January.

For each year asked for, every descending Landsat 8/9 overpass within
``--days`` of 1 January of that year whose polygon the FFT cloud test called at
least ``--min-clear`` clear (``clear_frac`` in summary.csv) becomes three 100 m
GeoTIFFs on one grid; if no overpass reaches the bar, the year's single clearest
one is used and the shortfall is printed.

- ``<overpass>_mean.tif``: the local mean of the 15 m pan band B8 under a
  Gaussian of sigma 200 m;
- ``<overpass>_rms.tif``: the RMS about that local mean under the same
  Gaussian -- the Gaussian-weighted local standard deviation::

      m   = G * I
      rms = sqrt( G * I^2  -  (G * I)^2 )

  so the two files are the first two local moments, and rms^2 + m^2 gives back
  G * I^2.  Being about the mean at the centre, rms includes any slope across
  the window: a ramp of gradient a adds a*sigma.  High-passing first (RMS of
  I - G*I) would drop the ramp but is not what is written here;
- ``<overpass>_clear.tif``: the FFT test's call for each 480 m cell of
  ``classify.npz``, sampled onto the same grid (1 clear, 0 cloud, 255 no call).
  The rms and mean are *not* masked by it.

I is top-of-atmosphere reflectance **without** the sun-elevation correction,
``REFLECTANCE_MULT_BAND_8 * DN + REFLECTANCE_ADD_BAND_8`` from each scene's
MTL (2e-5 and -0.1 for every Collection 2 OLI scene so far).  Both rasters
therefore scale with sin(sun elevation), to first order; their ratio does not.
Dividing by sin(SUN_ELEVATION) gives the sun-corrected reflectance.

The kernel is applied at the native 15 m as a normalised convolution over
non-fill pixels (DN > 0); a cell is written only where at least ``MIN_WEIGHT``
of the kernel's weight fell on data, else it is NaN.  The smoothed fields are
then sampled bilinearly at the 100 m cell centres.  A 200 m Gaussian passes
exp(-2 pi^2 sigma^2 k^2) = 3e-9 of the power at the 100 m grid's Nyquist, so
nothing aliases.  The 15 m grid sits on Landsat's own pan phase
(``roi_scalemap.pan_grid``), so the DN are not resampled before smoothing.

Grid: EPSG:3031, 100 m cells with edges on multiples of 100 m, covering the
polygon's bounds.  Every image is on the same grid, so they stack and
difference directly.

Attributes, as GDAL metadata in every file:

- ``SUN_ELEVATION``, ``SUN_AZIMUTH``: degrees, at the polygon's centroid at the
  moment the overpass crossed it, from the NOAA solar calculator (Meeus);
  azimuth is clockwise from true north.  The MTL's own values are for each
  scene's centre, 1-3 deg apart between the two scenes of one overpass, so
  they are kept too, as ``SCENE_SUN_ELEVATION`` / ``SCENE_SUN_AZIMUTH``
  (one per scene, ';'-separated).
- ``SUN_AZIMUTH_GRID``: the same direction clockwise from the grid's +y axis,
  which is the angle a hillshade of this raster needs.
- the overpass, product ids, acquisition time, the kernel, the reflectance
  coefficients and the FFT test's clear shares.

Run from notebooks/ (pan bands not yet cached are fetched from S3, ~20 s each):

    python roi_surface_rms.py Crosson 2021 2022 2025
    python roi_surface_rms.py Crosson 2023 --days 45 --min-clear 0.95

Writes results/<roi>/surface_rms/<year>/<overpass>_{mean,rms,clear}.tif,
results/<roi>/surface_rms/index.csv, and the contact sheets sheet_rms.png and
sheet_mean.png beside it.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import roi_fft as rf

SIGMA = 200.0           # m, the Gaussian's standard deviation
OUT_RES = 100.0         # m, the output cell size
DAYS = 61               # half-width of the date window: 1 January +- 2 months
MIN_CLEAR = 0.9         # least share of the polygon the FFT test called clear
FAMILY = "descending"   # the ascending passes are a 5-9 deg sun from the south: another illumination
MIN_WEIGHT = 0.9        # least share of the kernel's weight on data for a cell to be written
TRUNCATE = 4.0          # the kernel is cut at 4 sigma
CLEAR, CLOUD, NO_CALL = 1, 0, 255


# ------------------------------------------------------------------ which images
def picks(name: str, year: int, days: float = DAYS, min_clear: float = MIN_CLEAR) -> pd.DataFrame:
    """The clear overpasses within *days* of 1 January *year*, clearest first.

    Falls back to the single clearest overpass in the window when none reaches
    *min_clear*, so every year asked for gets at least one image.
    """
    tab = pd.read_csv(rf.RESULTS / name.lower() / "summary.csv", parse_dates=["date"])
    when = pd.Timestamp(year, 1, 1)
    tab = tab.assign(year=year, days_off=(tab.date - when).dt.days)
    win = tab[(tab.family == FAMILY) & (tab.days_off.abs() <= days)]
    if not len(win):
        raise SystemExit(f"no {FAMILY} overpass within {days:g} days of {when.date()}")
    keep = win[win.clear_frac >= min_clear]
    if not len(keep):
        keep = win.nlargest(1, "clear_frac")
        print(f"  {year}: no overpass reaches {min_clear:.0%} clear; using the clearest, "
              f"{keep.key.iloc[0]} at {keep.clear_frac.iloc[0]:.0%}", flush=True)
    return keep.sort_values("clear_frac", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ metadata and sun
def mtl(product_id: str) -> dict:
    """One scene's MTL.json from the requester-pays usgs-landsat bucket."""
    from osgeo import gdal
    gdal.UseExceptions()
    p, r, y = product_id[10:13], product_id[13:16], product_id[17:21]
    path = (f"/vsis3/usgs-landsat/collection02/level-1/standard/oli-tirs/{y}/{p}/{r}/"
            f"{product_id}/{product_id}_MTL.json")
    with gdal.config_options({"AWS_REQUEST_PAYER": "requester", "AWS_NO_SIGN_REQUEST": "NO",
                              "CPL_LOG": "/dev/null"}):
        f = gdal.VSIFOpenL(path, "rb")
        if f is None:
            raise SystemExit(f"cannot open {path}")
        try:
            gdal.VSIFSeekL(f, 0, 2)
            n = gdal.VSIFTellL(f)
            gdal.VSIFSeekL(f, 0, 0)
            raw = gdal.VSIFReadL(1, n, f)
        finally:
            gdal.VSIFCloseL(f)
    return json.loads(raw)["LANDSAT_METADATA_FILE"]


@lru_cache
def scene_info(product_id: str) -> dict:
    """What one scene's MTL says about time, sun, footprint centre and B8 calibration."""
    from pyproj import Transformer
    m = mtl(product_id)
    ia, pa, rr = m["IMAGE_ATTRIBUTES"], m["PROJECTION_ATTRIBUTES"], m["LEVEL1_RADIOMETRIC_RESCALING"]
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    xy = np.array([to_ps.transform(float(pa[f"CORNER_{c}_LON_PRODUCT"]), float(pa[f"CORNER_{c}_LAT_PRODUCT"]))
                   for c in ("UL", "UR", "LL", "LR")])
    return dict(id=product_id,
                time=pd.Timestamp(f"{ia['DATE_ACQUIRED']} {ia['SCENE_CENTER_TIME'].rstrip('Z')[:15]}", tz="UTC"),
                sun_el=float(ia["SUN_ELEVATION"]), sun_az=float(ia["SUN_AZIMUTH"]),
                x=xy[:, 0].mean(), y=xy[:, 1].mean(),
                mult=float(rr["REFLECTANCE_MULT_BAND_8"]), add=float(rr["REFLECTANCE_ADD_BAND_8"]),
                level=m["PRODUCT_CONTENTS"]["PROCESSING_LEVEL"],
                saturation_b8=ia.get("SATURATION_BAND_8", ""),
                earth_sun_au=float(ia["EARTH_SUN_DISTANCE"]))


def sun_position(t_utc, x: float, y: float) -> tuple[float, float]:
    """(elevation, azimuth) in degrees at EPSG:3031 (x, y): the NOAA solar calculator (Meeus).

    Geometric elevation, no refraction, as in the MTL; azimuth clockwise from
    true north.  The short Fourier-series form in
    ``fft_reference_options.solar_elevation`` was tried first and is 0.05-0.33
    deg off the MTL in elevation over Nov-Feb (one bias for both scenes of an
    overpass, so its declination); this agrees with the MTL to a few hundredths.
    """
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(3031, 4326, always_xy=True).transform(x, y)
    t = pd.Timestamp(t_utc).tz_convert("UTC")
    hr = t.hour + t.minute / 60 + (t.second + t.microsecond / 1e6) / 3600
    jc = (t.tz_convert(None).to_julian_date() - 2451545.0) / 36525.0
    rad = np.radians
    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    c = (np.sin(rad(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
         + np.sin(rad(2 * m)) * (0.019993 - 0.000101 * jc) + np.sin(rad(3 * m)) * 0.000289)
    om = 125.04 - 1934.136 * jc
    lam = l0 + c - 0.00569 - 0.00478 * np.sin(rad(om))
    eps = (23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
           + 0.00256 * np.cos(rad(om)))
    dec = np.arcsin(np.sin(rad(eps)) * np.sin(rad(lam)))
    yy = np.tan(rad(eps / 2)) ** 2
    eqt = 4 * np.degrees(yy * np.sin(2 * rad(l0)) - 2 * e * np.sin(rad(m))
                         + 4 * e * yy * np.sin(rad(m)) * np.cos(2 * rad(l0))
                         - 0.5 * yy ** 2 * np.sin(4 * rad(l0)) - 1.25 * e ** 2 * np.sin(2 * rad(m)))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    el = np.degrees(np.arcsin(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)))
    az = (np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180) % 360
    return float(el), float(az)


def grid_north(x: float, y: float) -> float:
    """Clockwise angle (deg) from the grid's +y axis to true north at EPSG:3031 (x, y)."""
    from pyproj import Transformer
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    lon, lat = to_ll.transform(x, y)
    xn, yn = to_ps.transform(lon, lat + 1e-4)
    xe, ye = to_ps.transform(lon + 1e-4, lat)
    north = np.degrees(np.arctan2(xn - x, yn - y))
    east = np.degrees(np.arctan2(xe - x, ye - y))
    if abs(((east - north) % 360) - 90) > 0.5:                  # the map must not be mirrored
        raise SystemExit(f"east is {(east - north) % 360:.1f} deg clockwise of north on the grid, not 90")
    return float(north % 360)


def overpass_sun(name: str, scenes: list[dict]) -> dict:
    """Sun at the polygon's centroid when the overpass crossed it, plus the scenes' own values.

    The crossing time is the scene-centre time of the scene whose footprint
    centre is nearest the centroid: the ground track takes ~24 s a scene, and
    the sun moves ~0.1 deg in that time, so the choice hardly matters.
    """
    c = rf.polygon(name).centroid
    near = min(scenes, key=lambda s: np.hypot(s["x"] - c.x, s["y"] - c.y))
    el, az = sun_position(near["time"], c.x, c.y)
    return dict(sun_el=el, sun_az=az, sun_az_grid=(az + grid_north(c.x, c.y)) % 360,
                time=near["time"], centroid=(c.x, c.y))


# ------------------------------------------------------------------ the pan band
def s3_band(product_id: str, band: str = "B8") -> str:
    p, r, y = product_id[10:13], product_id[13:16], product_id[17:21]
    return (f"/vsis3/usgs-landsat/collection02/level-1/standard/oli-tirs/{y}/{p}/{r}/"
            f"{product_id}/{product_id}_{band}.TIF")


def cache_pan_s3(name: str, key: str) -> Path:
    """``roi_rift_label.cache_pan`` without the catalogue: B8 straight from the bucket's own keys.

    ``download_scenes_mosaic`` finds a scene's files through STAC, and
    LandsatLook's STAC has dropped some Antarctic scenes the bucket still holds
    (LC09 2021-12-23 p007, rows 113 and 114, gone by November 2026; same date,
    rows 046/047 are still listed).  This warps the same files with the same
    options -- same bounds and 15 m grid, nodata 0, bilinear, scenes in the
    inventory's order -- so the cache is what ``cache_pan`` would have written;
    run on an overpass it did cache, it gives identical DN.
    """
    import shutil
    import tempfile

    import rasterio
    from osgeo import gdal

    import roi_rift_label as rl
    import roi_scalemap as rs
    gdal.UseExceptions()
    f = rl.pan_file(name, key)
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    bbox, _, _ = rs.pan_grid(name)
    srcs = [s3_band(i) for i in inv.ids[key].split(";")]
    tmp = Path(tempfile.mkdtemp(prefix="roi_surface_rms_"))
    try:
        with gdal.config_options({"AWS_REQUEST_PAYER": "requester", "AWS_NO_SIGN_REQUEST": "NO",
                                  "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}):
            opts = gdal.WarpOptions(format="GTiff", outputBounds=bbox, dstSRS="EPSG:3031",
                                    xRes=rs.PAN_RES, yRes=rs.PAN_RES, srcNodata=0, dstNodata=0,
                                    resampleAlg="bilinear", creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
                                    multithread=True)
            ds = gdal.Warp(str(tmp / "pan.tif"), srcs, options=opts)
            ds = None
        with rasterio.open(tmp / "pan.tif") as s:
            dn, tr = s.read(1), s.transform
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix(".part.npz")
    np.savez_compressed(part, dn=dn.astype("uint16"), transform=np.array([tr.a, tr.b, tr.c, tr.d, tr.e, tr.f]))
    part.replace(f)
    return f


def pan(name: str, key: str):
    """``(dn, transform)`` of one overpass's 15 m pan band over the ROI, cached."""
    import roi_rift_label as rl
    if not rl.pan_file(name, key).exists():
        try:
            rl.cache_pan(name, key)
        except KeyError:                                   # no STAC item for a scene: read S3 directly
            print(f"  {key}: not in the STAC catalogue; reading B8 from the S3 keys", flush=True)
            cache_pan_s3(name, key)
    return rl.load_pan(name, key)


# ------------------------------------------------------------------ grid and moments
@lru_cache
def out_grid(name: str, res: float = OUT_RES):
    """``(transform, shape, xc, yc)`` of the output grid: res-m cells on multiples of res over the polygon."""
    from affine import Affine
    x0, y0, x1, y1 = rf.polygon(name).bounds
    x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
    x1, y1 = np.ceil(x1 / res) * res, np.ceil(y1 / res) * res
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    xc = x0 + res * (np.arange(nx) + 0.5)
    yc = y1 - res * (np.arange(ny) + 0.5)
    return Affine(res, 0, x0, 0, -res, y1), (ny, nx), xc, yc


def moments(dn: np.ndarray, T, mult: float, add: float, xc, yc, sigma: float = SIGMA,
            min_weight: float = MIN_WEIGHT):
    """``(mean, rms, weight)`` of TOA reflectance under a Gaussian, sampled at the cell centres.

    Normalised convolution: the reflectance is centred on its median before
    squaring and kept in float64, so G*I^2 - (G*I)^2 does not lose the
    variance to cancellation (I ~ 0.4, rms ~ 0.003).
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    res = T.a
    s = sigma / res
    ok = dn > 0
    refl = mult * dn[ok].astype("float64") + add
    c = float(np.median(refl))
    x = np.zeros(dn.shape, "float64")
    x[ok] = refl - c
    del refl
    kw = dict(sigma=s, mode="constant", cval=0.0, truncate=TRUNCATE)
    # cell centres -> fractional pixel indices (index j is the centre of pixel j)
    cols = (xc - T.c) / res - 0.5
    rows = (yc - T.f) / T.e - 0.5
    R, C = np.meshgrid(rows, cols, indexing="ij")
    at = np.array([R.ravel(), C.ravel()])

    def smooth_at(a):
        g = gaussian_filter(a, **kw)
        return map_coordinates(g, at, order=1, mode="constant", cval=0.0).reshape(R.shape)

    w = smooth_at(ok.astype("float64"))
    s1 = smooth_at(x)
    np.multiply(x, x, out=x)
    s2 = smooth_at(x)
    del x
    good = w >= min_weight
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = s1 / w
        var = s2 / w - m1 ** 2
    mean = np.where(good, c + m1, np.nan)
    rms = np.where(good, np.sqrt(np.maximum(var, 0.0)), np.nan)
    return mean.astype("float32"), rms.astype("float32"), w.astype("float32")


def clear_map(name: str, key: str, xc, yc) -> np.ndarray:
    """The FFT test's call for each output cell: CLEAR, CLOUD or NO_CALL (uint8)."""
    from affine import Affine
    k = np.load(rf.RESULTS / name.lower() / "classify.npz", allow_pickle=True)
    i = int(np.flatnonzero(k["keys"] == key)[0])
    clear = k["clear"][i].copy()
    has = np.isfinite(k["dep"][i])
    T = Affine.from_gdal(*k["transform"])               # roi_classify stores it in GDAL order
    X, Y = np.meshgrid(xc, yc)
    c = np.floor((X - T.c) / T.a).astype(int)
    r = np.floor((Y - T.f) / T.e).astype(int)
    inb = (r >= 0) & (r < clear.shape[0]) & (c >= 0) & (c < clear.shape[1])
    out = np.full(X.shape, NO_CALL, "uint8")
    rr, cc = r[inb], c[inb]
    out[inb] = np.where(has[rr, cc], np.where(clear[rr, cc], CLEAR, CLOUD), NO_CALL)
    return out


# ------------------------------------------------------------------ one overpass
def out_dir(name: str) -> Path:
    return rf.RESULTS / name.lower() / "surface_rms"


def stem(row) -> str:
    return row.key.replace(" ", "_")


def one(name: str, row, sigma: float = SIGMA, min_weight: float = MIN_WEIGHT) -> dict:
    """Write one overpass's mean, rms and clear rasters; return its index row."""
    import time

    import rasterio
    from rasterio.crs import CRS

    t0 = time.time()
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    ids = inv.ids[row.key].split(";")
    scenes = [scene_info(i) for i in ids]
    mult, add = {s["mult"] for s in scenes}, {s["add"] for s in scenes}
    if len(mult) > 1 or len(add) > 1:
        raise SystemExit(f"{row.key}: scenes disagree on the B8 coefficients {mult} {add}")
    mult, add = mult.pop(), add.pop()
    sun = overpass_sun(name, scenes)

    dn, T = pan(name, row.key)
    n_sat = int((dn == 65535).sum())
    Tout, shp, xc, yc = out_grid(name)
    mean, rms, w = moments(dn, T, mult, add, xc, yc, sigma, min_weight)
    del dn
    clear = clear_map(name, row.key, xc, yc)

    here = out_dir(name) / str(row.year)
    here.mkdir(parents=True, exist_ok=True)
    common = dict(
        ROI=name, OVERPASS=row.key, SENSOR=row.sensor, WRS_PATH=str(int(row.path)),
        PRODUCT_IDS=";".join(ids), PROCESSING_LEVEL=";".join(sorted({s["level"] for s in scenes})),
        ACQUISITION_TIME_UTC=sun["time"].strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        TARGET_DATE=f"{row.year}-01-01", DAYS_FROM_TARGET=str(int(row.days_off)),
        SUN_ELEVATION=f"{sun['sun_el']:.3f}", SUN_AZIMUTH=f"{sun['sun_az']:.3f}",
        SUN_AZIMUTH_GRID=f"{sun['sun_az_grid']:.3f}",
        SUN_ANGLES_AT=(f"polygon centroid x={sun['centroid'][0]:.0f} y={sun['centroid'][1]:.0f} "
                       f"(EPSG:3031) at ACQUISITION_TIME_UTC; NOAA solar calculator (Meeus), geometric, no refraction; "
                       f"SUN_AZIMUTH clockwise from true north, SUN_AZIMUTH_GRID clockwise from grid +y"),
        SCENE_SUN_ELEVATION=";".join(f"{s['sun_el']:.4f}" for s in scenes),
        SCENE_SUN_AZIMUTH=";".join(f"{s['sun_az']:.4f}" for s in scenes),
        SCENE_SUN_ANGLES_AT="each scene's centre, from its MTL (SUN_ELEVATION, SUN_AZIMUTH)",
        EARTH_SUN_DISTANCE_AU=f"{np.mean([s['earth_sun_au'] for s in scenes]):.6f}",
        BAND="B8 panchromatic, 15 m",
        UNITS="TOA reflectance, not corrected for sun elevation",
        REFLECTANCE=f"{mult:g} * DN + {add:g} (REFLECTANCE_MULT_BAND_8, REFLECTANCE_ADD_BAND_8)",
        SIGMA_M=f"{sigma:g}", KERNEL=f"Gaussian, sigma {sigma:g} m, truncated at {TRUNCATE:g} sigma, "
                                    f"applied at 15 m as a normalised convolution over DN > 0",
        MIN_WEIGHT=f"{min_weight:g}",
        RESAMPLING="smoothed 15 m fields sampled bilinearly at the 100 m cell centres",
        SATURATED_PIXELS=str(n_sat),
        FFT_CLEAR_FRAC_POLYGON=f"{row.clear_frac:.3f}", FFT_CLEAR_RIFT_ZONE=f"{row.clear_rift_zone:.3f}",
        SOURCE="notebooks/roi_surface_rms.py (cloudFreeImages)")

    def write(arr, what, desc, extra, dtype="float32", nodata=np.nan):
        dst = here / f"{stem(row)}_{what}.tif"
        part = dst.with_suffix(".part.tif")
        with rasterio.open(part, "w", driver="GTiff", height=shp[0], width=shp[1], count=1, dtype=dtype,
                           crs=CRS.from_epsg(3031), transform=Tout, nodata=nodata, compress="deflate",
                           predictor=3 if dtype == "float32" else 2, tiled=True,
                           blockxsize=256, blockysize=256) as out:
            out.write(arr.astype(dtype), 1)
            out.set_band_description(1, desc)
            out.update_tags(**common, QUANTITY=what, **extra)
            if dtype == "float32":
                out.set_band_unit(1, "reflectance")
        part.replace(dst)
        return dst

    write(mean, "mean", f"local mean TOA reflectance, Gaussian sigma {sigma:g} m",
          dict(DEFINITION="m = G*I, I = TOA reflectance (not sun-corrected), G = the kernel"))
    write(rms, "rms", f"local RMS of TOA reflectance about the local mean, Gaussian sigma {sigma:g} m",
          dict(DEFINITION="rms = sqrt(G*I^2 - (G*I)^2), I = TOA reflectance (not sun-corrected), "
                          "G = the kernel; the Gaussian-weighted local standard deviation"))
    write(clear, "clear", "FFT cloud test, 480 m cells: 1 clear, 0 cloud, 255 no call",
          dict(DEFINITION="classify.npz 'clear' for this overpass, nearest 480 m cell to each 100 m centre; "
                          "the mean and rms are not masked by it"), dtype="uint8", nodata=NO_CALL)

    inside = polygon_mask(name)
    called = inside & (clear != NO_CALL)
    rec = dict(year=row.year, key=row.key, sensor=row.sensor, path=int(row.path), date=row.date.date(),
               days_off=int(row.days_off), time_utc=common["ACQUISITION_TIME_UTC"],
               sun_el=round(sun["sun_el"], 3), sun_az=round(sun["sun_az"], 3),
               sun_az_grid=round(sun["sun_az_grid"], 3),
               scene_sun_el=common["SCENE_SUN_ELEVATION"], scene_sun_az=common["SCENE_SUN_AZIMUTH"],
               catalog_sun_el=row.sun_el, catalog_sun_az=row.sun_az,
               clear_frac=row.clear_frac, clear_rift_zone=row.clear_rift_zone,
               valid_in_polygon=round(float(np.isfinite(rms[inside]).mean()), 4),
               clear_in_polygon=round(float((clear[called] == CLEAR).mean()), 4) if called.any() else np.nan,
               mean_median=round(float(np.nanmedian(mean[inside])), 5),
               rms_median=round(float(np.nanmedian(rms[inside])), 6),
               rms_median_clear=round(float(np.nanmedian(rms[inside & (clear == CLEAR)])), 6),
               saturated=n_sat, level=common["PROCESSING_LEVEL"], ids=common["PRODUCT_IDS"],
               mean_file=f"{row.year}/{stem(row)}_mean.tif", rms_file=f"{row.year}/{stem(row)}_rms.tif",
               clear_file=f"{row.year}/{stem(row)}_clear.tif")
    print(f"  {row.key}: {row.days_off:+d} d, sun {sun['sun_el']:.2f} up az {sun['sun_az']:.2f} "
          f"(grid {sun['sun_az_grid']:.1f}), FFT clear {row.clear_frac:.0%}, median rms {rec['rms_median']:.5f} "
          f"on mean {rec['mean_median']:.4f}, {time.time() - t0:.0f} s", flush=True)
    return rec


@lru_cache
def polygon_mask(name: str) -> np.ndarray:
    from shapely import contains_xy
    _, _, xc, yc = out_grid(name)
    X, Y = np.meshgrid(xc, yc)
    return contains_xy(rf.polygon(name), X, Y)


# ------------------------------------------------------------------ contact sheets
def sheet(name: str, idx: pd.DataFrame, what: str, out: Path, log: bool) -> None:
    """One panel an image, a row a year, one stretch for all, cloudy cells veiled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.patches import Polygon as MplPoly

    home = out_dir(name)
    T, shp, _, _ = out_grid(name)
    ext = (T.c / 1e3, (T.c + T.a * shp[1]) / 1e3, (T.f + T.e * shp[0]) / 1e3, T.f / 1e3)
    inside = polygon_mask(name)
    arrs, veils = [], []
    for r in idx.itertuples():
        with rasterio.open(home / getattr(r, f"{what}_file")) as s:
            a = s.read(1)
        with rasterio.open(home / r.clear_file) as s:
            veils.append(s.read(1) == CLOUD)
        arrs.append(np.log10(a) if log else a)
    pool = np.concatenate([a[inside & np.isfinite(a)] for a in arrs])
    lo, hi = np.percentile(pool, [2, 98])
    years = sorted(idx.year.unique())
    ncol = int(idx.groupby("year").size().max())
    fig, axs = plt.subplots(len(years), ncol, figsize=(3.6 * ncol, 4.4 * len(years)), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    xy = np.array(rf.polygon(name).exterior.coords) / 1e3
    col = {y: 0 for y in years}
    for r, a, v in zip(idx.itertuples(), arrs, veils):
        ax = axs[years.index(r.year), col[r.year]]
        col[r.year] += 1
        ax.axis("on")
        im = ax.imshow(a, extent=ext, cmap="magma" if log else "gray", vmin=lo, vmax=hi, interpolation="nearest")
        veil = np.zeros(v.shape + (4,), "float32")
        veil[..., 1:3] = 1.0                                  # cyan: visible on both grey and magma
        veil[..., 3] = np.where(v & inside, 0.5, 0.0)
        ax.imshow(veil, extent=ext, interpolation="nearest")
        ax.add_patch(MplPoly(xy, closed=True, fill=False, ec="deepskyblue", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r.key}  ({r.days_off:+d} d)\nsun {r.sun_el:.1f} deg up, az {r.sun_az:.1f}\n"
                     f"FFT clear {r.clear_frac:.0%}", fontsize=8)
    cb = fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.6, pad=0.01)
    cb.set_label(("log10 " if log else "") + f"{what}, TOA reflectance (not sun-corrected)")
    fig.suptitle(f"{name}: B8 local {what}, Gaussian sigma {SIGMA:g} m, on {OUT_RES:g} m cells; "
                 f"cyan veil = FFT cloud call", fontsize=11)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, flush=True)


# ------------------------------------------------------------------ check the sun
def check_sun(name: str, rows: pd.DataFrame) -> None:
    """The solar calculator against each MTL's own scene-centre angles; stop if it is off."""
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    worst_el = worst_az = 0.0
    for r in rows.itertuples():
        for i in inv.ids[r.key].split(";"):
            s = scene_info(i)
            el, az = sun_position(s["time"], s["x"], s["y"])
            worst_el = max(worst_el, abs(el - s["sun_el"]))
            worst_az = max(worst_az, abs((az - s["sun_az"] + 180) % 360 - 180))
    print(f"solar position vs MTL at scene centres: worst |d el| {worst_el:.3f} deg, "
          f"|d az| {worst_az:.3f} deg", flush=True)
    if worst_el > 0.05 or worst_az > 0.05:
        raise SystemExit("solar calculator disagrees with the MTL; not writing")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    opts = {"--days": float(DAYS), "--min-clear": MIN_CLEAR}
    for o in opts:
        if o in sys.argv:
            opts[o] = float(sys.argv[sys.argv.index(o) + 1])
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in opts]
    name = args[0] if args else "Crosson"
    years = [int(a) for a in args[1:]] or [2021, 2022, 2025]

    rows = []
    for y in years:
        p = picks(name, y, opts["--days"], opts["--min-clear"])
        print(f"{name} {y}: {len(p)} {FAMILY} overpass(es) within {opts['--days']:g} d of {y}-01-01: "
              + ", ".join(f"{k} ({c:.0%})" for k, c in zip(p.key, p.clear_frac)), flush=True)
        rows.append(p)
    rows = pd.concat(rows, ignore_index=True)
    check_sun(name, rows)

    recs = [one(name, r) for r in rows.itertuples()]
    idx = pd.DataFrame(recs)
    home = out_dir(name)
    # keep the rows of years not re-run this time
    f = home / "index.csv"
    if f.exists():
        old = pd.read_csv(f)
        idx = pd.concat([old[~old.year.isin(years)], idx], ignore_index=True)
    idx["date"] = pd.to_datetime(idx.date).dt.date
    idx = idx.sort_values(["year", "date"]).reset_index(drop=True)
    idx.to_csv(f, index=False)
    print("wrote", f, flush=True)
    sheet(name, idx, "rms", home / "sheet_rms.png", log=True)
    sheet(name, idx, "mean", home / "sheet_mean.png", log=False)
