"""Published surface-damage maps advected onto each of an ROI's clear Landsat images.

Reference geometry for the rift/crevasse work.  The source is Tang et al.
(2026), *A multi-decadal dataset of surface damage on Antarctic ice shelves
(1999-2024)* (https://doi.org/10.5281/zenodo.20425951, CC BY 4.0): one binary
30 m damage map per ice shelf per austral summer, from a U-Net segmentation of
Landsat 7/8/9 RGB.  Crosson is one of its nine shelves, with maps for every
year 1999-2024 except 2005.

Two things have to be dealt with before a map can be laid over one of our
images:

- **It is a different day.**  Each annual map comes from one or more named
  Landsat scenes (``metadata.ods``), and the ice moves 400 m/yr at the median
  and 2 km/yr at the shear margins -- 27 and 133 pixels a year at 15 m.  A map
  six months off is displaced by up to a kilometre.  So the map is *advected*:
  for every cell of the target grid at the image's date, the trajectory is
  integrated **backwards** to the map's date through the ITS_LIVE v2.1 annual
  120 m velocity mosaics (RGI19A, EPSG:3031, anonymous S3), and the damage map
  is sampled there.  Going backwards from the destination, rather than pushing
  the source forwards, is what makes the output dense: every target cell gets a
  value, with no tears or pile-ups where the flow diverges.
- **Advection moves ice, it does not open rifts.**  Crosson's rifts widen over
  the record; that is the signal the detector is meant to find.  Over the weeks
  to months of a typical gap the widening is small next to the translation, but
  it is a real floor on how well an advected map can agree, and it grows with
  the gap.  ``gap_days`` is carried through to every output so a disagreement
  can be read against it.

Seven of Crosson's maps are built from scenes that are *also* our selection's
picks (2013-12-25, 2014-12-12, 2016-01-09, 2018-02-06, 2020-12-12, 2023-12-14,
2025-02-09).  Those need no advection at all and are the controls: whatever
they disagree about is the damage product's own registration and the
segmentation, not the advection.

What the maps are and are not
-----------------------------
They are binary: "crevasses, rifts and heavily fractured areas" in one class.
They do **not** separate rifts from crevasses, which is the thing we actually
want to do, so this is truth for *detection* (did an edge detector find the
fractured ground?) and not for *classification*.  Reported mIoU is 0.845 on the
test set, 0.822 on a held-out shelf.

Run from notebooks/:

    python roi_damage_ref.py Crosson --velocity      # cache ITS_LIVE, once, ~3 min
    python roi_damage_ref.py Crosson                 # advect + figures

Writes results/<roi>/damage_ref/: velocity.npz, pairing.csv, advected/<key>.tif,
overview_*.png and zoom_*.png.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import roi_fft as rf

#: Unpacked Zenodo archive.
SOURCE = Path("downloads/rift_ref/damage/Multi_decadal_Antarctic_ice_shelf_surface_damage_1999_2024")
VEL_TMPL = "its-live-data/velocity_mosaic/v2.1/annual/ITS_LIVE_velocity_120m_RGI19A_{year}_V02.1.nc"
VEL_RES = 120.0         # m, the mosaic's grid
VEL_YEARS = (1984, 2024)  # annual mosaics available; later dates reuse the last one
MARGIN = 4_000.0        # m of velocity grid beyond the ROI, for trajectories that leave it
OUT_RES = 30.0          # m, the damage maps' own resolution -- resampling finer invents nothing
MAX_STEP = 0.25         # yr, the longest Runge-Kutta step taken through the velocity field


def out_dir(name: str) -> Path:
    return rf.RESULTS / name.lower() / "damage_ref"


# ------------------------------------------------------------------ the damage maps
def damage_index(name: str, source: Path = SOURCE) -> pd.DataFrame:
    """One row per annual damage map: its year, source scene dates, and the two rasters.

    ``date`` is the mean of the scene acquisition dates and ``date_spread`` how
    many days they span -- a map merged from scenes a fortnight apart is
    internally smeared by that much ice motion, and three of Crosson's are.
    """
    sheets = pd.read_excel(source / "metadata.ods", engine="odf", sheet_name=None)
    key = next(k for k in sheets if k.replace("_", "").lower() == name.replace("_", "").lower())
    meta = sheets[key]
    meta.columns = [str(c).strip() for c in meta.columns]
    datecol = next(c for c in meta.columns if c.startswith("Image Acquisition Date"))
    rows = []
    for _, r in meta.iterrows():                        # not itertuples: the columns have spaces
        year = r["Year"]
        if not np.isfinite(year):                       # the trailing "Total=" row
            continue
        year = int(year)
        dates = pd.to_datetime([s.strip() for s in str(r[datecol]).split(",")], utc=True)
        d = source / name / str(year)
        full = sorted(d.glob("*_damage.tif"))
        masked = sorted(d.glob("*_damage_map.tif"))
        if not full:
            continue
        rows.append(dict(year=year, date=dates.mean(), date_spread=(dates.max() - dates.min()).days,
                         n_scenes=len(dates), dates=";".join(f"{t:%Y-%m-%d}" for t in dates),
                         full=str(full[0]), masked=str(masked[0]) if masked else ""))
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def pair_picks(name: str, source: Path = SOURCE) -> pd.DataFrame:
    """Each of the ROI's selection picks against the damage map nearest it in time."""
    import roi_scalemap as rs
    picks = rs.overpasses(name, None)
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    picks["date"] = pd.to_datetime(inv.date.reindex(picks.key).values, utc=True, format="ISO8601")
    dmg = damage_index(name, source)
    i = np.abs(picks.date.values[:, None] - dmg.date.values[None, :]).argmin(1)
    out = picks.reset_index(drop=True).join(
        dmg.iloc[i].reset_index(drop=True).add_prefix("dmg_"))
    out["gap_days"] = (out.date - out.dmg_date).dt.total_seconds() / 86400
    out["exact"] = [str(d.date())[:10] in ds for d, ds in zip(out.date, out.dmg_dates)]
    return out


# ------------------------------------------------------------------ velocity
def vel_bbox(name: str) -> tuple[float, float, float, float]:
    b = rf.grid(name)[0]
    return (b[0] - MARGIN, b[1] - MARGIN, b[2] + MARGIN, b[3] + MARGIN)


def build_velocity(name: str, years=None) -> Path:
    """Cache the ITS_LIVE annual vx/vy over the ROI, one layer a year.

    The mosaics are 8.6 GB apiece, so they are opened lazily over S3 and only
    the ROI window is read: ~12 s a year against a download that would not fit.
    Gaps (1% of cells, mostly the shear margins and open water) are filled from
    the nearest valid cell, so a trajectory that strays into one still advances
    rather than stopping dead.
    """
    import s3fs
    import xarray as xr
    from scipy import ndimage as ndi

    years = years or range(VEL_YEARS[0], VEL_YEARS[1] + 1)
    bb = vel_bbox(name)
    fs = s3fs.S3FileSystem(anon=True)
    VX, VY, kept = [], [], []
    for yr in years:
        try:
            ds = xr.open_dataset(fs.open(VEL_TMPL.format(year=yr), block_size=4 << 20),
                                 engine="h5netcdf", chunks={})
            sub = ds[["vx", "vy"]].sel(x=slice(bb[0], bb[2]), y=slice(bb[3], bb[1])).compute()
        except Exception as exc:
            print(f"  {yr}: {type(exc).__name__}: {exc}", flush=True)
            continue
        vx, vy = (sub[v].values.astype("float32") for v in ("vx", "vy"))
        bad = ~(np.isfinite(vx) & np.isfinite(vy))
        if bad.any():                                   # nearest-valid fill
            idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
            vx, vy = vx[tuple(idx)], vy[tuple(idx)]
        VX.append(vx)
        VY.append(vy)
        kept.append(yr)
        print(f"  {yr}: {vx.shape} filled {bad.mean():.3f}, "
              f"speed p50={np.median(np.hypot(vx, vy)):.0f} m/yr", flush=True)
        x0, y0 = float(sub.x[0]), float(sub.y[0])
    f = out_dir(name) / "velocity.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, vx=np.stack(VX), vy=np.stack(VY), years=np.array(kept),
                        x0=x0, y0=y0, res=VEL_RES)
    print(f"wrote {f} ({f.stat().st_size / 1e6:.1f} MB, {len(kept)} years)", flush=True)
    return f


@lru_cache
def velocity(name: str):
    """``(vx, vy, years, x0, y0)`` of the cached annual mosaics; y0 is the *top* row."""
    k = np.load(out_dir(name) / "velocity.npz")
    return k["vx"], k["vy"], k["years"], float(k["x0"]), float(k["y0"])


def _sample(field, X, Y, x0, y0, res):
    """Bilinear sample of a north-up grid at map coordinates, edge-clamped."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(field, [(y0 - Y) / res, (X - x0) / res], order=1, mode="nearest")


def advect(name: str, X, Y, t_from, t_to):
    """Move points from ``t_from`` to ``t_to`` through the annual velocity field.

    Midpoint Runge-Kutta in steps of at most ``MAX_STEP`` years, each step using
    the mosaic of the calendar year it falls in (clamped to what exists, so the
    2025-26 picks run on 2024 velocities -- Crosson's speeds change by a few per
    cent a year, tens of metres over the gaps involved).  Works in either time
    direction: pass ``t_from`` later than ``t_to`` to go backwards.
    """
    vx, vy, years, x0, y0 = velocity(name)
    total = (t_to - t_from).total_seconds() / (365.25 * 86400)
    n = max(1, int(np.ceil(abs(total) / MAX_STEP)))
    dt = total / n
    X, Y = np.asarray(X, "float64").copy(), np.asarray(Y, "float64").copy()
    t = t_from
    for _ in range(n):
        mid = t + pd.Timedelta(days=dt * 365.25 / 2)
        j = int(np.argmin(np.abs(years - mid.year)))
        ux, uy = vx[j], vy[j]
        # midpoint: step half way on the velocity here, then the whole way on the velocity there
        hx = X + 0.5 * dt * _sample(ux, X, Y, x0, y0, VEL_RES)
        hy = Y + 0.5 * dt * _sample(uy, X, Y, x0, y0, VEL_RES)
        X += dt * _sample(ux, hx, hy, x0, y0, VEL_RES)
        Y += dt * _sample(uy, hx, hy, x0, y0, VEL_RES)
        t = t + pd.Timedelta(days=dt * 365.25)
    return X, Y


# ------------------------------------------------------------------ advected damage
def target_grid(name: str):
    """``(xs, ys, transform)`` of the ROI on the damage maps' own 30 m step."""
    from affine import Affine
    b = rf.grid(name)[0]
    nx = int(round((b[2] - b[0]) / OUT_RES))
    ny = int(round((b[3] - b[1]) / OUT_RES))
    xs = b[0] + (np.arange(nx) + 0.5) * OUT_RES
    ys = b[3] - (np.arange(ny) + 0.5) * OUT_RES
    return xs, ys, Affine(OUT_RES, 0, b[0], 0, -OUT_RES, b[3])


def advected_damage(name: str, row) -> tuple[np.ndarray, np.ndarray, dict]:
    """``(damage, shelf, stats)`` of one damage map carried to one pick's date.

    *damage* is bool on the ROI's 30 m grid, *shelf* marks where the source
    product had an effective-ice-shelf value at all (outside it the segmentation
    was not applied, so absence of damage there means nothing).
    """
    import rasterio
    from scipy.ndimage import map_coordinates

    xs, ys, _ = target_grid(name)
    X, Y = np.meshgrid(xs, ys)
    if row.gap_days:
        X0, Y0 = advect(name, X, Y, row.date, row.dmg_date)      # backwards, to the map's day
    else:
        X0, Y0 = X, Y
    d = np.hypot(X0 - X, Y0 - Y)
    stats = dict(disp_median=float(np.median(d)), disp_p95=float(np.percentile(d, 95)),
                 disp_max=float(d.max()))
    out = []
    # The fill matters: in the full-ROI product 255 *is* damage, so anything advected off the
    # edge of the source raster must come back 0, while in the masked product 255 means
    # "outside the effective ice-shelf extent", which is exactly what off-the-edge is.
    for f, cval in ((row.dmg_full, 0), (row.dmg_masked, 255)):
        if not f:
            out.append(None)
            continue
        with rasterio.open(f) as s:
            a = s.read(1)
            T = s.transform
        cols = (X0 - T.c) / T.a - 0.5
        rows_ = (Y0 - T.f) / T.e - 0.5
        out.append(map_coordinates(a, [rows_, cols], order=0, mode="constant", cval=cval))
    full, masked = out
    damage = full == 255                      # full-ROI product: 0 background, 255 damage
    shelf = (masked != 255) if masked is not None else np.ones_like(damage)
    return damage, shelf, stats


def write_advected(name: str, row, damage, shelf):
    import rasterio
    from rasterio.crs import CRS
    _, _, T = target_grid(name)
    f = out_dir(name) / "advected" / (row.key.replace(" ", "_") + ".tif")
    f.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(f, "w", driver="GTiff", height=damage.shape[0], width=damage.shape[1],
                       count=2, dtype="uint8", crs=CRS.from_epsg(3031), transform=T,
                       compress="deflate", tiled=True) as o:
        o.write(damage.astype("uint8"), 1)
        o.write(shelf.astype("uint8"), 2)
        o.set_band_description(1, "damage (advected)")
        o.set_band_description(2, "inside effective ice-shelf extent")
        o.update_tags(overpass=row.key, image_date=f"{row.date:%Y-%m-%d}",
                      damage_year=str(row.dmg_year), damage_dates=row.dmg_dates,
                      gap_days=f"{row.gap_days:.1f}",
                      source="Tang et al. 2026, doi:10.5281/zenodo.20425951, advected on ITS_LIVE v2.1")
    return f


def advection_check(name: str, source: Path = SOURCE) -> pd.DataFrame:
    """Does the advection actually help?  Carry each damage map onto the next one's date.

    This needs nothing but the reference data itself.  For every consecutive
    pair of annual maps, the earlier one is advected forward to the later one's
    date and scored against it, next to the same score with no advection at all.
    Both maps are the same product from the same model, so what is left after
    advection is real change -- rifts that opened, ice that calved -- plus the
    segmentation's own year-to-year noise.  If the advected IoU is not clearly
    better than the unadvected one, the velocity field is not earning its place.
    """
    import rasterio
    from scipy.ndimage import map_coordinates

    dmg = damage_index(name, source)
    dmg = dmg[dmg.year >= 2013].reset_index(drop=True)
    xs, ys, _ = target_grid(name)
    X, Y = np.meshgrid(xs, ys)

    def read(f, Xs, Ys):
        with rasterio.open(f) as s:
            a, T = s.read(1), s.transform
        return map_coordinates(a, [(Ys - T.f) / T.e - 0.5, (Xs - T.c) / T.a - 0.5],
                               order=0, mode="constant", cval=0) == 255

    def iou(a, b):
        u = (a | b).sum()
        return float((a & b).sum() / u) if u else np.nan

    rows = []
    for i in range(len(dmg) - 1):
        a, b = dmg.iloc[i], dmg.iloc[i + 1]
        later = read(b.full, X, Y)
        still = read(a.full, X, Y)                       # earlier map, left where it was
        Xa, Ya = advect(name, X, Y, b.date, a.date)      # back from the later date
        moved = read(a.full, Xa, Ya)
        rows.append(dict(frm=a.year, to=b.year, gap_days=(b.date - a.date).days,
                         disp_median=float(np.median(np.hypot(Xa - X, Ya - Y))),
                         iou_static=iou(still, later), iou_advected=iou(moved, later)))
        print(f"  {a.year}->{b.year} ({rows[-1]['gap_days']:4d} d, "
              f"{rows[-1]['disp_median']:6.0f} m): IoU {rows[-1]['iou_static']:.3f} "
              f"-> {rows[-1]['iou_advected']:.3f}", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def overview(name: str, rows, out, ncol=4):
    """Contact sheet: each pick's cached 120 m image under the advected damage outline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = rf.grid(name)[0]
    xy = np.array(rf.polygon(name).exterior.coords) / 1e3
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 3.6, nrow * 4.4), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for j, r in enumerate(rows.itertuples()):
        ax = axs[j // ncol, j % ncol]
        ax.axis("on")
        img = rf.display_image(name, r.key)
        ext = (b[0] / 1e3, (b[0] + img.shape[1] * rf.RES * rf.DISP) / 1e3,
               (b[3] - img.shape[0] * rf.RES * rf.DISP) / 1e3, b[3] / 1e3)
        lo, hi = np.nanpercentile(img, [2, 98])
        ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1), extent=ext, cmap="gray",
                  interpolation="nearest")
        dm = np.load(out_dir(name) / "npz" / (r.key.replace(" ", "_") + ".npz"))
        de = (b[0] / 1e3, b[2] / 1e3, b[1] / 1e3, b[3] / 1e3)
        veil = np.zeros(dm["damage"].shape + (4,), "float32")
        veil[..., 0] = 1.0
        veil[..., 3] = np.where(dm["damage"], 0.45, 0.0)
        ax.imshow(veil, extent=de, interpolation="nearest")
        ax.plot(xy[:, 0], xy[:, 1], c="deepskyblue", lw=0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        tag = "same scene" if r.exact else f"{r.gap_days:+.0f} d, moved {r.disp_median:.0f} m"
        ax.set_title(f"{r.key}\ndamage {r.dmg_year}: {tag}", fontsize=8)
    fig.suptitle(f"{name}: Tang et al. (2026) 30 m surface damage, advected to each image's date",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=95)
    print("wrote", out, flush=True)


def zoom(name: str, rows, window, out, ncol=3):
    """Native 15 m panchromatic crops with the advected damage boundary drawn on."""
    import logging
    import shutil
    import tempfile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    logging.basicConfig(level=logging.WARNING)
    from cloudFreeImages.downloader import download_scenes_mosaic

    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    x0, y0, x1, y1 = window
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 5.2, nrow * 5.2 * (y1 - y0) / (x1 - x0) * 1.12),
                            squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for j, r in enumerate(rows.itertuples()):
        ax = axs[j // ncol, j % ncol]
        tmp = Path(tempfile.mkdtemp(prefix="roi_damage_"))
        try:
            got = download_scenes_mosaic(inv.ids[r.key].split(";"), bbox=window, bbox_crs=3031,
                                         dst_crs=3031, bands=["pan"], resolution=15.0, out_dir=tmp)
            with rasterio.open(got["pan"]) as s:
                dn = s.read(1)
                bb = s.bounds
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        img = np.where(dn > 0, 2e-5 * dn.astype("float32") - 0.1, np.nan)
        lo, hi = np.nanpercentile(img, [2, 98])
        ax.axis("on")
        ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1),
                  extent=(bb.left / 1e3, bb.right / 1e3, bb.bottom / 1e3, bb.top / 1e3),
                  cmap="gray", interpolation="nearest")
        dm = np.load(out_dir(name) / "npz" / (r.key.replace(" ", "_") + ".npz"))
        b = rf.grid(name)[0]
        xs, ys, _ = target_grid(name)
        ax.contour(xs / 1e3, ys / 1e3, dm["damage"].astype(float), levels=[0.5],
                   colors="red", linewidths=0.7)
        ax.set_xlim(x0 / 1e3, x1 / 1e3)
        ax.set_ylim(y0 / 1e3, y1 / 1e3)
        tag = "same scene, no advection" if r.exact else f"{r.gap_days:+.0f} d, moved {r.disp_median:.0f} m"
        ax.set_title(f"{r.key}  |  damage {r.dmg_year}, {tag}", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{name}: 15 m panchromatic with the advected damage boundary (red)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=110)
    print("wrote", out, flush=True)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Crosson"
    d = out_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    if "--velocity" in sys.argv:
        build_velocity(name)
        sys.exit()

    pairs = pair_picks(name)
    print(f"{name}: {len(pairs)} picks, {pairs.exact.sum()} built from the very same scenes as a "
          f"damage map; gap |days| median {pairs.gap_days.abs().median():.0f}, "
          f"max {pairs.gap_days.abs().max():.0f}", flush=True)
    (d / "npz").mkdir(exist_ok=True)
    stats = []
    for r in pairs.itertuples():
        dm, shelf, st = advected_damage(name, r)
        np.savez_compressed(d / "npz" / (r.key.replace(" ", "_") + ".npz"),
                            damage=dm, shelf=shelf)
        write_advected(name, r, dm, shelf)
        stats.append(st)
        print(f"  {r.key}  <- damage {r.dmg_year} ({r.gap_days:+7.1f} d)  "
              f"moved {st['disp_median']:7.1f} m (p95 {st['disp_p95']:7.1f})  "
              f"damage {dm.mean():.3f}", flush=True)
    pairs = pairs.join(pd.DataFrame(stats))
    pairs.drop(columns=["ids"]).to_csv(d / "pairing.csv", index=False)
    print(f"wrote {d / 'pairing.csv'}", flush=True)

    print("\nadvection check, consecutive damage maps:", flush=True)
    chk = advection_check(name)
    chk.to_csv(d / "advection_check.csv", index=False)
    print(f"median IoU {chk.iou_static.median():.3f} static -> {chk.iou_advected.median():.3f} "
          f"advected; wrote {d / 'advection_check.csv'}", flush=True)

    if "--no-figures" not in sys.argv:
        overview(name, pairs.sort_values("date"), d / "overview.png")
        ctrl = pairs[pairs.exact].sort_values("date")
        far = pairs[~pairs.exact].sort_values("gap_days", key=abs, ascending=False).head(3)
        win = (-1540_000, -605_000, -1515_000, -587_000)      # the rift zone crop
        zoom(name, ctrl.head(3), win, d / "zoom_controls.png")
        zoom(name, far, win, d / "zoom_advected.png")
