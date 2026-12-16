"""ICESat-2 cross-sections of a rift, advected onto the date of a Landsat image.

The reflectance alone cannot say what the bright band beside a rift *is* -- a
sunlit wall, a raised rim, or infill -- and the hand labels are only as good as
that answer.  ATL06-SR settles it by measuring the surface directly.

Two corrections stand between a track and the image:

- **The ice has moved.**  Crosson runs at 400 m/yr at the median and 2 km/yr in
  the shear margins, so a track flown six months from the image is displaced by
  hundreds of metres -- far more than the 10 m posting being asked for.  Every
  photon-derived point is therefore advected from its own acquisition date to
  the image's through the ITS_LIVE annual mosaics, reusing
  :func:`roi_damage_ref.advect`.  Note what this does *not* fix: the rift also
  opens over that interval, and no velocity field models that.  Keep the window
  tight and read any residual disagreement against ``gap_days``.
- **The datum moves too.**  ``h_mean`` is height above the WGS84 ellipsoid, so
  between dates it carries the ocean tide and the inverse barometer -- up to a
  metre or so on a floating shelf -- plus a slowly varying geoid.  None of that
  matters for the *shape* of a 2 km cross-section, and all of it would wreck a
  comparison between tracks, so each profile is levelled by subtracting the
  median height of its own undisturbed ends.

Run from notebooks/::

    python rift_icesat2.py Crosson "LC08 2020-12-12 p007" --months 6

Writes results/<roi>/rift_edges/icesat2_<key>.parquet and the figures beside it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import rift_edge_label as rel
import roi_damage_ref as dr
import roi_fft as rf

RES = 10.0          # m, ATL06-SR posting
LEN = 20.0          # m, extent length the fit is made over
MARGIN = 3_000.0    # m of box beyond the trace, so advection cannot carry a crossing out
NEAR = 500.0        # m; a track is a "crossing" if it comes this close to the trace
WINDOW = 1_200.0    # m either side of the trace shown in a cross-section
ENDS = 800.0        # m; beyond this the profile is taken as undisturbed, for levelling


def out_dir(name: str) -> Path:
    return rf.RESULTS / name.lower() / "rift_edges"


def image_date(name: str, key: str) -> pd.Timestamp:
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    return pd.to_datetime(inv.date[key], utc=True, format="ISO8601")


def query(name: str, key: str, months: float = 6.0, cache: bool = True,
          trace: str | None = None) -> pd.DataFrame:
    """ATL06-SR at 10 m over a traced feature, within +/- *months* of the image.

    *trace* names one entry of traces.geojson; without it the box spans every
    trace in the file, which is only what you want when they are all close
    together.
    """
    tag = f"_{trace.split('|')[-1]}" if trace else ""
    f = out_dir(name) / f"icesat2_{key.replace(' ', '_')}{tag}_{months:g}mo.parquet"
    if cache and f.exists():
        return pd.read_parquet(f)
    import sliderule
    from pyproj import Transformer
    from sliderule import icesat2

    traces = rel.load_traces(name)
    verts = traces[trace] if trace else np.vstack(list(traces.values()))
    x0, y0 = verts.min(0) - MARGIN
    x1, y1 = verts.max(0) + MARGIN
    to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
    poly = [dict(zip(("lon", "lat"), map(float, to_ll.transform(x, y))))
            for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    t = image_date(name, key)
    sliderule.init("slideruleearth.io", verbose=False)
    # CNF_SURFACE_LOW, not CNF_SURFACE_HIGH.  ATL03's confidence flags come from a
    # surface-finding pass that expects a smooth, gently varying surface, and it
    # demotes returns off steep narrow features -- exactly the morphology a rift has.
    # Asking for confidence 4 only, over the 8.4 km crossing, dropped a 250 m wide
    # ridge standing 21 m proud in the middle of the rift: ATL06-SR fitted straight
    # across its base and reported a smooth trough that is not there.  Confidence 2
    # recovers it (397 segments against 266) and the extra noise is harmless here,
    # since the iterative fit with cnt/ats rejects it.
    parms = {"poly": poly, "srt": icesat2.SRT_LAND_ICE, "cnf": icesat2.CNF_SURFACE_LOW,
             "ats": 5.0, "cnt": 5, "len": LEN, "res": RES, "maxi": 6,
             "t0": f"{t - pd.DateOffset(months=months):%Y-%m-%dT%H:%M:%SZ}",
             "t1": f"{t + pd.DateOffset(months=months):%Y-%m-%dT%H:%M:%SZ}"}
    gdf = icesat2.atl06p(parms)
    to_ps = Transformer.from_crs(4326, 3031, always_xy=True)
    # Bracket access throughout: the beam column is called "gt", which on a DataFrame
    # resolves to the greater-than method rather than the data.
    # .to_numpy() on every column, not just some: a bare Series would carry gdf's
    # DatetimeIndex into the new frame, and that index repeats within a granule.
    df = pd.DataFrame(dict(
        time=gdf.index.to_numpy(), rgt=gdf["rgt"].to_numpy().astype(int),
        cycle=gdf["cycle"].to_numpy().astype(int), spot=gdf["spot"].to_numpy().astype(int),
        gt=gdf["gt"].to_numpy().astype(int), h=gdf["h_mean"].to_numpy(),
        h_sigma=gdf["h_sigma"].to_numpy(), dh_dx=gdf["dh_fit_dx"].to_numpy(),
        n_photons=gdf["n_fit_photons"].to_numpy(), x_atc=gdf["x_atc"].to_numpy(),
        rms=gdf["rms_misfit"].to_numpy()))
    df["x"], df["y"] = to_ps.transform(gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy())
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def advect_to_image(name: str, df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Carry every point from its own acquisition date to the image's."""
    t_img = image_date(name, key)
    df = df.copy()
    df["gap_days"] = (t_img - pd.to_datetime(df.time, utc=True)).dt.total_seconds() / 86400
    xa = np.empty(len(df))
    ya = np.empty(len(df))
    for day, idx in df.groupby(pd.to_datetime(df.time, utc=True).dt.floor("D")).groups.items():
        i = df.index.get_indexer(idx)
        xa[i], ya[i] = dr.advect(name, df.x.values[i], df.y.values[i], day, t_img)
    df["x_adv"], df["y_adv"] = xa, ya
    df["displacement"] = np.hypot(xa - df.x, ya - df.y)
    return df


def across_rift(name: str, df: pd.DataFrame, trace: np.ndarray, step: float = rel.STEP):
    """Signed distance of each advected point from the rift centreline, and position along it."""
    from scipy.spatial import cKDTree
    xy, tan, s = rel.resample(trace, step)
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
    tree = cKDTree(xy)
    d, j = tree.query(np.column_stack([df.x_adv, df.y_adv]))
    v = np.column_stack([df.x_adv - xy[j, 0], df.y_adv - xy[j, 1]])
    df = df.copy()
    df["across"] = np.einsum("ij,ij->i", v, nrm[j])     # signed, same sense as the rim offsets
    df["along"] = s[j]
    df["dist"] = d
    return df


def crossings(df: pd.DataFrame, near: float = NEAR, min_pts: int = 40) -> pd.DataFrame:
    """Track/beam passes that actually cut the rift, with both sides sampled."""
    out = []
    for (t, rgt, spot), g in df.groupby([pd.to_datetime(df.time, utc=True).dt.floor("D"),
                                         "rgt", "spot"]):
        w = g[np.abs(g.across) <= WINDOW]
        if len(w) < min_pts or w.dist.min() > near:
            continue
        if not ((w.across < -100).any() and (w.across > 100).any()):
            continue                                    # needs undisturbed ground both sides
        out.append(dict(date=t, rgt=rgt, spot=spot, n=len(w),
                        along_km=float(w.along.median() / 1e3),
                        gap_days=float(g.gap_days.iloc[0]),
                        displacement=float(g.displacement.median()),
                        across_min=float(w.across.min()), across_max=float(w.across.max())))
    return pd.DataFrame(out).sort_values("along_km").reset_index(drop=True)


def level(w: pd.DataFrame, ends: float = ENDS) -> np.ndarray:
    """Height with tide, inverse barometer, geoid *and regional slope* taken out.

    A constant is not enough.  The shelf surface here falls by tens of metres
    across a 2.4 km window -- more than the rift's own relief -- so subtracting
    a single level leaves the trough sitting on a ramp, which inflates its
    apparent depth on one side and hides it on the other, and makes any width
    measured at a fraction of the depth meaningless.  Fitting a straight line
    through the undisturbed ends removes the ramp and leaves the trough.
    """
    x = w.across.to_numpy()
    h = w.h.to_numpy()
    far = np.abs(x) > ends
    if far.sum() >= 8 and np.ptp(x[far]) > 100:
        c = np.polyfit(x[far], h[far], 1)
        return h - np.polyval(c, x)
    return h - (np.median(h[far]) if far.sum() else np.median(h))
