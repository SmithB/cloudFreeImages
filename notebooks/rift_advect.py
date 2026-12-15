"""Carry hand-digitized features downstream through the ITS_LIVE annual velocity composites.

A line traced on one image belongs to that image's date: the Crosson rift zone
moves ~900 m/yr, so four years on the same line sits ~3.6 km up-glacier of the
feature it was drawn around.  To put a 2021 tracing onto a 2025 image, every
vertex has to be carried along the flow for the time between the two
acquisitions -- a Lagrangian path, not one constant offset, because the ice
speeds up by ~50 % across the zone and the direction turns with it.

The velocity comes from the **ITS_LIVE v2 annual composites** (the same 120 m
grid and the same S3 archive the rest of this package reads, via
``cloudFreeImages.catalog``).  Each annual layer is a sinusoidal fit's mean
over one calendar year, so it is treated as valid at that year's midpoint and
interpolated linearly in time between midpoints, flat outside the record --
the alternative, a step change every 1 January, would put a kink in each path
at the new year.  Space is bilinear.  Over the Crosson box the annual layers
have no gaps at all; where one did, the climatology (``vx0``/``vy0``) stands in,
and if that is missing too the nearest cell that has a velocity does, so a path
crossing a small hole keeps moving instead of stopping dead.

Vertices are stepped with midpoint RK2 at ``STEP_DAYS``, which on this flow
agrees with a step a tenth the size to well under a metre -- far inside the
velocity's own error (~20 m/yr here, ~90 m over four years).

What this does **not** do: the composites are a mean annual flow field, so
seasonal swing (~30 m/yr amplitude here) and any speed-up since the fit are
absent, and the line is carried as passive marks on the ice -- rifts also open
and lengthen, which is the signal and not something advection can predict.  Use
the advected line to find a feature again, not as a prediction of its shape.

Used by ``roi_digitize_qgis.py`` to write the ``features_from_<tag>`` layers.
Standalone it reports the drift it would apply:

    python rift_advect.py results/crosson/digitize/2021.0/LC08_2020-11-26_p007_features.gpkg 2025-01-09
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

GRID = 120.0            # m, the composite posting
STEP_DAYS = 10.0        # RK2 step along each path
VMAX = 2_000.0          # m/yr; how far beyond the features the velocity box must reach
MARGIN = 2_000.0        # m, on top of the travel distance
YEAR = 365.25


def decimal_year(t) -> float:
    """Timestamp -> decimal year, the x-axis the annual layers are placed on."""
    t = pd.Timestamp(t)
    y0 = pd.Timestamp(t.year, 1, 1)
    y1 = pd.Timestamp(t.year + 1, 1, 1)
    return t.year + (t - y0) / (y1 - y0)


class Flow:
    """ITS_LIVE annual mean velocity over one box, sampled at any (date, x, y).

    Held as a single ``(n_years, ny, nx)`` block -- a few hundred cells a side
    for a rift zone, so the whole stack is a few MB and every path is sampled
    from memory.
    """

    def __init__(self, t, y, x, vx, vy, crs):
        from scipy.interpolate import RegularGridInterpolator
        self.t, self.y, self.x, self.crs = t, y, x, crs
        self.vx, self.vy = vx, vy
        # y descends in the composites; RegularGridInterpolator needs it ascending.
        grid = (t, y[::-1], x)
        kw = dict(method="linear", bounds_error=False, fill_value=None)
        self._ix = RegularGridInterpolator(grid, vx[:, ::-1, :], **kw)
        self._iy = RegularGridInterpolator(grid, vy[:, ::-1, :], **kw)
        self._lo = np.array([t[0], y[-1], x[0]])
        self._hi = np.array([t[-1], y[0], x[-1]])

    @classmethod
    def load(cls, bbox, t0, t1, crs=3031) -> "Flow":
        """The composites covering *bbox* grown by however far the ice can go from *t0* to *t1*."""
        import xarray as xr

        from cloudFreeImages.catalog import find_cubes
        from cloudFreeImages.cube import _open_zarr
        from cloudFreeImages.roi import ROI

        pad = VMAX * abs(decimal_year(t1) - decimal_year(t0)) + MARGIN
        x0, y0, x1, y1 = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        parts = []
        for ref in find_cubes(ROI(bbox=(x0, y0, x1, y1), crs=crs)):
            if not ref.composite_path:
                continue
            ds = _open_zarr(ref.composite_path)
            sub = ds[["vx", "vy", "vx0", "vy0"]].sel(x=slice(x0, x1), y=slice(y1, y0))
            if sub.sizes["x"] and sub.sizes["y"]:
                parts.append(sub.load())
        if not parts:
            raise SystemExit(f"no ITS_LIVE composite covers {(x0, y0, x1, y1)} on EPSG:{crs}")
        ds = xr.combine_by_coords(parts, combine_attrs="drop_conflicts") if len(parts) > 1 else parts[0]
        ds = ds.sortby("x").sortby("y", ascending=False)

        years = pd.to_datetime(ds["time"].values).year.values
        keep = (years >= min(pd.Timestamp(t0).year, pd.Timestamp(t1).year) - 1) & \
               (years <= max(pd.Timestamp(t0).year, pd.Timestamp(t1).year) + 1)
        if keep.sum() < 2:
            keep = np.ones_like(years, bool)                 # too short a record to trim
        vx, vy = _fill(ds["vx"].values[keep], ds["vx0"].values), _fill(ds["vy"].values[keep], ds["vy0"].values)
        return cls(years[keep] + 0.5, ds["y"].values, ds["x"].values, vx, vy, crs)

    def at(self, t: float, x, y):
        """Velocity in m/yr at decimal year *t* and the given coordinates.

        Clamped to the block: ``fill_value=None`` would otherwise extrapolate
        linearly, and a path that wandered off an edge or past the last annual
        layer would be driven by a velocity no observation supports.  Held flat
        instead, so it keeps the nearest edge's flow.
        """
        p = np.column_stack([np.full(np.shape(x), t, float), np.ravel(y), np.ravel(x)])
        np.clip(p, self._lo, self._hi, out=p)
        return self._ix(p), self._iy(p)

    def speed_stats(self) -> str:
        v = np.hypot(self.vx, self.vy)
        return (f"{self.vx.shape[2]}x{self.vx.shape[1]} cells, {self.t[0] - 0.5:.0f}-{self.t[-1] - 0.5:.0f}, "
                f"|v| median {np.median(v):.0f}, 90th {np.percentile(v, 90):.0f} m/yr")


def _fill(annual: np.ndarray, clim: np.ndarray) -> np.ndarray:
    """Annual layers with the climatology in their gaps, then the nearest valid cell in what is left."""
    from scipy.ndimage import distance_transform_edt

    out = np.where(np.isfinite(annual), annual, clim[None]).astype("float64")
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    for k in np.where(bad.any(axis=(1, 2)))[0]:
        if bad[k].all():
            out[k] = 0.0                                     # nothing to borrow from: no motion
            continue
        idx = distance_transform_edt(bad[k], return_distances=False, return_indices=True)
        out[k] = out[k][tuple(idx)]
    return out


def advect(x, y, t0, t1, flow: Flow, step_days: float = STEP_DAYS):
    """Carry points from *t0* to *t1* along *flow*; returns the advected x, y.

    Midpoint RK2 in decimal years.  Works either way in time: a negative span
    runs the flow backwards, which traces a 2025 feature back to where the ice
    was in 2021.
    """
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    a, b = decimal_year(t0), decimal_year(t1)
    n = max(1, int(np.ceil(abs(b - a) * YEAR / step_days)))
    h = (b - a) / n
    for i in range(n):
        t = a + i * h
        vx, vy = flow.at(t, x, y)
        mx, my = x + 0.5 * h * vx, y + 0.5 * h * vy          # midpoint
        vx, vy = flow.at(t + 0.5 * h, mx, my)
        x += h * vx
        y += h * vy
    return x, y


def advect_frame(gdf, t1, flow: Flow, date_col: str = "from_date", step_days: float = STEP_DAYS):
    """Advect a GeoDataFrame of lines to *t1*, each row from its own date in *date_col*.

    Every vertex of every geometry moves; the ``drift_m`` column is how far that
    row's first vertex went, as a quick check that the numbers are the right size.
    """
    from shapely import get_coordinates, set_coordinates

    out = gdf.copy()
    geoms, drift = [], []
    for geom, t0 in zip(gdf.geometry, gdf[date_col]):
        xy = get_coordinates(geom)
        nx, ny = advect(xy[:, 0], xy[:, 1], t0, t1, flow, step_days)
        moved = set_coordinates(geom.__class__(geom), np.column_stack([nx, ny]))
        geoms.append(moved)
        drift.append(float(np.hypot(nx[0] - xy[0, 0], ny[0] - xy[0, 1])))
    out["geometry"] = geoms
    out["to_date"] = pd.Timestamp(t1).strftime("%Y-%m-%d")
    out["drift_m"] = np.round(drift, 1)
    return out.set_geometry("geometry")


def read_features(path: Path, layer: str, key: str = "", date=None):
    """One image's digitized features, stamped with the image they were drawn on."""
    import geopandas as gpd

    g = gpd.read_file(path, layer=layer)
    g = g[~g.geometry.isna() & ~g.geometry.is_empty].reset_index(drop=True)
    if not len(g):
        return g
    g["from_key"] = key or path.stem
    g["from_date"] = pd.Timestamp(date if date is not None else _date_of(path)).strftime("%Y-%m-%d")
    return g


def _date_of(path: Path):
    """The acquisition date out of a 'LC08_2020-11-26_p007_features.gpkg' style name."""
    for part in path.stem.split("_"):
        try:
            return pd.Timestamp(part)
        except ValueError:
            continue
    raise ValueError(f"no date in {path.name}")


if __name__ == "__main__":
    src, when = Path(sys.argv[1]), pd.Timestamp(sys.argv[2])
    layer = sys.argv[3] if len(sys.argv) > 3 else "features"
    g = read_features(src, layer)
    if not len(g):
        raise SystemExit(f"{src.name} has no features")
    flow = Flow.load(tuple(g.total_bounds), g["from_date"].iloc[0], when, g.crs.to_epsg() or 3031)
    print(f"ITS_LIVE annual composites: {flow.speed_stats()}", flush=True)
    out = advect_frame(g, when, flow)
    span = decimal_year(when) - decimal_year(g["from_date"].iloc[0])
    print(f"{len(g)} features, {g['from_date'].iloc[0]} -> {when.date()} ({span:+.2f} yr)")
    print(f"drift: median {out.drift_m.median():.0f} m, {out.drift_m.min():.0f}-{out.drift_m.max():.0f} m")
    print(out[["note", "from_date", "to_date", "drift_m"]].to_string())
