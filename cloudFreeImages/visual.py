"""Look at the imagery the ranking chose, and mark up what you see.

A score is a claim about a picture, and the only way to know whether the
claim is right is to put the two side by side.  This module does the small
amount of work that needs: turn the downloaded band GeoTIFFs into something
displayable, let you draw regions on them, and — the part that makes the
drawing worth doing — report what the algorithm said inside each region.

Everything here works in the ROI's own projected CRS.  No reprojection to
lon/lat happens for display, because at 75°S it would distort the very
shapes being judged; only the GeoJSON written by :func:`save_polygons` is
converted, since that format calls for lon/lat and it makes the file
readable by QGIS and friends.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Band order a natural-colour composite is built from.
RGB_BANDS = ("red", "green", "blue")


# ------------------------------------------------------------------ #
# Imagery                                                              #
# ------------------------------------------------------------------ #

def rgb_composite(
    paths: Mapping[str, "str | Path"],
    bands: Sequence[str] = RGB_BANDS,
    percentiles: tuple[float, float] = (2.0, 98.0),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Stack three single-band GeoTIFFs into a displayable RGBA array.

    *paths* is what :func:`~cloudFreeImages.downloader.download_scene` and
    :func:`~cloudFreeImages.downloader.download_scenes_mosaic` return —
    ``{band name: path}``.

    Each band is stretched independently between *percentiles* of its valid
    pixels.  Over ice that is the only way to see anything: snow sits in the
    top few percent of the sensor's range, so a fixed 0-1 scaling renders
    the whole scene as a flat white sheet and hides exactly the texture you
    are trying to judge.  Nodata (zero in both Landsat and Sentinel-2 L1)
    becomes transparent rather than black, so the ROI's uncovered corners do
    not read as dark ground.

    Returns
    -------
    (rgba, extent)
        ``rgba`` is ``(ny, nx, 4)`` floats in 0-1; ``extent`` is
        ``(left, right, bottom, top)`` in the raster's CRS, ready for
        ``imshow(rgba, extent=extent)``.
    """
    import rasterio

    missing = [b for b in bands if b not in paths]
    if missing:
        raise KeyError(f"missing band(s) {missing}; have {sorted(paths)}")

    planes, extent = [], None
    valid = None
    for band in bands:
        with rasterio.open(str(paths[band])) as src:
            a = src.read(1).astype("float32")
            nodata = src.nodata if src.nodata is not None else 0
            b = src.bounds
            this = (b.left, b.right, b.bottom, b.top)
        if extent is None:
            extent = this
        elif this != extent:
            raise ValueError("bands do not share a grid; mosaic them together")

        ok = a != nodata
        valid = ok if valid is None else (valid & ok)
        planes.append(a)

    rgba = np.zeros(planes[0].shape + (4,), dtype="float32")
    for i, a in enumerate(planes):
        if valid.any():
            lo, hi = np.percentile(a[valid], percentiles)
        else:
            lo, hi = 0.0, 1.0
        rgba[..., i] = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    rgba[..., 3] = valid.astype("float32")
    return rgba, extent


# ------------------------------------------------------------------ #
# Polygons                                                             #
# ------------------------------------------------------------------ #

class PolygonDrawer:
    """Collect polygons drawn on an axes with the mouse.

    Needs an interactive matplotlib backend — in Jupyter that means
    ``%matplotlib widget`` and the ``ipympl`` package.  Click to place
    vertices, click the first vertex again to close the shape; the finished
    polygon is frozen onto the axes and a fresh selector starts, so several
    can be drawn in one sitting.  ``esc`` clears a polygon in progress.

    Parameters
    ----------
    ax:
        Axes to draw on, already showing the image.
    colour:
        Outline colour of completed polygons.
    prefix:
        Names are ``prefix1``, ``prefix2``, …

    Attributes
    ----------
    polygons:
        ``{name: (n_vertices, 2) array}`` in axes (map) coordinates, in
        drawing order.
    """

    def __init__(self, ax, colour: str = "yellow", prefix: str = "p"):
        self.ax = ax
        self.colour = colour
        self.prefix = prefix
        self.polygons: dict[str, np.ndarray] = {}
        self._selector = None
        self._start()

    # -- internals -------------------------------------------------- #

    def _start(self) -> None:
        from matplotlib.widgets import PolygonSelector
        self._selector = PolygonSelector(
            self.ax, self._complete, useblit=False,
            props=dict(color=self.colour, linewidth=1.5, alpha=0.9))

    def _complete(self, verts) -> None:
        from matplotlib.patches import Polygon
        name = f"{self.prefix}{len(self.polygons) + 1}"
        pts = np.asarray(verts, dtype="float64")
        self.polygons[name] = pts

        self.ax.add_patch(Polygon(pts, closed=True, fill=False,
                                  edgecolor=self.colour, linewidth=1.8))
        self.ax.annotate(name, pts.mean(axis=0), color=self.colour,
                         ha="center", va="center", fontsize=11, weight="bold")

        # Retire this selector and arm a new one for the next shape.
        self._selector.disconnect_events()
        self._selector.set_visible(False)
        self._start()
        self.ax.figure.canvas.draw_idle()
        logger.info("%s: %d vertices", name, len(pts))

    # -- use -------------------------------------------------------- #

    def undo(self) -> Optional[str]:
        """Forget the most recent polygon (the drawn outline stays)."""
        if not self.polygons:
            return None
        name = list(self.polygons)[-1]
        del self.polygons[name]
        return name


def save_polygons(path: "str | Path", polygons: Mapping[str, np.ndarray],
                  crs, **properties) -> Path:
    """Write drawn polygons to GeoJSON, converting *crs* to lon/lat.

    GeoJSON is defined in WGS-84, and writing it that way is what makes the
    file openable in QGIS or anything else; the original projected
    coordinates are kept alongside in each feature's properties so nothing
    is lost to the round trip.
    """
    from pyproj import CRS, Transformer

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tr = Transformer.from_crs(CRS.from_user_input(crs),
                              CRS.from_user_input("EPSG:4326"), always_xy=True)

    features = []
    for name, pts in polygons.items():
        pts = np.asarray(pts, dtype="float64")
        ring = np.vstack([pts, pts[:1]])           # GeoJSON rings close
        lon, lat = tr.transform(ring[:, 0], ring[:, 1])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon",
                         "coordinates": [[[float(a), float(b)]
                                          for a, b in zip(lon, lat)]]},
            "properties": {"name": name, "source_crs": str(crs),
                           "source_coordinates": ring.tolist(), **properties},
        })

    path.write_text(json.dumps(
        {"type": "FeatureCollection", "features": features}, indent=1) + "\n")
    logger.info("Wrote %d polygon(s) to %s", len(features), path)
    return path


def load_polygons(path: "str | Path", crs) -> dict[str, np.ndarray]:
    """Read polygons back, in *crs*.

    Uses the stored projected coordinates when the file was written by
    :func:`save_polygons` in the same CRS, and otherwise transforms the
    lon/lat ring — so polygons drawn in QGIS work too.
    """
    from pyproj import CRS, Transformer

    doc = json.loads(Path(path).read_text())
    tr = Transformer.from_crs(CRS.from_user_input("EPSG:4326"),
                              CRS.from_user_input(crs), always_xy=True)

    out: dict[str, np.ndarray] = {}
    for i, feat in enumerate(doc.get("features", []), 1):
        props = feat.get("properties") or {}
        name = props.get("name") or f"p{i}"
        if props.get("source_crs") == str(crs) and "source_coordinates" in props:
            pts = np.asarray(props["source_coordinates"], dtype="float64")
        else:
            ring = np.asarray(feat["geometry"]["coordinates"][0], dtype="float64")
            x, y = tr.transform(ring[:, 0], ring[:, 1])
            pts = np.column_stack([x, y])
        if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]                          # drop the closing vertex
        out[name] = pts
    return out


def polygon_stats(
    polygons: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
    extent: tuple[float, float, float, float],
) -> pd.DataFrame:
    """What did the algorithm claim inside each drawn polygon?

    This is the point of drawing them.  Each polygon is rasterised onto the
    grid the masks live on, and every mask is reported as the fraction of
    the polygon's cells it covers — so "the algorithm called this patch 97%
    clear and it is obviously cloud" becomes a number you can quote.

    Parameters
    ----------
    polygons:
        ``{name: (n, 2) vertices}`` in the same CRS as *extent*.
    masks:
        ``{name: 2-D boolean array}`` — all on one grid, e.g.
        ``{"clear": ac.mask_for(key), "matched": ...}``.
    extent:
        ``(left, right, bottom, top)`` of the masks, as
        ``AcquisitionClearance.mask_extent`` gives it.

    Returns
    -------
    DataFrame
        One row per polygon: ``n_cells``, ``area_km2``, and one column per
        mask.  A polygon that misses the grid entirely gives ``n_cells`` 0
        and ``NaN`` fractions rather than a division error.
    """
    from matplotlib.path import Path as MplPath

    if not masks:
        raise ValueError("no masks given")
    shape = next(iter(masks.values())).shape
    for name, m in masks.items():
        if m.shape != shape:
            raise ValueError(f"mask {name!r} has shape {m.shape}, expected {shape}")

    left, right, bottom, top = extent
    ny, nx = shape
    # Cell centres: extent is the outer edge of the mask, so step in by half.
    dx, dy = (right - left) / nx, (top - bottom) / ny
    xs = left + dx * (np.arange(nx) + 0.5)
    ys = top - dy * (np.arange(ny) + 0.5)          # rows run north to south
    gx, gy = np.meshgrid(xs, ys)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    cell_km2 = abs(dx * dy) / 1e6

    rows = []
    for name, pts in polygons.items():
        inside = MplPath(np.asarray(pts, dtype="float64")).contains_points(points)
        inside = inside.reshape(shape)
        n = int(inside.sum())
        rec = {"polygon": name, "n_cells": n, "area_km2": n * cell_km2}
        for mask_name, m in masks.items():
            rec[mask_name] = float(m[inside].mean()) if n else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).set_index("polygon")
