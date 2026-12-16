"""Region of interest and the ITS_LIVE 120 m grid it is sampled on.

An :class:`ROI` is a rectangle in a projected CRS.  Because every ITS_LIVE
datacube for a given region shares one 120 m grid, an ROI can be expressed
once as a grid of cell centres and then filled from any number of cubes that
tile it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .crs_utils import CRSInput, bbox_to_wgs84, transform_bbox

#: Posting of the ITS_LIVE v2 optical/SAR velocity products, metres.
GRID_SPACING = 120.0


@dataclass(frozen=True)
class ROI:
    """A rectangular region of interest in a projected CRS.

    Parameters
    ----------
    bbox:
        ``(min_x, min_y, max_x, max_y)`` in *crs* units.
    crs:
        CRS of *bbox*; an EPSG code (``3031``) or string (``"EPSG:3031"``).
        Should be the CRS the ITS_LIVE cubes use for the region
        (EPSG:3031 in Antarctica, EPSG:3413 in Greenland, UTM elsewhere)
        so that no resampling is needed.
    """

    bbox: tuple[float, float, float, float]
    crs: CRSInput = 3031

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.bbox
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"bbox must be (min_x, min_y, max_x, max_y); got {self.bbox}")

    # ------------------------------------------------------------------ #
    # Geometry                                                            #
    # ------------------------------------------------------------------ #

    @property
    def width_km(self) -> float:
        return (self.bbox[2] - self.bbox[0]) / 1000.0

    @property
    def height_km(self) -> float:
        return (self.bbox[3] - self.bbox[1]) / 1000.0

    def bbox_wgs84(self) -> tuple[float, float, float, float]:
        """Envelope of the ROI in WGS-84 lon/lat."""
        return bbox_to_wgs84(self.bbox, self.crs)

    def bbox_in(self, crs: CRSInput) -> tuple[float, float, float, float]:
        """Envelope of the ROI in *crs*."""
        return transform_bbox(self.bbox, self.crs, crs)

    def polygon_wgs84(self, n_per_side: int = 10) -> list[tuple[float, float]]:
        """ROI outline as densified lon/lat vertices.

        Near the poles a four-corner transform badly misrepresents the
        footprint, so each side is sampled *n_per_side* times.
        """
        x0, y0, x1, y1 = self.bbox
        xs = np.linspace(x0, x1, n_per_side)
        ys = np.linspace(y0, y1, n_per_side)
        ring_x = np.concatenate([xs, np.full(n_per_side, x1), xs[::-1], np.full(n_per_side, x0)])
        ring_y = np.concatenate([np.full(n_per_side, y0), ys, np.full(n_per_side, y1), ys[::-1]])

        from pyproj import CRS, Transformer
        tr = Transformer.from_crs(CRS.from_user_input(self.crs), CRS.from_user_input("EPSG:4326"),
                                  always_xy=True)
        lon, lat = tr.transform(ring_x, ring_y)
        return list(zip(lon, lat))


@dataclass(frozen=True)
class ROIGrid:
    """The ITS_LIVE cell centres that fall inside an :class:`ROI`.

    ``x`` ascends and ``y`` descends, matching the datacube convention, so a
    slice taken from any cube drops straight into ``(row, col)`` of the ROI
    arrays.
    """

    x: np.ndarray
    y: np.ndarray
    crs: CRSInput

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y), len(self.x)

    @property
    def size(self) -> int:
        return len(self.y) * len(self.x)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` cell *edges*, for ``imshow``."""
        h = GRID_SPACING / 2
        return (float(self.x[0]) - h, float(self.x[-1]) + h,
                float(self.y[-1]) - h, float(self.y[0]) + h)

    def locate(self, cube_x: np.ndarray, cube_y: np.ndarray):
        """Map a cube's coordinate vectors onto this grid.

        Returns ``(x_slice, y_slice, col0, row0)``: the slice of the cube
        that lies inside the ROI, and where its top-left cell lands in the
        ROI arrays.  Returns ``None`` when the cube does not reach the ROI.
        """
        tol = GRID_SPACING / 4
        xin = np.where((cube_x >= self.x[0] - tol) & (cube_x <= self.x[-1] + tol))[0]
        yin = np.where((cube_y <= self.y[0] + tol) & (cube_y >= self.y[-1] - tol))[0]
        if len(xin) == 0 or len(yin) == 0:
            return None
        xs = slice(int(xin[0]), int(xin[-1]) + 1)
        ys = slice(int(yin[0]), int(yin[-1]) + 1)
        col0 = int(np.round((cube_x[xs][0] - self.x[0]) / GRID_SPACING))
        row0 = int(np.round((self.y[0] - cube_y[ys][0]) / GRID_SPACING))
        return xs, ys, col0, row0


def make_grid(roi: ROI, x_ref: float, y_ref: float) -> ROIGrid:
    """Build the :class:`ROIGrid` for *roi*, phased to a cube's grid.

    *x_ref* / *y_ref* are any cell centre from the cube (typically
    ``cube.x[0]``).  The ITS_LIVE grid is offset from exact multiples of
    120 m, so the phase has to be taken from the data rather than assumed.
    """
    x0, y0, x1, y1 = roi.bbox
    px = x_ref % GRID_SPACING
    py = y_ref % GRID_SPACING
    x = np.arange(np.ceil((x0 - px) / GRID_SPACING) * GRID_SPACING + px, x1, GRID_SPACING)
    y = np.arange(np.ceil((y0 - py) / GRID_SPACING) * GRID_SPACING + py, y1, GRID_SPACING)[::-1]
    if len(x) == 0 or len(y) == 0:
        raise ValueError(f"ROI {roi.bbox} contains no {GRID_SPACING:.0f} m grid cells")
    return ROIGrid(x=x, y=y.copy(), crs=roi.crs)
