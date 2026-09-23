"""Tests for the ROI and the grid it is sampled on."""

import numpy as np
import pytest

from cloudFreeImages.roi import GRID_SPACING, ROI, ROIGrid, make_grid

# A cube coordinate vector phased the way ITS_LIVE actually phases them:
# cell centres sit at multiples of 120 m plus 52.5, not on round numbers.
CUBE_X = np.arange(-1_699_947.5, -1_600_000.0, GRID_SPACING)
CUBE_Y = np.arange(-200_047.5, -300_000.0, -GRID_SPACING)


def test_rejects_inverted_bbox():
    with pytest.raises(ValueError):
        ROI(bbox=(0.0, 0.0, -1.0, 1.0), crs=3031)


def test_grid_takes_its_phase_from_the_cube():
    """The grid must land on cube cell centres, not on multiples of 120."""
    roi = ROI(bbox=(-1_650_000, -260_000, -1_630_000, -240_000), crs=3031)
    grid = make_grid(roi, CUBE_X[0], CUBE_Y[0])

    assert np.all(np.isin(np.round(grid.x, 3), np.round(CUBE_X, 3)))
    assert np.all(np.isin(np.round(grid.y, 3), np.round(CUBE_Y, 3)))
    assert grid.y[0] > grid.y[-1], "y must descend, as in the cubes"


def test_grid_stays_inside_the_bbox():
    roi = ROI(bbox=(-1_650_000, -260_000, -1_630_000, -240_000), crs=3031)
    grid = make_grid(roi, CUBE_X[0], CUBE_Y[0])
    x0, y0, x1, y1 = roi.bbox
    assert x0 <= grid.x.min() and grid.x.max() <= x1
    assert y0 <= grid.y.min() and grid.y.max() <= y1


def test_locate_places_a_cube_window_correctly():
    """A cube covering the ROI's right half must land in the right half."""
    roi = ROI(bbox=(-1_650_000, -260_000, -1_630_000, -240_000), crs=3031)
    grid = make_grid(roi, CUBE_X[0], CUBE_Y[0])
    ny, nx = grid.shape

    half = grid.x[nx // 2]
    right = CUBE_X[CUBE_X >= half]
    xs, ys, col0, row0 = grid.locate(right, CUBE_Y)

    assert col0 == nx // 2
    assert row0 == 0
    assert xs.stop - xs.start == nx - col0
    np.testing.assert_allclose(right[xs][0], grid.x[col0])


def test_locate_returns_none_when_disjoint():
    roi = ROI(bbox=(-1_650_000, -260_000, -1_630_000, -240_000), crs=3031)
    grid = make_grid(roi, CUBE_X[0], CUBE_Y[0])
    far = CUBE_X + 1_000_000.0
    assert grid.locate(far, CUBE_Y) is None


def test_extent_reports_cell_edges():
    grid = ROIGrid(x=np.array([0.0, 120.0]), y=np.array([120.0, 0.0]), crs=3031)
    assert grid.extent == (-60.0, 180.0, -60.0, 180.0)


def test_polygon_is_densified():
    roi = ROI(bbox=(-1_650_000, -260_000, -1_630_000, -240_000), crs=3031)
    ring = roi.polygon_wgs84(n_per_side=10)
    assert len(ring) == 40
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    assert all(-180 <= v <= 180 for v in lons)
    assert all(-90 <= v <= -60 for v in lats)
