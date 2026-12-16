"""Tests for the visual-check helpers: composites, polygons, polygon stats."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cloudFreeImages.visual import (
    PolygonDrawer,
    load_polygons,
    polygon_stats,
    rgb_composite,
    save_polygons,
)

# A 4 x 4 mask grid of 120 m cells with its top-left corner at (0, 0).
EXTENT = (0.0, 480.0, -480.0, 0.0)
SHAPE = (4, 4)


def _tif(tmp_path, name, values, nodata=0):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    path = tmp_path / name
    a = np.asarray(values, dtype="uint16")
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0],
                       width=a.shape[1], count=1, dtype="uint16",
                       crs="EPSG:3031", nodata=nodata,
                       transform=from_origin(0, 0, 120, 120)) as dst:
        dst.write(a, 1)
    return path


# ------------------------------------------------------------------ #
# rgb_composite                                                        #
# ------------------------------------------------------------------ #

def test_composite_stacks_three_bands(tmp_path):
    ramp = np.arange(16).reshape(4, 4) + 1
    paths = {b: _tif(tmp_path, f"{b}.tif", ramp * (i + 1))
             for i, b in enumerate(("red", "green", "blue"))}
    rgba, extent = rgb_composite(paths, percentiles=(0, 100))

    assert rgba.shape == (4, 4, 4)
    assert extent == EXTENT
    assert rgba[..., :3].min() == 0.0 and rgba[..., :3].max() == 1.0
    assert (rgba[..., 3] == 1.0).all()           # nothing is nodata


def test_nodata_becomes_transparent(tmp_path):
    a = np.arange(16).reshape(4, 4) + 1
    a[0, 0] = 0                                   # nodata
    paths = {b: _tif(tmp_path, f"{b}.tif", a) for b in ("red", "green", "blue")}
    rgba, _ = rgb_composite(paths)
    assert rgba[0, 0, 3] == 0.0
    assert rgba[1, 1, 3] == 1.0


def test_the_stretch_uses_only_valid_pixels(tmp_path):
    """Nodata zeros must not drag the low end of the stretch down."""
    a = np.full((4, 4), 1000, dtype="uint16")
    a[0, :] = 0
    a[3, :] = 2000
    paths = {b: _tif(tmp_path, f"{b}.tif", a) for b in ("red", "green", "blue")}
    rgba, _ = rgb_composite(paths, percentiles=(0, 100))
    # Valid values span 1000-2000, so 1000 sits at the bottom of the ramp.
    assert rgba[1, 0, 0] == pytest.approx(0.0)
    assert rgba[3, 0, 0] == pytest.approx(1.0)


def test_missing_band_is_reported(tmp_path):
    paths = {"red": _tif(tmp_path, "red.tif", np.ones((4, 4)))}
    with pytest.raises(KeyError, match="green"):
        rgb_composite(paths)


def test_bands_on_different_grids_are_rejected(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    paths = {b: _tif(tmp_path, f"{b}.tif", np.ones((4, 4)))
             for b in ("red", "green", "blue")}
    shifted = tmp_path / "blue2.tif"
    with rasterio.open(shifted, "w", driver="GTiff", height=4, width=4, count=1,
                       dtype="uint16", crs="EPSG:3031", nodata=0,
                       transform=from_origin(9999, 0, 120, 120)) as dst:
        dst.write(np.ones((4, 4), dtype="uint16"), 1)
    paths["blue"] = shifted
    with pytest.raises(ValueError, match="same grid|do not share"):
        rgb_composite(paths)


# ------------------------------------------------------------------ #
# polygon_stats                                                        #
# ------------------------------------------------------------------ #

def _square(x0, y0, side):
    return np.array([[x0, y0], [x0 + side, y0],
                     [x0 + side, y0 + side], [x0, y0 + side]])


def test_stats_report_what_the_mask_says_inside():
    top_half = np.zeros(SHAPE, dtype=bool)
    top_half[:2] = True
    stats = polygon_stats({"whole": _square(0, -480, 480)},
                          {"clear": top_half}, EXTENT)
    assert stats.loc["whole", "n_cells"] == 16
    assert stats.loc["whole", "clear"] == 0.5
    assert stats.loc["whole", "area_km2"] == pytest.approx(16 * 0.0144)


def test_a_polygon_over_clear_ground_scores_one():
    top_half = np.zeros(SHAPE, dtype=bool)
    top_half[:2] = True
    stats = polygon_stats({"top": _square(0, -240, 480),
                           "bottom": _square(0, -480, 240)},
                          {"clear": top_half}, EXTENT)
    assert stats.loc["top", "clear"] == 1.0
    assert stats.loc["bottom", "clear"] == 0.0


def test_several_masks_become_several_columns():
    clear = np.zeros(SHAPE, dtype=bool)
    clear[:2] = True
    matched = np.ones(SHAPE, dtype=bool)
    stats = polygon_stats({"p1": _square(0, -480, 480)},
                          {"clear": clear, "matched": matched}, EXTENT)
    assert list(stats.columns) == ["n_cells", "area_km2", "clear", "matched"]
    assert stats.loc["p1", "matched"] == 1.0


def test_a_polygon_off_the_grid_is_not_a_division_error():
    stats = polygon_stats({"away": _square(10_000, 10_000, 100)},
                          {"clear": np.ones(SHAPE, dtype=bool)}, EXTENT)
    assert stats.loc["away", "n_cells"] == 0
    assert np.isnan(stats.loc["away", "clear"])


def test_mask_shapes_must_agree():
    with pytest.raises(ValueError, match="shape"):
        polygon_stats({"p": _square(0, -480, 480)},
                      {"a": np.ones(SHAPE, bool), "b": np.ones((2, 2), bool)},
                      EXTENT)


# ------------------------------------------------------------------ #
# GeoJSON round trip                                                   #
# ------------------------------------------------------------------ #

def test_polygons_round_trip_through_geojson(tmp_path):
    polys = {"p1": _square(-1_600_000, -280_000, 5_000),
             "p2": _square(-1_590_000, -270_000, 3_000)}
    path = save_polygons(tmp_path / "p.geojson", polys, crs=3031, note="hi")
    back = load_polygons(path, crs=3031)

    assert list(back) == ["p1", "p2"]
    for name, pts in polys.items():
        np.testing.assert_allclose(back[name], pts)


def test_the_file_is_lon_lat_geojson(tmp_path):
    polys = {"p1": _square(-1_600_000, -280_000, 5_000)}
    path = save_polygons(tmp_path / "p.geojson", polys, crs=3031)
    doc = json.loads(path.read_text())

    assert doc["type"] == "FeatureCollection"
    ring = doc["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]                    # closed
    lon, lat = ring[0]
    assert -180 <= lon <= 180 and -90 <= lat <= -70
    assert doc["features"][0]["properties"]["source_crs"] == "3031"


def test_polygons_drawn_elsewhere_still_load(tmp_path):
    """A file from QGIS has no source_coordinates — use the lon/lat ring."""
    path = tmp_path / "qgis.geojson"
    path.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "drawn"},
            "geometry": {"type": "Polygon", "coordinates": [[
                [-100.3, -75.3], [-100.0, -75.3], [-100.0, -75.2],
                [-100.3, -75.2], [-100.3, -75.3]]]},
        }],
    }))
    back = load_polygons(path, crs=3031)
    assert list(back) == ["drawn"]
    assert back["drawn"].shape == (4, 2)          # closing vertex dropped
    assert back["drawn"][:, 0].max() < 0          # plausible EPSG:3031 metres


# ------------------------------------------------------------------ #
# PolygonDrawer                                                        #
# ------------------------------------------------------------------ #

def test_drawer_collects_polygons_in_order():
    fig, ax = plt.subplots()
    drawer = PolygonDrawer(ax)

    drawer._complete([(0, 0), (1, 0), (1, 1)])
    drawer._complete([(2, 2), (3, 2), (3, 3)])

    assert list(drawer.polygons) == ["p1", "p2"]
    np.testing.assert_array_equal(drawer.polygons["p1"],
                                  [[0, 0], [1, 0], [1, 1]])
    assert len(ax.patches) == 2                   # both frozen onto the axes
    plt.close(fig)


def test_drawer_arms_a_fresh_selector_each_time():
    """Without this only the first polygon could ever be drawn."""
    fig, ax = plt.subplots()
    drawer = PolygonDrawer(ax)
    first = drawer._selector
    drawer._complete([(0, 0), (1, 0), (1, 1)])
    assert drawer._selector is not first
    plt.close(fig)


def test_drawer_undo():
    fig, ax = plt.subplots()
    drawer = PolygonDrawer(ax)
    drawer._complete([(0, 0), (1, 0), (1, 1)])
    assert drawer.undo() == "p1"
    assert drawer.polygons == {}
    assert drawer.undo() is None
    plt.close(fig)


def test_drawn_polygons_can_be_scored_directly():
    """The whole point: draw, then ask what the algorithm claimed there."""
    fig, ax = plt.subplots()
    drawer = PolygonDrawer(ax)
    drawer._complete(_square(0, -240, 480))

    clear = np.zeros(SHAPE, dtype=bool)
    clear[:2] = True
    stats = polygon_stats(drawer.polygons, {"clear": clear}, EXTENT)
    assert stats.loc["p1", "clear"] == 1.0
    plt.close(fig)
