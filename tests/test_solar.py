"""The sun, against the angles USGS records in the scene metadata.

The fixtures are real Landsat scenes: the scene-centre time and the mean of the four product
corner coordinates, against SUN_ELEVATION and SUN_AZIMUTH from the same MTL.  They span both
poles, 2013 to 2026, and 8 to 35 degrees of elevation, which is the range the ice work uses.

Agreement is limited by the fixture, not by the calculator: the MTL angle is for the scene
centre as USGS computes it, and the mean of four corners is only approximately that point.
So the tolerance here (0.1 deg) is looser than the agreement measured at an exact centre
(0.003 deg).  It is still five times tighter than the old series manages.
"""
import numpy as np
import pandas as pd
import pytest

from cloudFreeImages import solar

# id, scene-centre time (UTC), centre lon, centre lat, MTL sun elevation, MTL sun azimuth
MTL = [
    ("LC08_L1GT_008113_20131029", "2013-10-29 15:36:49.014150", -112.201248, -74.673970, 22.235139, 58.059964),
    ("LC08_L1GT_165130_20180108", "2018-01-08 07:52:18.701043", -110.245993, -75.848465, 8.203908, 174.217086),
    ("LC08_L1GT_008113_20220123", "2022-01-23 15:35:16.288993", -112.206258, -74.673535, 26.029218, 67.152379),
    ("LC08_L1GT_008113_20240301", "2024-03-01 15:35:03.776199", -112.217483, -74.673775, 14.257985, 64.102036),
    ("LC09_L1GT_006113_20261011", "2026-10-11 15:22:53.028602", -109.272315, -74.669588, 15.655922, 57.824692),
    ("LC08_L1GT_012009_20150321", "2015-03-21 15:17:55.144797", -50.016572, 72.164915, 18.047548, 177.540654),
    ("LC08_L1TP_015009_20190508", "2019-05-08 15:36:23.660038", -54.525595, 72.164527, 34.916637, -179.477714),
    ("LC09_L1TP_015009_20220812", "2022-08-12 15:37:04.659918", -54.591558, 72.165258, 32.622952, 178.192121),
    ("LC09_L1TP_012009_20240828", "2024-08-28 15:18:08.162398", -49.946237, 72.164550, 27.172850, 179.259472),
    ("LC09_L1TP_012009_20260919", "2026-09-19 15:18:20.863749", -49.946237, 72.164550, 19.094872, -178.716969),
]

CROSSON = (-1.53e6, -5.9e5)        # EPSG:3031, on the ice shelf


@pytest.mark.parametrize("scene,t,lon,lat,el,az", MTL, ids=[m[0] for m in MTL])
def test_matches_scene_metadata(scene, t, lon, lat, el, az):
    got_el, got_az = solar.sun_position(t, lon, lat, crs=4326)
    assert abs(got_el - el) < 0.1
    assert abs((got_az - az + 180) % 360 - 180) < 0.05


def test_the_old_series_is_the_worse_one():
    """Why solar_elevation_fourier is kept but not used: its error has the sign of the season."""
    err = np.array([solar.solar_elevation_fourier(t, lon, lat, crs=4326) - el
                    for _, t, lon, lat, el, _ in MTL])
    new = np.array([solar.sun_position(t, lon, lat, crs=4326)[0] - el
                    for _, t, lon, lat, el, _ in MTL])
    assert np.abs(new).max() < 0.1
    assert np.abs(err).max() > 0.3            # it was 0.485 deg over these ten scenes
    assert np.abs(err).max() > 5 * np.abs(new).max()


def test_scalar_and_array_agree():
    t = pd.date_range("2019-11-01", "2020-02-01", freq="37h", tz="UTC")
    el, az = solar.sun_position(t, *CROSSON)
    assert el.shape == az.shape == (len(t),)
    for i in (0, 7, len(t) - 1):
        one_el, one_az = solar.sun_position(t[i], *CROSSON)
        assert isinstance(one_el, float) and isinstance(one_az, float)
        assert one_el == pytest.approx(el[i]) and one_az == pytest.approx(az[i])


def test_projected_and_geographic_input_agree():
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(3031, 4326, always_xy=True).transform(*CROSSON)
    t = ["2020-12-12 15:30", "2021-01-09 15:30"]
    assert solar.solar_elevation(t, *CROSSON, crs=3031) == pytest.approx(
        solar.solar_elevation(t, lon, lat, crs=4326))


def test_elevation_follows_the_southern_season():
    """Antarctic midsummer is brighter than the equinoxes, and the sun sets in winter."""
    t = pd.to_datetime(["2020-06-21 15:30", "2020-09-21 15:30",
                        "2020-12-21 15:30", "2021-03-21 15:30"], utc=True)
    el = solar.solar_elevation(t, *CROSSON)
    assert el[2] == max(el)
    assert el[0] < 0                                   # polar night
    assert abs(el[1] - el[3]) < 3                      # the two equinoxes are alike


@pytest.mark.parametrize("crs,lat,sign,cm", [(3031, -72.0, 1, 0.0), (3413, 72.0, -1, -45.0)])
def test_grid_north_is_the_longitude_off_the_central_meridian(crs, lat, sign, cm):
    """In a polar stereographic projection it is tens of degrees, not a rounding error.

    Grid north runs along the central meridian, so the angle to true north is the point's
    longitude away from it — turning the other way in the north, where the pole is above.
    """
    from pyproj import Transformer
    to_xy = Transformer.from_crs(4326, crs, always_xy=True)
    for lon in (-111.0, -45.0, 0.0, 90.0):
        x, y = to_xy.transform(lon, lat)
        assert solar.grid_north(x, y, crs=crs) == pytest.approx(sign * (lon - cm) % 360, abs=0.01)


def test_grid_north_is_zero_where_north_is_up():
    """On a plain lon/lat grid the two norths coincide, so the correction is nothing."""
    assert solar.grid_north(-111.0, -72.0, crs=4326) == pytest.approx(0.0, abs=0.01)


def test_log_cot_grows_as_the_sun_sets():
    assert solar.log_cot(45.0) == pytest.approx(0.0)
    assert solar.log_cot(6.0) > solar.log_cot(30.0) > solar.log_cot(60.0)
    assert np.isclose(solar.log_cot(np.array([10.0, 20.0])),
                      np.log10(1 / np.tan(np.radians([10.0, 20.0])))).all()


def test_log_cot_is_nan_below_the_horizon():
    """A full-year inventory has rows with the sun down; they should not warn or return a number."""
    with np.errstate(all="raise"):                 # any numpy warning here would become an error
        out = solar.log_cot(np.array([30.0, 0.0, -3.5]))
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    assert np.isnan(solar.log_cot(-3.5)) and isinstance(solar.log_cot(-3.5), float)
