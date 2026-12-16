"""Tests for the credibility tests themselves."""

import numpy as np
import pandas as pd
import pytest

from cloudFreeImages.cube import split_granule
from cloudFreeImages.quality import (
    _HIST_EDGES,
    QualityParams,
    _box_mean,
    _hist_median,
    _tile_side,
)

LANDSAT_GRANULE = (
    "LC08_L1GT_228114_20251104_20251126_02_T2_X_"
    "LC09_L1GT_228114_20251206_20251216_02_T2_G0120V02_P046.nc"
)
S2_GRANULE = (
    "S2B_MSIL1C_20251017T142249_N0511_R067_T14CNB_20251017T190029_X_"
    "S2B_MSIL1C_20251126T142239_N0511_R067_T14CNB_20251126T185320_G0120V02_P049.nc"
)


class TestSplitGranule:
    def test_landsat(self):
        a, b = split_granule(LANDSAT_GRANULE)
        assert a == "LC08_L1GT_228114_20251104_20251126_02_T2"
        assert b == "LC09_L1GT_228114_20251206_20251216_02_T2"

    def test_sentinel2(self):
        a, b = split_granule(S2_GRANULE)
        assert a == "S2B_MSIL1C_20251017T142249_N0511_R067_T14CNB_20251017T190029"
        assert b == "S2B_MSIL1C_20251126T142239_N0511_R067_T14CNB_20251126T185320"

    def test_unrecognised_name(self):
        assert split_granule("not_a_granule.nc") == (None, None)


class TestBoxMean:
    def test_smooth_field_is_its_own_local_mean(self):
        """A plane has no high-pass content, so the residual must vanish."""
        yy, xx = np.mgrid[0:20, 0:20]
        plane = (3.0 * xx + 2.0 * yy).astype("float32")[None]
        hp = plane - _box_mean(plane, 5)
        # Edges use a clamped window, so check the interior.
        assert np.abs(hp[0, 3:-3, 3:-3]).max() < 1e-3

    def test_single_bad_pixel_stands_out(self):
        field = np.zeros((1, 20, 20), dtype="float32")
        field[0, 10, 10] = 100.0
        hp = np.abs(field - _box_mean(field, 5))
        assert hp[0, 10, 10] > 90.0
        assert hp[0, 0, 0] == pytest.approx(0.0, abs=1e-6)

    def test_nans_are_ignored_not_propagated(self):
        field = np.full((1, 20, 20), 5.0, dtype="float32")
        field[0, 5:8, 5:8] = np.nan
        mean = _box_mean(field, 5)
        assert np.isfinite(mean[0, 10, 10])
        assert mean[0, 10, 10] == pytest.approx(5.0)

    def test_all_nan_neighbourhood_gives_nan(self):
        field = np.full((1, 12, 12), np.nan, dtype="float32")
        assert np.all(np.isnan(_box_mean(field, 5)))


class TestHistMedian:
    @pytest.mark.parametrize("value", [0.5, 5.0, 50.0, 500.0])
    def test_recovers_a_known_median(self, value):
        sample = np.full(1000, value)
        counts = np.histogram(sample, bins=_HIST_EDGES)[0]
        assert _hist_median(counts) == pytest.approx(value, rel=0.12)

    def test_recovers_median_of_a_spread(self):
        rng = np.random.default_rng(0)
        sample = rng.lognormal(mean=np.log(20.0), sigma=0.6, size=20_000)
        counts = np.histogram(sample, bins=_HIST_EDGES)[0]
        assert _hist_median(counts) == pytest.approx(np.median(sample), rel=0.1)

    def test_empty_is_nan(self):
        assert np.isnan(_hist_median(np.zeros(len(_HIST_EDGES) - 1, dtype=np.int64)))

    def test_merging_tiles_matches_the_whole(self):
        """Histograms add across read tiles; the median must survive that."""
        rng = np.random.default_rng(1)
        a = rng.lognormal(np.log(10), 0.5, 5000)
        b = rng.lognormal(np.log(40), 0.5, 5000)
        merged = (np.histogram(a, bins=_HIST_EDGES)[0]
                  + np.histogram(b, bins=_HIST_EDGES)[0])
        assert _hist_median(merged) == pytest.approx(
            np.median(np.concatenate([a, b])), rel=0.1)


class TestTileSide:
    def test_more_layers_means_smaller_tiles(self):
        assert _tile_side(10_000, 1.5e9) < _tile_side(100, 1.5e9)

    def test_stays_within_bounds(self):
        assert _tile_side(10 ** 9, 1.5e9) >= 10
        assert _tile_side(1, 1.5e9) <= 400

    def test_respects_the_budget(self):
        n = 4000
        side = _tile_side(n, 1.5e9)
        assert side * side * n * 4 * 10 <= 1.6e9


class TestQualityParams:
    def test_tolerances_grow_with_separation(self):
        """A longer interval must allow more genuine departure."""
        p = QualityParams()
        v0, amp = 3000.0, 50.0
        def bias_tol(dt_days):
            dt = dt_days / 365.25
            return p.bias_floor_m + p.bias_rel * v0 * dt + amp * dt
        assert bias_tol(96) > bias_tol(16) > bias_tol(0)

    def test_floor_applies_to_stationary_ice(self):
        p = QualityParams()
        assert p.bias_floor_m > 0 and p.scatter_floor_m > 0
