"""Tests for cloudFreeImages.cloudmask on synthetic, moving textures."""

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from scipy import ndimage as ndi

from cloudFreeImages.cloudmask import (CLEAR, CLOUDY, NODATA, UNDETERMINED, Image,
                                       MaskParams, cloud_mask, local_ncc)

RES = 30.0
N = 240                       # 7.2 km square
T = from_origin(0.0, N * RES, RES, RES)
DAY = 365.25


def _surface(seed, n=N + 80):
    """Crevasse-like texture: smoothed noise on a bright background."""
    rng = np.random.default_rng(seed)
    return (10_000 + 400 * ndi.gaussian_filter(rng.standard_normal((n, n)), 1.5)).astype("float32")


def _moved(surface, drow, dcol):
    """The surface after the ice moved by (drow, dcol) px, cropped to N x N.

    A feature at target (r, c) sits at (r + drow, c + dcol) in the partner.
    """
    shifted = ndi.shift(surface, (drow, dcol), order=1, mode="nearest")
    return shifted[40:40 + N, 40:40 + N].copy()


def _img(a, date, name=""):
    return Image(a.astype("float32"), T, "EPSG:3031", pd.Timestamp(date), name)


def _velocity(px_per_day_row, px_per_day_col):
    """(vx, vy) in m/yr giving the requested pixel motion (rows run down)."""
    vx = np.full((N, N), px_per_day_col * RES * DAY, "float32")
    vy = np.full((N, N), -px_per_day_row * RES * DAY, "float32")
    return vx, vy


def _cloud(a, rs, cs, seed=99):
    """Replace a block with a bright, smooth cloud carrying its own texture."""
    rng = np.random.default_rng(seed)
    a = a.copy()
    h, w = rs.stop - rs.start, cs.stop - cs.start
    a[rs, cs] = 14_000 + 400 * ndi.gaussian_filter(rng.standard_normal((h, w)), 1.5)
    return a


SURF = _surface(0)
VEL = _velocity(0.25, 0.5)            # 0.25 px/day down, 0.5 px/day right
TARGET = _moved(SURF, 0, 0)
P16 = _moved(SURF, 0.25 * 16, 0.5 * 16)
CLOUD_BLOCK = (slice(60, 140), slice(60, 140))
FAST = MaskParams(min_contrast=0.0)


def test_local_ncc_identical_and_independent():
    a = _surface(1)[:N, :N]
    b = _surface(2)[:N, :N]
    assert np.nanmedian(local_ncc(a, a, 8)) == pytest.approx(1.0, abs=1e-4)
    assert abs(np.nanmedian(local_ncc(a, b, 8))) < 0.15


def test_local_ncc_excludes_nan_windows():
    a = _surface(1)[:N, :N]
    b = a.copy()
    b[:, :100] = np.nan
    c = local_ncc(a, b, 8)
    assert np.isnan(c[:, :90]).all()
    assert np.nanmedian(c[:, 110:]) > 0.99


def test_clear_and_cloudy_regions_are_separated():
    target = _img(_cloud(TARGET, *CLOUD_BLOCK), "2019-10-24")
    cm = cloud_mask(target, [_img(P16, "2019-11-09")], velocity=VEL, params=FAST, fit=False)
    inner = (slice(75, 125), slice(75, 125))
    assert (cm.classes[inner] == CLOUDY).mean() > 0.95
    clear_zone = (slice(170, 230), slice(20, 230))
    assert (cm.classes[clear_zone] == CLEAR).mean() > 0.95


def test_partner_before_the_target():
    p_before = _moved(SURF, -0.25 * 10, -0.5 * 10)
    cm = cloud_mask(_img(TARGET, "2019-10-24"), [_img(p_before, "2019-10-14")],
                    velocity=VEL, params=FAST, fit=False)
    assert cm.fits[0].dt_days == pytest.approx(-10.0)
    assert (cm.classes[20:-20, 20:-20] == CLEAR).mean() > 0.95


def test_ignoring_motion_fails_so_the_sign_convention_matters():
    zero = (np.zeros((N, N), "float32"), np.zeros((N, N), "float32"))
    cm = cloud_mask(_img(TARGET, "2019-10-24"), [_img(P16, "2019-11-09")],
                    velocity=zero, params=MaskParams(min_contrast=0.0, search_m=0.0), fit=False)
    assert (cm.classes[20:-20, 20:-20] == CLOUDY).mean() > 0.9
    wrong_way = (-VEL[0], -VEL[1])
    cm = cloud_mask(_img(TARGET, "2019-10-24"), [_img(P16, "2019-11-09")],
                    velocity=wrong_way, params=MaskParams(min_contrast=0.0, search_m=0.0), fit=False)
    assert (cm.classes[20:-20, 20:-20] == CLOUDY).mean() > 0.9


def test_one_clear_partner_is_enough():
    cloudy_partner = _cloud(P16, slice(0, N), slice(0, N // 2), seed=5)
    p2 = _moved(SURF, 0.25 * 32, 0.5 * 32)
    cm = cloud_mask(_img(TARGET, "2019-10-24"),
                    [_img(cloudy_partner, "2019-11-09"), _img(p2, "2019-11-25")],
                    velocity=VEL, params=FAST, fit=False)
    left = (slice(20, -20), slice(20, N // 2 - 20))
    assert (cm.classes[left] == CLEAR).mean() > 0.95
    assert (cm.best_partner[left] == 1).mean() > 0.9


def test_untextured_partner_leaves_pixels_undetermined():
    flat = P16.copy()
    flat[:, : N // 2] = 10_000.0
    cm = cloud_mask(_img(TARGET, "2019-10-24"), [_img(flat, "2019-11-09")],
                    velocity=VEL, params=MaskParams(min_contrast=0.002), fit=False)
    assert (cm.classes[20:-20, 20:N // 2 - 20] == UNDETERMINED).mean() > 0.95
    assert (cm.classes[20:-20, N // 2 + 20:-20] == CLEAR).mean() > 0.95


def test_nodata_is_reported():
    t = TARGET.copy()
    t[:30, :] = np.nan
    cm = cloud_mask(_img(t, "2019-10-24"), [_img(P16, "2019-11-09")],
                    velocity=VEL, params=FAST, fit=False)
    assert (cm.classes[:30] == NODATA).all()
    assert cm.fractions()["clear"] > 0.9


def test_fit_recovers_speed_scale_and_shift():
    # Ice speeding up across the image, so scale and shift are separable.
    # Truth: 1.25x the supplied velocity plus a 2-px registration offset.
    cols = np.arange(N, dtype="float32")
    vcol = np.broadcast_to(0.1 + 0.9 * cols / N, (N, N))            # px/day
    vx = (vcol * RES * DAY).astype("float32")
    vy = np.zeros((N, N), "float32")
    dt = 16.0
    rows_, cols_ = np.mgrid[0:N, 0:N].astype("float32")
    src = _surface(3)
    # The feature at target (r, c) is found at (r + 2, c + 1.25 * vcol * dt)
    # in the partner — exactly the model the fit searches.
    partner = src[40:40 + N, 40:40 + N]
    target = ndi.map_coordinates(src, [rows_ + 40 + 2, cols_ + 40 + 1.25 * vcol * dt], order=1)
    params = MaskParams(min_contrast=0.0, search_m=0.0, fit_tiles=4, fit_tile_m=3_000.0)
    cm_fit = cloud_mask(_img(target, "2019-10-24"), [_img(partner, "2019-11-09")],
                        velocity=(vx, vy), params=params, fit=True)
    f = cm_fit.fits[0]
    assert f.scale == pytest.approx(1.25, abs=0.051)
    assert f.shift_m[0] == pytest.approx(2 * RES, abs=RES)
    assert f.fit_ncc > f.unfitted_ncc
    assert (cm_fit.classes[30:-30, 30:-30] == CLEAR).mean() > 0.95


def test_reclassify_matches_a_fresh_run():
    target = _img(_cloud(TARGET, *CLOUD_BLOCK), "2019-10-24")
    partner = [_img(P16, "2019-11-09")]
    cm = cloud_mask(target, partner, velocity=VEL, params=FAST, fit=False, keep_per_partner=True)
    again = cloud_mask(target, partner, velocity=VEL,
                       params=MaskParams(min_contrast=0.0, ncc_clear=0.8), fit=False)
    assert np.array_equal(cm.reclassify(ncc_clear=0.8).classes, again.classes)
    tex = cloud_mask(target, partner, velocity=VEL,
                     params=MaskParams(min_contrast=0.03), fit=False)
    assert np.array_equal(cm.reclassify(min_contrast=0.03).classes, tex.classes)


def test_reclassify_contrast_needs_per_partner_maps():
    cm = cloud_mask(_img(TARGET, "2019-10-24"), [_img(P16, "2019-11-09")],
                    velocity=VEL, params=FAST, fit=False)
    with pytest.raises(ValueError, match="keep_per_partner"):
        cm.reclassify(min_contrast=0.01)


def test_partners_must_share_the_grid():
    other = Image(P16, from_origin(30.0, N * RES, RES, RES), "EPSG:3031",
                  pd.Timestamp("2019-11-09"), "shifted-grid")
    with pytest.raises(ValueError, match="grid"):
        cloud_mask(_img(TARGET, "2019-10-24"), [other], velocity=VEL, fit=False)
    with pytest.raises(ValueError, match="partner"):
        cloud_mask(_img(TARGET, "2019-10-24"), [], velocity=VEL)


def test_write_geotiff_roundtrip(tmp_path):
    import rasterio

    cm = cloud_mask(_img(_cloud(TARGET, *CLOUD_BLOCK), "2019-10-24"),
                    [_img(P16, "2019-11-09", "p16")], velocity=VEL, params=FAST, fit=False)
    path = cm.write_geotiff(tmp_path / "mask.tif")
    with rasterio.open(path) as src:
        assert np.array_equal(src.read(1), cm.classes)
        assert src.transform == T
        assert "p16" in src.tags(1)["partners"]
