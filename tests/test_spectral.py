"""Tests for cloudFreeImages.spectral on synthetic stacks."""

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from scipy import ndimage as ndi

from cloudFreeImages.cloudmask import CLEAR, CLOUDY, NODATA, Image
from cloudFreeImages.spectral import (SpectralParams, SpectralStack, align_to, assign_tiers,
                                      band_texture)

RES = 30.0
N = 400                                   # 12 km square
T = from_origin(0.0, N * RES, RES, RES)
P = SpectralParams(stride_m=120.0, window_m=1000.0)
ZERO = (np.zeros((N, N), "float32"), np.zeros((N, N), "float32"))


def _surface(seed=0):
    """Fine crevasse-like texture on the left half, smooth ice on the right."""
    rng = np.random.default_rng(seed)
    fine = ndi.gaussian_filter(rng.standard_normal((N, N)), 1.0) * 600
    coarse = ndi.gaussian_filter(rng.standard_normal((N, N)), 12.0) * 3000
    fine[:, N // 2:] *= 0.15
    return (10_000 + fine + coarse).astype("float32")


SURF = _surface()


def _date(k, surface=SURF, cloud=None, seed=None):
    """One acquisition: the surface, sensor noise, optionally a cloud veil."""
    rng = np.random.default_rng(100 + k if seed is None else seed)
    a = surface + rng.normal(0, 15, surface.shape).astype("float32")
    a = a * (1 + 0.03 * k)                        # sun angle: a scene-wide gain
    if cloud is not None:
        rs, cs = cloud
        blob = ndi.gaussian_filter(rng.standard_normal((N, N)), 20.0) * 30_000
        veiled = 0.25 * (a - a.mean()) + a.mean() + 4000 + blob       # dims texture, adds long
        a[rs, cs] = veiled[rs, cs]
    return Image(a, T, "EPSG:3031", pd.Timestamp("2019-11-01") + pd.Timedelta(days=16 * k), f"d{k}")


def test_texture_bands_see_fine_and_smooth_ice():
    three = SpectralParams(bands_m=((15.0, 60.0), (60.0, 240.0), (240.0, 1000.0)))
    logt, ok = band_texture(_date(0), three)
    assert logt.shape[0] == 3 and ok.mean() > 0.7
    h, w = ok.shape
    left = np.nanmedian(logt[0][:, : w // 2 - 3]); right = np.nanmedian(logt[0][:, w // 2 + 3:])
    assert left > right + 0.5                      # fine texture only on the left


def test_scene_gain_cancels():
    a, _ = band_texture(_date(0), P)
    b, _ = band_texture(Image(_date(0).data * 1.7, T, "EPSG:3031", pd.Timestamp("2019-11-01")), P)
    assert np.nanmax(np.abs(a - b)) < 1e-3


def test_tiers_find_the_clear_images_and_mask_the_veil():
    cloud = (slice(0, N // 2), slice(0, N))         # top half veiled
    images = [_date(k) for k in range(4)] + [_date(4, cloud=cloud), _date(5, cloud=cloud),
                                             _date(6, cloud=(slice(0, N), slice(0, N)))]
    stack = SpectralStack.from_images(images, P, velocity=ZERO)
    tiers = assign_tiers(stack)
    tb = tiers.table
    assert set(tb.index[tb.tier == 1]) == {"d0", "d1", "d2", "d3"}
    assert tb.loc["d4", "tier"] == 2 and tb.loc["d5", "tier"] == 2
    assert tb.loc["d6", "tier"] == 3
    c = tiers.classes_for(4)
    # the 0.5-2 km band spreads a sharp cloud edge ~2 km (~70 px) into the clear side
    top, bottom = c[40:N // 2 - 40, 40:-40], c[N // 2 + 110:-40, 40:-40]
    assert (top == CLOUDY).mean() > 0.9
    assert (bottom == CLEAR).mean() > 0.9


def test_advection_is_removed():
    # Ice moving 1.2 km/yr to the right; dates up to 96 days apart shift the
    # texture by up to ~10 stride cells.  Without advection the mask degrades.
    v = 1200.0
    vx = np.full((N, N), v, "float32"); vy = np.zeros((N, N), "float32")
    big = np.concatenate([_surface(1)] * 2, axis=1)                  # room to move
    images = []
    for k in range(7):
        dt_yr = 16 * k / 365.25
        shift = v * dt_yr / RES
        moved = ndi.shift(big, (0, shift), order=1, mode="nearest")[:, N // 2: N // 2 + N]
        images.append(_date(k, surface=moved.astype("float32"), seed=k))
    stack = SpectralStack.from_images(images, P, velocity=(vx, vy))
    tiers = assign_tiers(stack)
    assert (tiers.table.tier == 1).all()
    flat = SpectralStack.from_images(images, P, advect=False)
    flat_tiers = assign_tiers(flat)
    assert tiers.table.clean_share.min() > flat_tiers.table.clean_share.min()


def test_nodata_in_the_image_frame():
    im = _date(0)
    im.data[:, :100] = np.nan
    images = [im] + [_date(k) for k in range(1, 4)]
    tiers = assign_tiers(SpectralStack.from_images(images, P, velocity=ZERO))
    c = tiers.classes_for(0)
    assert (c[:, :90] == NODATA).mean() > 0.95


def test_align_to_averages_a_finer_image():
    fine_T = from_origin(0.0, N * RES, RES / 3, RES / 3)
    fine = Image(np.ones((3 * N, 3 * N), "float32") * 5, fine_T, "EPSG:3031", pd.Timestamp("2019-11-01"))
    fine.data[::2, ::2] = 11                        # mean over a 3x3 block is not 5 or 11
    out = align_to(fine, _date(0))
    assert out.shape == (N, N)
    assert 5 < np.nanmedian(out.data) < 11


def test_stack_rejects_mixed_grids():
    other = Image(SURF, from_origin(30.0, N * RES, RES, RES), "EPSG:3031", pd.Timestamp("2019-11-01"))
    with pytest.raises(ValueError, match="align_to"):
        SpectralStack.from_images([_date(0), other], P, velocity=ZERO)


def test_write_mask(tmp_path):
    import rasterio

    images = [_date(k) for k in range(4)]
    tiers = assign_tiers(SpectralStack.from_images(images, P, velocity=ZERO))
    path = tiers.write_mask(0, tmp_path / "m.tif", images[0])
    with rasterio.open(path) as src:
        assert src.shape == (N, N) and src.transform == T
        assert src.tags(1)["tier"] == "1"
