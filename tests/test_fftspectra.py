import numpy as np
import pytest

from cloudFreeImages import fftspectra as fs


@pytest.mark.parametrize("n", [16, 32, 64, 128])
@pytest.mark.parametrize("fold", [True, False])
def test_copies_match_surfstats(n, fold):
    ss = pytest.importorskip("surfStats.scaleMap")
    for mine, theirs in zip(fs.az_lambda(n, n, 1, fold=fold), ss.az_lambda(n, n, 1, fold=fold)):
        np.testing.assert_array_equal(mine, theirs)
    np.testing.assert_array_equal(fs.hanning2(n), ss.hanning2(n))


def test_geometry_bins_match_rfft2_and_do_not_overlap():
    g = fs.geometry(32, 8)
    assert g.N == 64 and g.dec == 8
    assert g.bins.shape == (5, 64, 33)                 # rfft2 of a 64 x 64 window
    assert g.bins.sum(0).max() == 1                    # each frequency in at most one band
    w = fs.hanning2(64)
    assert w.shape == (64, 64) and np.allclose(w, w.T) and np.allclose(w, w[::-1, ::-1])


def _textured(seed=0, shape=(256, 256)):
    """Positive image with anisotropic texture at several scales, like an ice surface."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    z = ndi.gaussian_filter(rng.standard_normal(shape), (1.0, 3.0))
    z += 0.5 * ndi.gaussian_filter(rng.standard_normal(shape), 4.0)
    return np.exp(0.2 * z)


def test_anisotropy_matches_surfstats_get_power():
    ss = pytest.importorskip("surfStats.scaleMap")
    img = _textured()
    m = fs.scale_map(img, n_lw=32, dec=8)
    g = m.geom
    lambda_els = [np.ravel_multi_index(np.nonzero(b), b.shape) for b in g.bins]
    W = g.window
    z = np.log10(img)
    checked = 0
    for i in range(4, m.P.shape[1] - 4, 5):
        for j in range(4, m.P.shape[2] - 4, 5):
            win = z[i * g.dec - g.N // 2: i * g.dec + g.N // 2, j * g.dec - g.N // 2: j * g.dec + g.N // 2]
            P, az, R, _, _ = ss.get_power(win, W, lambda_els, g.kx.ravel(), g.ky.ravel(),
                                          Wsum=W.sum(), Wsum2=(W * W).sum())
            az = az.ravel() % 180                                  # scale_map_fft2 folds az < 0 up by 180
            np.testing.assert_allclose(m.P[:, i, j], np.log10(P.ravel() / g.N ** 4), atol=1e-5)
            np.testing.assert_allclose(m.R[:, i, j], np.log10(R.ravel()), atol=1e-5)
            d = np.abs(m.az[:, i, j] - az)
            assert np.minimum(d, 180 - d).max() < 1e-3
            checked += 1
    assert checked >= 25


def test_scale_map_power_is_band_power():
    img = _textured(1)
    P, _ = fs.band_power(img, n_lw=32, dec=8)
    m = fs.scale_map(img, n_lw=32, dec=8)
    np.testing.assert_array_equal(m.P, P)
    for v in (m.R, m.az):
        assert v.shape == P.shape
        assert np.array_equal(np.isfinite(v), np.isfinite(P))


@pytest.mark.parametrize("phase, az, strike", [
    (lambda r, c: c / 12, 90, 0),                       # varies east-west: features run north-south
    (lambda r, c: r / 12, 0, 90),                       # varies north-south: features run east-west
    (lambda r, c: (c + r) / 17, 45, 45),                # wavevector to the south-east: features NE-SW
    (lambda r, c: (c - r) / 17, 135, 135),              # wavevector to the north-east: features NW-SE
])
def test_az_is_the_wavevector_counterclockwise_from_grid_north(phase, az, strike):
    r, c = np.mgrid[0:256, 0:256].astype(float)       # row 0 is the top (north) of the image
    m = fs.scale_map(np.exp(0.2 * np.sin(2 * np.pi * phase(r, c))), n_lw=32, dec=8)
    got = m.az[2][np.isfinite(m.az[2])]               # the 8-16 px band holds these 12 px waves
    d = np.abs(got - az)
    assert np.median(np.minimum(d, 180 - d)) < 0.5
    assert abs((90 - np.median(got)) % 180 - strike) < 0.5 or abs((90 - np.median(got)) % 180 - strike) > 179.5
    assert np.nanmedian(m.R[2]) > 1                   # stripes: power lines up in one direction


def test_isotropic_texture_has_small_anisotropy():
    from scipy import ndimage as ndi
    rng = np.random.default_rng(2)
    img = np.exp(0.2 * ndi.gaussian_filter(rng.standard_normal((256, 256)), 1.5))
    m = fs.scale_map(img, n_lw=32, dec=8)
    R = m.R.reshape(len(m.geom.scales), -1)
    # medians 0.11-0.34, rising to the longest band, which averages over the fewest wavenumbers
    assert (np.nanmedian(R, 1) < 0.4).all()
    assert (np.nanpercentile(R[:3], 99, axis=1) < 0.5).all()      # stripes give more than 1


def test_power_of_a_wave_lands_in_its_octave():
    # A wave of 12 px lies in the [8, 16) px band, the third of 2-4, 4-8, 8-16, 16-32, 32-64.
    x = np.arange(512)
    img = np.exp(0.2 * np.sin(2 * np.pi * x / 12))[None, :] * np.ones((512, 1))
    P, g = fs.band_power(img, n_lw=32, dec=8)
    centre = P[:, 20:40, 20:40].reshape(len(g.scales), -1)
    assert (np.argmax(centre, 0) == 2).all()
