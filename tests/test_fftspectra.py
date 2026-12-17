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


def test_power_of_a_wave_lands_in_its_octave():
    # A wave of 12 px lies in the [8, 16) px band, the third of 2-4, 4-8, 8-16, 16-32, 32-64.
    x = np.arange(512)
    img = np.exp(0.2 * np.sin(2 * np.pi * x / 12))[None, :] * np.ones((512, 1))
    P, g = fs.band_power(img, n_lw=32, dec=8)
    centre = P[:, 20:40, 20:40].reshape(len(g.scales), -1)
    assert (np.argmax(centre, 0) == 2).all()
