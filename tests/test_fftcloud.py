import numpy as np
import pandas as pd

from cloudFreeImages import fftcloud as fc


def test_seam_free_removes_one_pixel_line():
    rng = np.random.default_rng(0)
    img = (8000 + 200 * rng.standard_normal((200, 200))).astype("float32")
    img[:, 100] = 1500                               # a one-pixel dark seam
    img[:20, :20] = 0                                # no data stays no data
    out, n = fc.seam_free(img)
    assert n == 200
    assert out[50:150, 100].min() > 7000
    assert (out[:20, :20] == 0).all()


def test_seam_dominates_window_power_until_repaired():
    from scipy import ndimage as ndi
    rng = np.random.default_rng(1)
    texture = 800 * ndi.gaussian_filter(rng.standard_normal((512, 512)), 3)   # surface texture, not white noise
    img = (8000 + texture + 100 * rng.standard_normal((512, 512))).astype("float32")
    seam = img.copy()
    seam[:, 256] = 1500
    P0, _, _ = fc.spectra(img, n_lw=32, repair=False)
    P1, _, _ = fc.spectra(seam, n_lw=32, repair=False)
    P2, _, n = fc.spectra(seam, n_lw=32)
    assert n > 0
    assert np.nanmax(P1 - P0) > 1                    # log10 power jumps where the seam is
    assert np.nanmax(np.abs(P2 - P0)) < 0.15


def test_reference_picks_the_tight_cluster():
    rng = np.random.default_rng(2)
    clear = np.array([-7.0, -7.2, -6.8, -6.1])
    P = np.empty((10, 4, 3, 3))
    P[:6] = clear[None, :, None, None] + 0.02 * rng.standard_normal((6, 4, 3, 3))
    P[6:] = -5 + rng.standard_normal((4, 4, 3, 3))        # scattered "cloud"
    ref, n_mem, _ = fc.reference(P, np.ones((10, 3, 3), bool))
    assert np.allclose(ref[:, 1, 1], clear, atol=0.05)
    assert (n_mem == 6).all()
    dep = fc.departure(P, ref)
    assert (dep[:6] < 0.1).all() and (dep[6:] > 0.5).all()


def test_scene_offset_is_measured_and_removed():
    rng = np.random.default_rng(3)
    clear = np.array([-7.0, -7.2, -6.8, -6.1])
    n, ny, nx = 8, 30, 30
    shift = np.linspace(-0.4, 0.4, n)
    P = clear[None, :, None, None] + shift[:, None, None, None] + 0.01 * rng.standard_normal((n, 4, ny, nx))
    so, n_clear, ref = fc.scene_offsets(P)
    assert (n_clear == ny * nx).all()
    assert np.allclose(so - so.mean(), shift - shift.mean(), atol=0.02)
    assert (fc.departure(P - so[:, None, None, None], ref) < 0.1).all()


def test_offset_model_falls_back_to_sun():
    sun = np.array([10.0, 20.0, 30.0])
    om = fc.OffsetModel(a=-0.4, b=1.3, n_trust=1000)
    off, src = om.choose(np.array([0.1, np.nan, 0.0]), np.array([5000, 0, 10]), sun)
    assert list(src) == ["measured", "sun", "sun"]
    assert off[0] == 0.1 and np.isclose(off[1], -0.4 + 1.3 * fc.log_cot(20.0))
    a, b = fc.fit_sun(om.predict(np.linspace(5, 30, 10)), np.linspace(5, 30, 10))
    assert np.isclose(a, -0.4) and np.isclose(b, 1.3)


def test_solar_elevation_is_the_one_from_the_solar_module():
    """fftcloud re-exports it; the accuracy is tested in test_solar.py against scene metadata.

    Note the signature changed when it moved: a single time now gives back a float, where the
    old series always returned a length-1 array.
    """
    from cloudFreeImages import solar

    assert fc.solar_elevation is solar.solar_elevation and fc.log_cot is solar.log_cot
    t = pd.Timestamp("2019-10-01 14:27:28", tz="UTC")
    assert abs(fc.solar_elevation(t, -1580e3, -260e3) - 11.0) < 1.0      # scene-centre MTL value
    assert np.shape(fc.solar_elevation([t, t], -1580e3, -260e3)) == (2,)
