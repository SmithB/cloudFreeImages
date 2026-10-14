"""Per-cell cloud test from windowed-FFT texture spectra, against a pooled clear reference.

Each image's red band (top-of-atmosphere reflectance on a common grid) is cut
into overlapping 7.68 km windows every 480 m, and each window's octave-band
power of the *log* image is computed (:func:`spectra`, via
:mod:`cloudFreeImages.fftspectra`).  Clear ice has a characteristic texture;
cloud changes it.

The classifier, as tested in ``notebooks/fft_reference_options.py``:

1. **Seam repair.**  60 m images decoded from reduced-resolution JPEG2000 carry
   one-pixel dark lines where a no-data boundary is blurred; a single line
   dominates a window's power.  :func:`seam_free` replaces them first.
2. **One reference for all seasons, fixed in space.**  At each cell the clear
   reference spectrum is the median of the tightest cluster of images
   (:func:`reference`); pooling every season gives sparse seasons a reference,
   and the rough/smooth pattern is close enough to fixed in space that images
   need not be moved with the ice.
3. **Scene offset.**  A uniform shift of the whole spectrum is mostly scene-wide
   (sun elevation, through surface shading) and is removed per image.  It is
   measured as the median offset of the image's cells whose spectral *shape*
   matches the reference; where too few cells do, it is predicted from sun
   elevation, ``a + b log10(cot elev)`` (:func:`scene_offsets`,
   :func:`fit_sun`, :class:`OffsetModel`).
4. **Departure** = RMS over bands of (offset-corrected spectrum - reference);
   a cell is cloudy where it reaches the threshold.

Other sensors (Landsat 8) are compared after removing a per-band curve, their
median departure from the reference over clear cells (:func:`sensor_curve`),
and with their own sun fit.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

K_NN = 3            # neighbours that define a candidate's spread
TAU0 = 0.15         # smallest membership radius (RMS log10)
MIN_CAND = 4        # candidates needed for a reference
SEAM_RATIO = 0.35   # a pixel darker than this x its 5 x 5 median is a seam
SHAPE_CLEAR = 0.1   # shape departure below which a cell counts as clear for the offset
MIN_CLEAR = 200     # shape-clear cells needed to measure a scene offset at all
N_TRUST = 1000      # ... and to prefer it over the sun prediction


# ------------------------------------------------------------------ spectra
def seam_free(a, ratio: float = SEAM_RATIO, nodata: float = 0):
    """Replace one-pixel dark seams (< ratio x the 5 x 5 median) with that median.

    Returns the repaired float32 image and the number of pixels replaced.
    """
    from scipy import ndimage as ndi
    a = np.asarray(a, "float32")
    v = np.isfinite(a) & (a != nodata)
    med = ndi.median_filter(np.where(v, a, np.nan), 5, mode="nearest")
    with np.errstate(invalid="ignore"):
        m = v & (a < ratio * med)
    out = a.copy()
    out[m] = med[m]
    return out, int(m.sum())


def spectra(img, n_lw: int = 64, dec: int = 8, nodata: float = 0, repair: bool = True):
    """Seam-repaired octave-band log power: ``(P (n_bands, ny, nx), geometry, n_repaired)``."""
    from .fftspectra import band_power
    a, n = seam_free(img, nodata=nodata) if repair else (np.asarray(img, "float32"), 0)
    P, g = band_power(a, n_lw, take_log=True, nodata=nodata, dec=dec,
                      rows_per_block=max(1, 32 * 16 ** 2 // n_lw ** 2))
    return P, g, n


# ------------------------------------------------------------------ sun
def solar_elevation(t_utc, x: float, y: float, crs: int = 3031):
    """Solar elevation (deg) at (x, y) in *crs*, NOAA approximation (~0.1 deg)."""
    import pandas as pd
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    t = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(t_utc), utc=True))
    doy = t.dayofyear.values
    hr = (t.hour + t.minute / 60 + t.second / 3600).values
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(cz, -1, 1)))


def log_cot(sun_el):
    return np.log10(1 / np.tan(np.radians(sun_el)))


# ------------------------------------------------------------------ reference
def reference(P, cand, k_nn: int = K_NN, tau0: float = TAU0, min_cand: int = MIN_CAND):
    """Per-cell tight-cluster reference among candidates.

    P (n, nb, ny, nx); cand (n, ny, nx) bool.  At each cell the seed is the
    candidate whose k_nn nearest candidates (RMS distance over bands) are
    closest; members are the candidates within max(tau0, 1.5 x that spread) of
    the seed; the reference is their per-band median.  Returns
    ``(ref (nb, ny, nx), n_members (ny, nx), spread (ny, nx))``.
    """
    n, nb, ny, nx = P.shape
    ref = np.full((nb, ny, nx), np.nan, "float32")
    n_mem = np.zeros((ny, nx), "int16")
    spread = np.full((ny, nx), np.nan, "float32")
    Pf = P.reshape(n, nb, -1)
    cf = cand.reshape(n, -1)
    step = max(16, int(2e8 // (n * n * nb * 8)))            # ~200 MB for the (m, n, n, nb) block
    for p0 in range(0, ny * nx, step):
        sl = slice(p0, min(ny * nx, p0 + step))
        X = np.moveaxis(Pf[:, :, sl], -1, 0)                       # (m, n, nb)
        ok = cf[:, sl].T & np.isfinite(X).all(-1)                  # (m, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            D = np.sqrt(np.nanmean((X[:, :, None, :] - X[:, None, :, :]) ** 2, -1))  # (m, n, n)
        D[~ok[:, :, None] | ~ok[:, None, :]] = np.inf
        idx = np.arange(n)
        D[:, idx, idx] = np.inf
        a = np.sort(D, -1)[:, :, :k_nn].mean(-1)                   # (m, n)
        a[ok.sum(1) < min_cand] = np.inf
        seed = np.argmin(a, 1)
        m_idx = np.arange(X.shape[0])
        good = np.isfinite(a[m_idx, seed])
        tau = np.maximum(tau0, 1.5 * a[m_idx, seed])
        mem = (D[m_idx, seed] <= tau[:, None]) | (idx[None] == seed[:, None])
        mem &= ok & good[:, None]
        Xm = np.where(mem[:, :, None], X, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = np.nanmedian(Xm, 1)                                # (m, nb)
        ref.reshape(nb, -1)[:, sl] = r.T
        n_mem.reshape(-1)[sl] = mem.sum(1)
        spread.reshape(-1)[sl] = np.where(good, a[m_idx, seed], np.nan)
    return ref, n_mem, spread


def departure(P, ref):
    """RMS over bands of P - ref; P (n, nb, ny, nx) or (nb, ny, nx)."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.mean((P - (ref[None] if P.ndim == 4 else ref)) ** 2, -3))


def offset_shape(P, ref):
    """Mean departure over bands (offset) and the RMS of the rest (shape), per image and cell."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = P - ref[None]
        off = np.nanmean(d, 1)
        shape = np.sqrt(np.nanmean((d - off[:, None]) ** 2, 1))
    return off, shape


def measure_offsets(P, ref, shape_clear: float = SHAPE_CLEAR, min_clear: int = MIN_CLEAR):
    """Median offset of each image's shape-clear cells (NaN with fewer than min_clear)."""
    off, shape = offset_shape(P, ref)
    clear = shape < shape_clear
    n_clear = clear.sum((1, 2))
    so = np.array([np.median(off[i][clear[i]]) if n_clear[i] >= min_clear else np.nan for i in range(len(P))])
    return so, n_clear


def scene_offsets(P, cand=None, n_iter: int = 3, verbose: bool = False):
    """Measured scene offsets, iterated with a pooled reference of the corrected spectra.

    Returns ``(offsets, n_shape_clear, reference)``; images with too few
    shape-clear cells keep NaN.
    """
    cand = np.isfinite(P).all(1) if cand is None else cand
    so = np.zeros(len(P))
    for it in range(n_iter):
        ref, _, _ = reference(P - so[:, None, None, None], cand)
        d_so, n_clear = measure_offsets(P - so[:, None, None, None], ref)
        so = so + np.nan_to_num(d_so)
        if verbose:
            print(f"  scene offsets, iteration {it + 1}: max change {np.nanmax(np.abs(d_so)):.3f}", flush=True)
    so = np.where(n_clear >= MIN_CLEAR, so, np.nan)
    return so, n_clear, ref


def fit_sun(offsets, sun_el):
    """Least-squares a, b of offset = a + b log10(cot elev), over finite offsets."""
    ok = np.isfinite(offsets)
    b, a = np.polyfit(log_cot(np.asarray(sun_el)[ok]), np.asarray(offsets)[ok], 1)
    return float(a), float(b)


@dataclass
class OffsetModel:
    """Scene offsets: measured where trusted, else predicted from sun elevation."""
    a: float
    b: float
    n_trust: int = N_TRUST

    def predict(self, sun_el):
        return self.a + self.b * log_cot(sun_el)

    def choose(self, measured, n_clear, sun_el):
        """Offsets to remove, and where each came from ('measured' or 'sun')."""
        use = np.isfinite(measured) & (np.asarray(n_clear) >= self.n_trust)
        return np.where(use, measured, self.predict(sun_el)), np.where(use, "measured", "sun")


def sensor_curve(P, ref, n_iter: int = 4):
    """Per-band median departure of another sensor's spectra from *ref* over its clear cells.

    The curve has zero mean over bands (the uniform part is the scene offset).
    Returns ``(curve (nb,), offsets (n,), n_clear (n,))``.
    """
    # One image at a time: whole-stack temporaries (some float64) need several
    # times the stack's size, too much for ~900 Landsat overpasses in 8 GB.
    curve = np.zeros(P.shape[1])
    so = np.full(len(P), np.nan)
    n_clear = np.zeros(len(P), int)
    for _ in range(n_iter):
        per = np.full((len(P), len(curve)), np.nan)
        for i in range(len(P)):
            off, shape = offset_shape((P[i] - curve[:, None, None])[None], ref)
            clear = shape[0] < SHAPE_CLEAR
            n_clear[i] = clear.sum()
            so[i] = np.median(off[0][clear]) if n_clear[i] >= MIN_CLEAR else np.nan
            if np.isfinite(so[i]):
                r = P[i] - np.float64(so[i]) - ref
                per[i] = np.nanmedian(r[:, clear], 1)
        curve = np.nanmedian(per, 0)
        curve -= curve.mean()
    return curve, so, n_clear
