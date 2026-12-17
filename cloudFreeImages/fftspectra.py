"""Windowed-FFT surface spectra, batched, matching surfStats' ``scale_map_fft2``.

``surfStats/scale_map_fft2.py`` (smithb/surfstats, refactor branch) maps the
power in octave wavelength bands of a raster, one Hanning-windowed FFT per
output cell.  It is a CLI that loops in Python over windows, ~100 s for a
2000 x 1666 image.  This module computes the same ``P`` output with every
window of a block in one ``rfft2`` call, using surfStats' own ``az_lambda``,
``hanning2`` and band definitions, so the numbers are the CLI's (checked
against its GeoTIFF output to float32 precision).  Those two functions are
copied below (:func:`az_lambda`, :func:`hanning2`, identical on surfStats'
main and refactor branches) so that this package does not need surfStats
installed; ``tests/test_fftspectra.py`` checks the copies against surfStats
wherever it is.

Geometry, with ``N_LW`` the largest scale in pixels:

- scales ``2, 4, ..., N_LW`` px; band *b* holds wavelengths ``[s_b, 2 s_b)``;
- the window is ``N = 2 N_LW`` px, and output cells are ``dec = N / 4`` px
  apart (the CLI's spacing; pass ``dec`` to keep a finer grid with a larger
  window);
- output cell ``k`` is the window covering input pixels
  ``[k dec - N/2, k dec + N/2)``, so its centre lies at pixel edge
  ``k dec``; the output grid is offset by ``-dec/2`` px, as the CLI's is.
  Cells whose window runs off the image are NaN, so the output keeps the
  CLI's ``int(n / dec)`` size.
- a window containing any nodata pixel is NaN, as in the CLI.

``P`` is ``log10(sum |FFT|^2 / N^4)`` over the band, of the mean-removed,
windowed image (of ``log10`` of the image when ``take_log``, which makes the
power a measure of *relative* contrast and so insensitive to illumination
scaling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class FFTGeometry:
    n_lw: int
    scales: np.ndarray       # px
    N: int                   # window, px
    dec: int                 # output spacing, px
    window: np.ndarray       # (N, N) Hanning
    bins: np.ndarray         # (n_bands, N, N//2+1) bool


def az_lambda(nx: int, ny: int, dx: float, fold: bool = False):
    """``(az, L, kx, ky)`` of an FFT grid: azimuth and wavelength of every frequency bin.

    Copied from ``surfStats.scaleMap.spec_utils.az_lambda``.  With *fold*, the x axis holds
    only the non-negative frequencies, as ``rfft2`` returns them.
    """
    eps = 1e-10
    ky_ax = 2 * np.pi * np.r_[eps, np.arange(1, ny / 2), np.arange(-ny / 2, 0.0)] / ny / dx
    if fold:
        kx_ax = 2 * np.pi * np.r_[eps, np.arange(1.0, nx / 2 + 1)] / nx / dx
    else:
        kx_ax = 2 * np.pi * np.r_[eps, np.arange(1.0, nx / 2), np.arange(-nx / 2, 0.0)] / nx / dx
    kx, ky = np.meshgrid(kx_ax, ky_ax)
    L = 2 * np.pi / np.sqrt(kx ** 2 + ky ** 2)
    L[0, 0] = 2 * nx * dx
    return np.arctan2(ky, kx), L, kx, ky


def hanning2(n: int) -> np.ndarray:
    """Radially symmetric (n, n) Hanning window, zero beyond radius n/2.  Copied from surfStats."""
    x = np.arange(-(n / 2 - 0.5), (n / 2 - 0.5) + 1)
    x, y = np.meshgrid(x, x)
    r = np.sqrt(x ** 2 + y ** 2)
    w = 0.5 + 0.5 * np.cos(2 * np.pi * r / (n + 1))
    w[r > n / 2] = 0.0
    return w


def geometry(n_lw: int, dec: int | None = None) -> FFTGeometry:
    scales = 2.0 ** np.arange(1, 1 + int(np.log2(n_lw)))
    N = int(scales[-1] * 2)
    _, L, _, _ = az_lambda(N, N, 1, fold=True)
    bins = np.stack([(L >= s) & (L < 2 * s) for s in scales])
    return FFTGeometry(n_lw, scales, N, dec or N // 4, hanning2(N), bins)


def band_power(img: np.ndarray, n_lw: int = 16, take_log: bool = True,
               nodata: float = 0.0, rows_per_block: int = 32, dec: int | None = None):
    """Octave-band log power of *img* in sliding windows.

    Returns ``(P, geom)`` where ``P`` is ``(n_bands, ny_out, nx_out)``
    float32.  Output cell ``(i, j)`` is centred at input pixel-edge
    coordinates ``(i dec, j dec)``; see :func:`output_transform`.
    """
    g = geometry(n_lw, dec)
    N, dec = g.N, g.dec
    z = np.asarray(img, dtype="float64")
    bad = ~np.isfinite(z) | (z == nodata)
    if take_log:
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.log10(np.where(bad, np.nan, z))
    z[bad] = np.nan
    lead = N // 2
    H, W = z.shape
    ny, nx = H // dec, W // dec
    zp = np.full((lead + ny * dec + N, lead + nx * dec + N), np.nan)
    h, w_ = min(H, zp.shape[0] - lead), min(W, zp.shape[1] - lead)
    zp[lead:lead + h, lead:lead + w_] = z[:h, :w_]
    win = g.window
    bins = g.bins.reshape(len(g.scales), -1).T.astype("float64")      # (nk, nb)
    out = np.full((len(g.scales), ny, nx), np.nan, "float32")
    for r0 in range(0, ny, rows_per_block):
        r1 = min(ny, r0 + rows_per_block)
        sub = zp[r0 * dec: (r1 - 1) * dec + N, :]
        w = sliding_window_view(sub, (N, N))[::dec, ::dec][:, :nx]   # (nr, nx, N, N)
        ok = np.isfinite(w).all(axis=(2, 3))
        if not ok.any():
            continue
        ww = w[ok]
        ww = (ww - ww.mean(axis=(1, 2), keepdims=True)) * win
        pw = np.abs(np.fft.rfft2(ww)) ** 2
        P = pw.reshape(len(ww), -1) @ bins
        with np.errstate(divide="ignore"):
            P = np.log10(np.where(P > 0, P, np.nan) / float(N) ** 4)
        blk = np.full((r1 - r0, nx, len(g.scales)), np.nan)
        blk[ok] = P
        out[:, r0:r1] = np.moveaxis(blk, -1, 0)
    return out, g


def output_transform(transform, geom: FFTGeometry):
    """Affine of :func:`band_power`'s output, given the input's (north-up)."""
    from affine import Affine

    T = transform
    # cell k is centred on input pixel edge k dec
    h = geom.dec / 2
    return Affine(T.a * geom.dec, 0.0, T.c - T.a * h, 0.0, T.e * geom.dec, T.f - T.e * h)
