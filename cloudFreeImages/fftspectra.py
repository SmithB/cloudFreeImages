"""Windowed-FFT surface spectra, batched, matching surfStats' ``scale_map_fft2``.

``surfStats/scale_map_fft2.py`` (smithb/surfstats, refactor branch) maps the
power in octave wavelength bands of a raster, one Hanning-windowed FFT per
output cell.  It is a CLI that loops in Python over windows, ~100 s for a
2000 x 1666 image.  This module computes the same ``P``, ``R`` and ``az``
outputs with every window of a block in one ``rfft2`` call, using surfStats'
own ``az_lambda``, ``hanning2``, band definitions and anisotropy measure, so
the numbers are the CLI's (checked against its GeoTIFF output to float32
precision; ``az`` to 3e-4 degrees).  The CLI leaves some further cells NaN
that this module fills -- 244 of 2601 on an 864 x 865 Landsat test image, for
``P`` as much as for the others -- and wherever both have a value they agree.

The surfStats code this needs is copied here (:func:`az_lambda` and
:func:`hanning2`, identical on surfStats' main and refactor branches, and the
anisotropy of ``get_power`` / ``gen_cov`` in :func:`_anisotropy`), so that this
package does not need surfStats installed; ``tests/test_fftspectra.py`` checks
all three against surfStats wherever it is.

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

:func:`scale_map` also returns the CLI's two anisotropy products, computed as
surfStats' ``get_power`` does.  The CLI's fourth product, ``Ps`` (``P`` less
``log10`` of the squared window mean), is left out on purpose: every scale map
here is of the ``log10`` image, whose ``P`` is already contrast relative to
brightness, and the mean of ``log10`` reflectance passes through zero at a
reflectance of 1, where ``Ps`` would blow up.

For the anisotropy, the 2 x 2 second-moment matrix of the wavenumbers about
zero is formed within each band, with weights ``|FFT|^4`` (the power, squared:
``gen_cov`` multiplies the weight into the deviations before squaring them),
and

- ``R`` is ``log10 sqrt(lambda_max / lambda_min)`` of its eigenvalues: 0 for
  an isotropic texture, larger the more the power lines up in one direction.
  The CLI writes ``log10`` of the ratio, and so does this;
- ``az`` is the direction of the eigenvector of ``lambda_max``, in degrees in
  ``[0, 180]``: the direction of the dominant *wavevector*, which lies across
  the features.  For a north-up image it is measured **counterclockwise from
  grid north**, so 0 is power varying north-south (features running east-west)
  and 90 is power varying east-west (features running north-south).  The
  strike of the features, clockwise from grid north, is ``(90 - az) mod 180``.
  It means little where ``R`` is near 0.  ``R`` is never 0 on real data: a
  random, isotropic texture gives a median of 0.1 in the shortest band and 0.3
  in the longest, which has the fewest wavenumbers to average over; regular
  stripes give more than 1.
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
    kx: np.ndarray           # (N, N//2+1) wavenumber along columns (x), rad/px, as rfft2 lays it out
    ky: np.ndarray           # (N, N//2+1) wavenumber along rows (y, increasing down the image)


@dataclass(frozen=True)
class ScaleMap:
    """What surfStats' ``scale_map_fft2`` writes, per band and output cell; see :func:`scale_map`."""
    P: np.ndarray            # (n_bands, ny, nx) float32: log10 band power, as band_power gives it
    R: np.ndarray            # (n_bands, ny, nx) float32: log10 of the anisotropy ratio, >= 0
    az: np.ndarray           # (n_bands, ny, nx) float32: dominant wavevector, deg CCW from grid north, [0, 180]
    geom: FFTGeometry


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
    _, L, kx, ky = az_lambda(N, N, 1, fold=True)
    bins = np.stack([(L >= s) & (L < 2 * s) for s in scales])
    return FFTGeometry(n_lw, scales, N, dec or N // 4, hanning2(N), bins, kx, ky)


def band_power(img: np.ndarray, n_lw: int = 16, take_log: bool = True,
               nodata: float = 0.0, rows_per_block: int = 32, dec: int | None = None):
    """Octave-band log power of *img* in sliding windows.

    Returns ``(P, geom)`` where ``P`` is ``(n_bands, ny_out, nx_out)``
    float32.  Output cell ``(i, j)`` is centred at input pixel-edge
    coordinates ``(i dec, j dec)``; see :func:`output_transform`.
    """
    m = _scale_map(img, n_lw, take_log, nodata, rows_per_block, dec, anisotropy=False)
    return m.P, m.geom


def scale_map(img: np.ndarray, n_lw: int = 16, take_log: bool = True,
              nodata: float = 0.0, rows_per_block: int = 32, dec: int | None = None) -> ScaleMap:
    """:func:`band_power` plus the anisotropy of each band: ``ScaleMap(P, R, az, geom)``.

    ``P`` is :func:`band_power`'s, to the bit.  ``R`` and ``az`` are the CLI's ``_R_fft2`` and
    ``_az_fft2`` products (see the module docstring for what they mean and which way ``az``
    turns), NaN wherever ``P`` is.  They add about a tenth to the time ``P`` takes alone.
    """
    return _scale_map(img, n_lw, take_log, nodata, rows_per_block, dec, anisotropy=True)


def _anisotropy(cov: np.ndarray):
    """``(log10 R, az)`` of stacked 2 x 2 wavenumber moment matrices (..., 2, 2), as get_power does."""
    bad = ~np.isfinite(cov).all(axis=(-2, -1))
    cov = np.where(bad[..., None, None], np.eye(2), cov)          # NaNs make eigh fail
    e_vals, e_vecs = np.linalg.eigh(cov)                          # ascending; columns are vectors
    az = np.degrees(np.arctan2(e_vecs[..., 0, 1], e_vecs[..., 1, 1]))
    az[az < 0] += 180.0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r = np.log10(np.sqrt(e_vals[..., 1] / e_vals[..., 0]))
    log_r[(e_vals[..., 0] <= 0) | (e_vals[..., 1] < 0) | bad] = np.nan
    az[bad] = np.nan
    return log_r, az


def _scale_map(img, n_lw, take_log, nodata, rows_per_block, dec, anisotropy) -> ScaleMap:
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
    nb = len(g.scales)
    bins = g.bins.reshape(nb, -1).T.astype("float64")      # (nk, nb)
    out = np.full((nb, ny, nx), np.nan, "float32")
    if anisotropy:
        # Per band, sum over its wavenumbers of kx^2, ky^2 and kx ky, each weighted by the
        # squared power; divided by the summed squared window, as get_power passes Wsum2.
        kx, ky = g.kx.ravel()[:, None], g.ky.ravel()[:, None]
        moments = np.concatenate([bins * kx * kx, bins * ky * ky, bins * kx * ky], 1)   # (nk, 3 nb)
        wsum2 = float((win * win).sum())
        R = np.full((nb, ny, nx), np.nan, "float32")
        az = np.full((nb, ny, nx), np.nan, "float32")
    for r0 in range(0, ny, rows_per_block):
        r1 = min(ny, r0 + rows_per_block)
        sub = zp[r0 * dec: (r1 - 1) * dec + N, :]
        w = sliding_window_view(sub, (N, N))[::dec, ::dec][:, :nx]   # (nr, nx, N, N)
        ok = np.isfinite(w).all(axis=(2, 3))
        if not ok.any():
            continue
        ww = w[ok]
        ww = (ww - ww.mean(axis=(1, 2), keepdims=True)) * win
        pw = (np.abs(np.fft.rfft2(ww)) ** 2).reshape(len(ww), -1)
        P = pw @ bins
        with np.errstate(divide="ignore"):
            P = np.log10(np.where(P > 0, P, np.nan) / float(N) ** 4)
        blk = np.full((r1 - r0, nx, nb), np.nan)
        blk[ok] = P
        out[:, r0:r1] = np.moveaxis(blk, -1, 0)
        if anisotropy:
            c = (np.square(pw, out=pw) @ moments) / wsum2              # (n, 3 nb)
            cxx, cyy, cxy = c[:, :nb], c[:, nb:2 * nb], c[:, 2 * nb:]
            cov = np.stack([np.stack([cxx, cxy], -1), np.stack([cxy, cyy], -1)], -2)   # (n, nb, 2, 2)
            for dst, v in zip((R, az), _anisotropy(cov)):
                v[~np.isfinite(P)] = np.nan                            # as the CLI: no P, no az
                blk[ok] = v
                dst[:, r0:r1] = np.moveaxis(blk, -1, 0)
    if anisotropy:
        return ScaleMap(out, R, az, g)
    return ScaleMap(out, None, None, g)


def output_transform(transform, geom: FFTGeometry):
    """Affine of :func:`band_power`'s output, given the input's (north-up)."""
    from affine import Affine

    T = transform
    # cell k is centred on input pixel edge k dec
    h = geom.dec / 2
    return Affine(T.a * geom.dec, 0.0, T.c - T.a * h, 0.0, T.e * geom.dec, T.f - T.e * h)
