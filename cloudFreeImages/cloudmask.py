"""Per-pixel cloud masks from correlation with motion-corrected partners.

A clear pixel shows the ice surface, and the ice surface is still there —
displaced by the ice flow — in a clear image of the same place taken days or
weeks later.  A cloud is not: it will not be at that place, moved by that
amount, in another image.  So a pixel of a *target* image is clear if its
local texture correlates with a *partner* image sampled where the ice has
moved to.

The predicted motion comes from the ITS_LIVE annual velocity composite.
Two things make it wrong by more than a pixel over a long interval, so each
partner is first *fitted* on a sample of tiles: a single speed scale (fast
glaciers run tens of percent off their annual mean within a season) and a
single translation (L1 scenes from different paths are co-registered only
to tens of metres).  After that, correlation is evaluated at the fitted
offset with at most a small search — searching widely lets noise find a
spurious peak and raises the correlation of cloud towards that of ice.

A low correlation cannot say *which* image was cloudy, so several partners
are used and each pixel keeps its best correlation: one clear partner is
enough to vouch for a clear target pixel.  And a partner with no texture at
a pixel cannot vouch for anything there, so such pixels are reported as
*undetermined* rather than cloudy.

Typical use::

    from cloudFreeImages.cloudmask import read_image, cloud_mask

    target = read_image("LC08_231-113_231-114_20191024_B4.tif", date="2019-10-24")
    partners = [read_image(p, date=d) for p, d in (
        ("LC08_231-113_231-114_20191109_B4.tif", "2019-11-09"),
        ("LC08_231-113_231-114_20191227_B4.tif", "2019-12-27"))]
    cm = cloud_mask(target, partners)
    cm.write_geotiff("LC08_20191024_cloudmask.tif")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

logger = logging.getLogger(__name__)

#: Class values written by :meth:`CloudMask.write_geotiff`.
NODATA, CLEAR, CLOUDY, UNDETERMINED = 0, 1, 2, 3


@dataclass(frozen=True)
class MaskParams:
    """Settings for :func:`cloud_mask`, in metres wherever it matters.

    Working in metres keeps one set of numbers valid for Landsat (15-30 m)
    and Sentinel-2 (10 m) alike.

    The two thresholds were tuned over the Pine Island Glacier trunk
    (``notebooks/cloudmask_thresholds_pig.py``); see that script before
    trusting them elsewhere.
    """

    window_m: float = 240.0
    """Side of the square correlation window."""
    highpass_m: float = 120.0
    """Gaussian sigma removed from each image before correlating: shading,
    illumination gradients and cloud brightness are all smoother than this."""
    search_m: float = 30.0
    """Half-width of the residual search around the fitted offset."""
    ncc_clear: float = 0.5
    """Best-partner correlation at or above which a pixel is clear."""
    min_contrast: float = 0.004
    """Local texture a partner needs to vouch for a pixel: the standard
    deviation of the high-passed image over the window, as a fraction of its
    local brightness.  Below it the pixel is *undetermined*."""
    smooth_m: float = 240.0
    """Box smoothing applied to the correlation before thresholding."""
    min_partner_ncc: float = 0.3
    """Partners whose fitted median correlation over the fitting tiles is
    below this are not used (mostly cloudy, or barely overlapping); a
    useless partner only adds noise to the best-of-partners correlation."""
    fit_max_scale_error: float = 0.4
    """Largest departure of the true speed from the composite the partner fit
    looks for (0.4 = within 40%)."""
    fit_shift_m: float = 90.0
    """Largest global translation the partner fit looks for."""
    fit_tiles: int = 16
    """Number of tiles, spread from slow to fast ice, the fit uses."""
    fit_tile_m: float = 6_000.0
    """Side of each fitting tile."""


# ------------------------------------------------------------------ #
# Images                                                               #
# ------------------------------------------------------------------ #

@dataclass
class Image:
    """One band of one acquisition, on a north-up projected grid."""

    data: np.ndarray
    """``float32`` values; ``NaN`` where there is no data."""
    transform: "object"
    """Affine transform (rasterio convention)."""
    crs: "object"
    date: pd.Timestamp
    name: str = ""

    @property
    def res(self) -> float:
        return float(self.transform.a)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape


def read_image(path: "str | Path", date, name: Optional[str] = None,
               nodata: Optional[float] = 0.0) -> Image:
    """Read band 1 of a GeoTIFF as an :class:`Image`.

    *nodata* overrides the file's own nodata value; the mosaics written by
    :func:`~cloudFreeImages.downloader.download_scenes_mosaic` use 0.
    """
    import rasterio

    with rasterio.open(path) as src:
        a = src.read(1).astype("float32")
        fill = src.nodata if nodata is None else nodata
        if fill is not None:
            a[a == fill] = np.nan
        if abs(src.transform.b) > 0 or abs(src.transform.d) > 0 or src.transform.e >= 0:
            raise ValueError(f"{path}: only north-up, unrotated grids are supported")
        # GDAL warps to a fixed bbox often leave pixels a hair off square
        # (30 x 29.992 m); anything within 0.1% is treated as square.
        if not np.isclose(src.transform.a, -src.transform.e, rtol=1e-3):
            raise ValueError(f"{path}: pixels must be square")
        return Image(a, src.transform, src.crs, pd.Timestamp(date),
                     name or Path(path).stem)


def _same_grid(a: Image, b: Image) -> bool:
    return a.shape == b.shape and np.allclose(tuple(a.transform)[:6], tuple(b.transform)[:6])


# ------------------------------------------------------------------ #
# Velocity                                                             #
# ------------------------------------------------------------------ #

def composite_velocity(image: Image, year: Optional[int] = None,
                       cubes=None) -> tuple[np.ndarray, np.ndarray]:
    """ITS_LIVE annual-composite ``vx``, ``vy`` (m/yr) on *image*'s pixels.

    Adjacent composite tiles are joined before interpolating so there is no
    seam between them.  Pixels with no composite velocity (rock, open
    water) are returned as 0 — no motion predicted.
    """
    import xarray as xr

    from .catalog import find_cubes
    from .cube import _open_zarr
    from .roi import ROI

    ny, nx = image.shape
    T = image.transform
    xs = T.c + (np.arange(nx) + 0.5) * T.a
    ys = T.f + (np.arange(ny) + 0.5) * T.e
    margin = 1_000.0
    bbox = (xs[0] - margin, ys[-1] - margin, xs[-1] + margin, ys[0] + margin)
    if cubes is None:
        cubes = find_cubes(ROI(bbox=bbox, crs=image.crs.to_epsg() or image.crs))
    year = int(year if year is not None else image.date.year)

    parts = []
    for ref in cubes:
        if not ref.composite_path:
            continue
        ds = _open_zarr(ref.composite_path)
        k = int(np.argmin(np.abs(pd.to_datetime(ds["time"].values).year - year)))
        sub = ds[["vx", "vy"]].isel(time=k).sel(
            x=slice(bbox[0], bbox[2]), y=slice(bbox[3], bbox[1]))
        if sub.sizes["x"] and sub.sizes["y"]:
            parts.append(sub.load())
    if not parts:
        logger.warning("No ITS_LIVE composite covers %s; assuming no motion", image.name)
        return np.zeros(image.shape, "float32"), np.zeros(image.shape, "float32")

    gx, gy = xr.DataArray(xs, dims="x"), xr.DataArray(ys, dims="y")
    try:
        # Tiles that abut on one grid join into one field, so pixels between
        # the last cell of one tile and the first of the next interpolate
        # across the join instead of falling into a gap.
        merged = xr.combine_by_coords(parts, combine_attrs="drop_conflicts") \
            if len(parts) > 1 else parts[0]
        merged = merged.sortby("x").sortby("y", ascending=False)
        on_grid = [merged.interp(x=gx, y=gy)]
    except ValueError:                      # overlapping tiles: first wins
        on_grid = [p.sortby("x").sortby("y", ascending=False).interp(x=gx, y=gy)
                   for p in parts]
        on_grid += [p.sortby("x").sortby("y", ascending=False).interp(
            x=gx, y=gy, method="nearest", kwargs={"fill_value": None}) for p in parts]
    vx = np.full(image.shape, np.nan, "float32")
    vy = np.full(image.shape, np.nan, "float32")
    for g in on_grid:
        gap = ~np.isfinite(vx)
        vx[gap] = g["vx"].values[gap]
        vy[gap] = g["vy"].values[gap]
    return np.nan_to_num(vx), np.nan_to_num(vy)


# ------------------------------------------------------------------ #
# Correlation primitives                                              #
# ------------------------------------------------------------------ #

def _px(metres: float, res: float, minimum: int = 1) -> int:
    return max(minimum, int(round(metres / res)))


def highpass(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Remove structure smoother than *sigma_px*; ``NaN`` stays ``NaN``."""
    valid = np.isfinite(a)
    filled = np.where(valid, a, 0.0).astype("float32")
    w = ndi.gaussian_filter(valid.astype("float32"), sigma_px)
    smooth = ndi.gaussian_filter(filled, sigma_px) / np.maximum(w, 1e-6)
    return np.where(valid, a - smooth, np.nan).astype("float32")


def local_contrast(raw: np.ndarray, hp: np.ndarray, window_px: int) -> np.ndarray:
    """Local std of *hp* over the window, as a fraction of local brightness."""
    valid = np.isfinite(hp)
    h = np.where(valid, hp, 0.0)
    r = np.where(valid, raw, 0.0)
    n = ndi.uniform_filter(valid.astype("float32"), window_px)
    m1 = ndi.uniform_filter(h, window_px) / np.maximum(n, 1e-6)
    m2 = ndi.uniform_filter(h * h, window_px) / np.maximum(n, 1e-6)
    mean = ndi.uniform_filter(r, window_px) / np.maximum(n, 1e-6)
    std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    out = std / np.maximum(np.abs(mean), 1e-6)
    return np.where(n > 0.5, out, np.nan).astype("float32")


def local_ncc(a: np.ndarray, b: np.ndarray, window_px: int) -> np.ndarray:
    """Normalised cross-correlation of *a* and *b* in a sliding window.

    Computed with box filters, so the cost does not depend on the window.
    ``NaN`` in either input is excluded; windows less than half valid are
    returned as ``NaN``.
    """
    valid = np.isfinite(a) & np.isfinite(b)
    a0 = np.where(valid, a, 0.0).astype("float32")
    b0 = np.where(valid, b, 0.0).astype("float32")
    n = ndi.uniform_filter(valid.astype("float32"), window_px)
    inv = 1.0 / np.maximum(n, 1e-6)
    ma = ndi.uniform_filter(a0, window_px) * inv
    mb = ndi.uniform_filter(b0, window_px) * inv
    cov = ndi.uniform_filter(a0 * b0, window_px) * inv - ma * mb
    va = ndi.uniform_filter(a0 * a0, window_px) * inv - ma * ma
    vb = ndi.uniform_filter(b0 * b0, window_px) * inv - mb * mb
    ncc = cov / np.sqrt(np.maximum(va * vb, 1e-12))
    return np.where(n > 0.5, np.clip(ncc, -1.0, 1.0), np.nan).astype("float32")


def _sample(img: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear sample of *img* at fractional (rows, cols); ``NaN`` outside."""
    valid = np.isfinite(img).astype("float32")
    v = ndi.map_coordinates(np.nan_to_num(img), [rows, cols], order=1,
                            mode="constant", cval=0.0)
    w = ndi.map_coordinates(valid, [rows, cols], order=1, mode="constant", cval=0.0)
    return np.where(w > 0.99, v, np.nan).astype("float32")


@dataclass(frozen=True)
class Motion:
    """Displacement of the partner relative to the target, in pixels.

    The partner is sampled at ``(row + drow, col + dcol)`` so that it lines
    up with the target: ``drow, dcol = scale * dt * (vrow, vcol) + shift``.
    """

    vrow: np.ndarray       # px / day
    vcol: np.ndarray       # px / day
    dt_days: float
    scale: float = 1.0
    shift: tuple[float, float] = (0.0, 0.0)

    def offsets(self, rs=slice(None), cs=slice(None)):
        k = self.scale * self.dt_days
        return (k * self.vrow[rs, cs] + self.shift[0],
                k * self.vcol[rs, cs] + self.shift[1])


def _warp(partner_hp: np.ndarray, motion: Motion, rs=slice(None), cs=slice(None)) -> np.ndarray:
    ny, nx = partner_hp.shape
    r0 = rs.start or 0
    c0 = cs.start or 0
    drow, dcol = motion.offsets(rs, cs)
    R, C = np.mgrid[0:drow.shape[0], 0:drow.shape[1]].astype("float32")
    return _sample(partner_hp, R + r0 + drow, C + c0 + dcol)


def _best_over_shifts(t_hp, p_warped, window_px, step_px, half_steps):
    """Max NCC over integer shifts of the already-warped partner."""
    best = None
    for i in range(-half_steps, half_steps + 1):
        for j in range(-half_steps, half_steps + 1):
            s = p_warped if (i == 0 and j == 0) else ndi.shift(
                p_warped, (-i * step_px, -j * step_px), order=0, mode="constant", cval=np.nan)
            c = local_ncc(t_hp, s, window_px)
            best = c if best is None else np.fmax(best, c)
    return best


# ------------------------------------------------------------------ #
# Partner fitting                                                      #
# ------------------------------------------------------------------ #

@dataclass
class PartnerFit:
    name: str
    dt_days: float
    scale: float
    shift_m: tuple[float, float]
    """Fitted global translation (rows, cols), in metres."""
    fit_ncc: float
    """Median correlation over the fitting tiles at the fitted motion."""
    unfitted_ncc: float
    """The same, with scale 1 and no shift — what the fit bought."""
    used: bool = True
    """False if the partner fell below ``min_partner_ncc`` and was skipped."""


def _fit_tiles(speed: np.ndarray, valid: np.ndarray, tile_px: int, n: int):
    ny, nx = speed.shape
    tile_px = min(tile_px, ny, nx)
    cands = []
    for r in range(0, ny - tile_px + 1, tile_px):
        for c in range(0, nx - tile_px + 1, tile_px):
            v = valid[r:r + tile_px, c:c + tile_px].mean()
            if v > 0.8:
                cands.append((float(np.nanmean(speed[r:r + tile_px, c:c + tile_px])), r, c))
    if not cands:
        return [(slice(0, ny), slice(0, nx))]
    cands.sort()
    idx = np.unique(np.linspace(0, len(cands) - 1, min(n, len(cands))).round().astype(int))
    return [(slice(r, r + tile_px), slice(c, c + tile_px)) for _, r, c in (cands[i] for i in idx)]


def _tile_offset(t: np.ndarray, p: np.ndarray, reach: int):
    """Residual integer-plus-subpixel offset of *p* against *t*, by FFT.

    Returns ``(drow, dcol, peak)`` where *p* sampled at ``(r + drow, c + dcol)``
    best matches *t*, and *peak* is the normalised correlation there.
    """
    valid = np.isfinite(t) & np.isfinite(p)
    if valid.mean() < 0.5:
        return None
    a = np.where(valid, t, 0.0); b = np.where(valid, p, 0.0)
    a = (a - a[valid].mean()) * valid; b = (b - b[valid].mean()) * valid
    na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    if na == 0 or nb == 0:
        return None
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    xc = np.fft.irfft2(np.conj(fa) * fb, s=a.shape) / (na * nb)
    xc = np.fft.fftshift(xc)
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    win = xc[cy - reach:cy + reach + 1, cx - reach:cx + reach + 1]
    i, j = np.unravel_index(np.argmax(win), win.shape)

    def refine(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d >= 0 else 0.5 * (m1 - p1) / d

    di = refine(win[i - 1, j], win[i, j], win[i + 1, j]) if 0 < i < win.shape[0] - 1 else 0.0
    dj = refine(win[i, j - 1], win[i, j], win[i, j + 1]) if 0 < j < win.shape[1] - 1 else 0.0
    return i - reach + di, j - reach + dj, float(win[i, j])


def fit_partner(t_hp: np.ndarray, p_hp: np.ndarray, motion: Motion, res: float,
                params: MaskParams, name: str = "") -> tuple[Motion, PartnerFit]:
    """Fit one speed scale and one translation for a partner.

    On each of a spread of tiles, from slow to fast ice, the partner is
    warped by the composite motion and the leftover offset found by FFT
    cross-correlation.  A wrong speed leaves an offset proportional to the
    tile's displacement, a mis-registration a constant one, so

        leftover = (scale - 1) * dt * v_tile + shift

    is solved by least squares across tiles — slow tiles pin the shift and
    fast tiles pin the scale.  Tiles that disagree (cloud, a weak peak) are
    dropped and the fit repeated.  The fit is kept only if it raises the
    median local correlation over the tiles.
    """
    win = _px(params.window_m, res, 3)
    speed = np.hypot(motion.vrow, motion.vcol)
    tiles = _fit_tiles(speed, np.isfinite(t_hp) & np.isfinite(p_hp),
                       _px(params.fit_tile_m, res, 64), params.fit_tiles)
    base = Motion(motion.vrow, motion.vcol, motion.dt_days)

    def score(m: Motion) -> float:
        vals = [np.nanmedian(local_ncc(t_hp[rs, cs], _warp(p_hp, m, rs, cs), win))
                for rs, cs in tiles]
        return float(np.nanmedian(vals)) if vals else float("nan")

    unfitted = score(base)
    max_disp = float(np.nanmax(speed)) * abs(motion.dt_days) if speed.size else 0.0
    reach = int(np.ceil(params.fit_shift_m / res + params.fit_max_scale_error * max_disp)) + 2

    obs = []                  # (row disp, col disp, leftover row, leftover col, peak)
    for rs, cs in tiles:
        t = t_hp[rs, cs]
        got = _tile_offset(t, _warp(p_hp, base, rs, cs), min(reach, min(t.shape) // 3))
        if got is None:
            continue
        dr, dc, peak = got
        obs.append((float(np.nanmean(base.vrow[rs, cs])) * base.dt_days,
                    float(np.nanmean(base.vcol[rs, cs])) * base.dt_days, dr, dc, peak))

    fitted = base
    obs = np.array(obs) if obs else np.zeros((0, 5))
    keep = obs[:, 4] > 0.1 if len(obs) else np.zeros(0, bool)
    for _ in range(4):
        if keep.sum() < 2:
            break
        o = obs[keep]
        # unknowns: a = scale - 1, b_row, b_col
        A = np.zeros((2 * len(o), 3)); y = np.zeros(2 * len(o))
        A[0::2, 0], A[0::2, 1], y[0::2] = o[:, 0], 1.0, o[:, 2]
        A[1::2, 0], A[1::2, 2], y[1::2] = o[:, 1], 1.0, o[:, 3]
        w = np.repeat(o[:, 4], 2)
        spread = np.ptp(np.hypot(o[:, 0], o[:, 1]))
        if spread < 1.0:                   # one speed everywhere: scale is not
            A = A[:, 1:]                   # separable from shift; fit shift only
        sol, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        a, br, bc = (sol if len(sol) == 3 else (0.0, *sol))
        a = float(np.clip(a, -params.fit_max_scale_error, params.fit_max_scale_error))
        pred_r = a * obs[:, 0] + br
        pred_c = a * obs[:, 1] + bc
        resid = np.hypot(obs[:, 2] - pred_r, obs[:, 3] - pred_c)
        new_keep = keep & (resid <= max(1.5, 2.5 * np.median(resid[keep])))
        fitted = Motion(base.vrow, base.vcol, base.dt_days, 1.0 + a,
                        (float(np.clip(br, -reach, reach)), float(np.clip(bc, -reach, reach))))
        if (new_keep == keep).all():
            break
        keep = new_keep

    fit_score = score(fitted)
    if not fit_score > unfitted:
        fitted, fit_score = base, unfitted
    fit = PartnerFit(name=name, dt_days=motion.dt_days, scale=fitted.scale,
                     shift_m=(fitted.shift[0] * res, fitted.shift[1] * res),
                     fit_ncc=fit_score, unfitted_ncc=unfitted)
    logger.info("partner %s dt=%+.0f d: scale %.2f shift (%+.0f, %+.0f) m, "
                "median NCC %.2f -> %.2f (%d/%d tiles)", name, motion.dt_days,
                fitted.scale, *fit.shift_m, unfitted, fit_score, int(keep.sum()), len(obs))
    return fitted, fit


# ------------------------------------------------------------------ #
# The mask                                                             #
# ------------------------------------------------------------------ #

@dataclass
class CloudMask:
    """Result of :func:`cloud_mask`."""

    ncc: np.ndarray
    """Best (smoothed) correlation over the partners able to judge each pixel."""
    best_partner: np.ndarray
    """Index into :attr:`fits` of the partner giving :attr:`ncc`; -1 if none."""
    n_partners: np.ndarray
    """Number of partners with enough texture to judge each pixel."""
    classes: np.ndarray
    """``uint8`` of :data:`NODATA`, :data:`CLEAR`, :data:`CLOUDY`,
    :data:`UNDETERMINED`."""
    fits: list[PartnerFit]
    params: MaskParams
    transform: "object"
    crs: "object"
    target: str = ""
    contrast: Optional[np.ndarray] = None
    """Best partner texture at each pixel (see :func:`local_contrast`)."""
    per_partner: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list, repr=False)
    """Each used partner's ``(index into fits, smoothed correlation, contrast)``, before the
    texture gate — kept when ``keep_per_partner=True`` so that
    :meth:`reclassify` can move either threshold."""

    @property
    def clear(self) -> np.ndarray:
        return self.classes == CLEAR

    @property
    def cloudy(self) -> np.ndarray:
        return self.classes == CLOUDY

    @property
    def undetermined(self) -> np.ndarray:
        return self.classes == UNDETERMINED

    def fractions(self) -> dict[str, float]:
        """Share of the target's valid pixels in each class."""
        valid = self.classes != NODATA
        n = max(int(valid.sum()), 1)
        return {"clear": float(self.clear.sum()) / n,
                "cloudy": float(self.cloudy.sum()) / n,
                "undetermined": float(self.undetermined.sum()) / n}

    def reclassify(self, ncc_clear: Optional[float] = None,
                   min_contrast: Optional[float] = None) -> "CloudMask":
        """The same mask at other thresholds, without recomputing correlations.

        Changing *min_contrast* needs the per-partner maps
        (``keep_per_partner=True``).
        """
        ncc_clear = self.params.ncc_clear if ncc_clear is None else ncc_clear
        params = MaskParams(**{**self.params.__dict__, "ncc_clear": ncc_clear,
                               **({} if min_contrast is None else {"min_contrast": min_contrast})})
        tvalid = self.classes != NODATA
        if min_contrast is None or min_contrast == self.params.min_contrast:
            best, who, count, con = self.ncc, self.best_partner, self.n_partners, self.contrast
        else:
            if not self.per_partner:
                raise ValueError("changing min_contrast needs keep_per_partner=True")
            best, who, count, con = _combine(self.per_partner, tvalid, min_contrast)
        classes = _classify(best, tvalid, ncc_clear)
        return CloudMask(best, who, count, classes, self.fits, params, self.transform,
                         self.crs, self.target, con, self.per_partner)

    def write_geotiff(self, path: "str | Path") -> Path:
        """Write :attr:`classes` as a single-band ``uint8`` GeoTIFF."""
        import rasterio

        path = Path(path)
        with rasterio.open(path, "w", driver="GTiff", height=self.classes.shape[0],
                           width=self.classes.shape[1], count=1, dtype="uint8",
                           crs=self.crs, transform=self.transform, nodata=NODATA,
                           compress="deflate") as dst:
            dst.write(self.classes, 1)
            dst.update_tags(1, classes="0=nodata 1=clear 2=cloudy 3=undetermined",
                            ncc_clear=str(self.params.ncc_clear),
                            min_contrast=str(self.params.min_contrast),
                            partners=";".join(f.name for f in self.fits))
        return path


def cloud_mask(
    target: Image,
    partners: Sequence[Image],
    *,
    velocity: Optional[tuple[np.ndarray, np.ndarray]] = None,
    params: Optional[MaskParams] = None,
    fit: bool = True,
    keep_per_partner: bool = False,
) -> CloudMask:
    """Classify each pixel of *target* as clear, cloudy or undetermined.

    Parameters
    ----------
    target, partners:
        Images of the same band on the **same grid** (as the mosaics from
        :func:`~cloudFreeImages.downloader.download_scenes_mosaic` for one
        ROI are).  Prefer same-sensor partners from a few days to a few
        weeks away; longer intervals decorrelate the surface.
    velocity:
        ``(vx, vy)`` in m/yr on the target grid.  By default the ITS_LIVE
        annual composite for the target's year.
    params:
        See :class:`MaskParams`.
    fit:
        Fit a speed scale and translation per partner (recommended; it is
        a few seconds per partner).
    keep_per_partner:
        Also keep every partner's own correlation map.
    """
    params = params or MaskParams()
    if not partners:
        raise ValueError("need at least one partner image")
    for p in partners:
        if not _same_grid(target, p):
            raise ValueError(f"{p.name} is not on the target's grid")

    res = target.res
    if velocity is None:
        velocity = composite_velocity(target)
    vx, vy = velocity
    # m/yr -> px/day; image rows run opposite to y.
    vcol = (vx / 365.25 / res).astype("float32")
    vrow = (-vy / 365.25 / res).astype("float32")

    sig = params.highpass_m / res
    win = _px(params.window_m, res, 3)
    smooth = _px(params.smooth_m, res)
    step = max(1, _px(15.0, res))
    half = int(params.search_m // (step * res))

    t_hp = highpass(target.data, sig)
    tvalid = np.isfinite(target.data)

    fits: list[PartnerFit] = []
    per = []

    for k, p in enumerate(partners):
        dt = (p.date - target.date).total_seconds() / 86400.0
        p_hp = highpass(p.data, sig)
        motion = Motion(vrow, vcol, dt)
        if fit:
            motion, f = fit_partner(t_hp, p_hp, motion, res, params, p.name)
        else:
            f = PartnerFit(p.name, dt, 1.0, (0.0, 0.0), float("nan"), float("nan"))
        fits.append(f)
        if fit and not f.fit_ncc >= params.min_partner_ncc:
            f.used = False
            logger.warning("partner %s skipped: fitted median NCC %.2f < %.2f",
                           p.name, f.fit_ncc, params.min_partner_ncc)
            continue

        warped_hp = _warp(p_hp, motion)
        # The partner's texture where it lands on the target.
        warped_raw = _warp(p.data, motion)
        contrast = local_contrast(warped_raw, warped_hp, win)
        c = _best_over_shifts(t_hp, warped_hp, win, step, half)
        seen = np.isfinite(c)
        c = ndi.uniform_filter(np.where(seen, c, 0.0), smooth) / np.maximum(
            ndi.uniform_filter(seen.astype("float32"), smooth), 1e-6)
        c = np.where(seen, c, np.nan).astype("float32")
        per.append((k, c, contrast))
        del warped_hp, warped_raw

    best, who, count, con = _combine(per, tvalid, params.min_contrast)
    classes = _classify(best, tvalid, params.ncc_clear)
    return CloudMask(ncc=best, best_partner=who, n_partners=count, classes=classes,
                     fits=fits, params=params, transform=target.transform,
                     crs=target.crs, target=target.name, contrast=con,
                     per_partner=per if keep_per_partner else [])


def _combine(per, tvalid, min_contrast):
    """Best correlation over the partners textured enough to judge a pixel."""
    shape = tvalid.shape
    best = np.full(shape, np.nan, "float32")
    who = np.full(shape, -1, "int16")
    count = np.zeros(shape, "int16")
    con = np.full(shape, np.nan, "float32")
    for k, c, contrast in per:
        judges = tvalid & np.isfinite(c) & np.isfinite(contrast) & (contrast >= min_contrast)
        count += judges
        con = np.fmax(con, np.where(tvalid, contrast, np.nan))
        better = judges & ~(c <= best)                 # also true where best is NaN
        best = np.where(better, c, best)
        who = np.where(better, k, who).astype("int16")
    return best, who, count, con


def _classify(best, tvalid, ncc_clear):
    classes = np.full(tvalid.shape, NODATA, "uint8")
    classes[tvalid] = UNDETERMINED
    judged = tvalid & np.isfinite(best)
    classes[judged] = np.where(best[judged] >= ncc_clear, CLEAR, CLOUDY)
    return classes
