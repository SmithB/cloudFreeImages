"""Cloud masks from texture spectra, judged against the clearest images of a stack.

Cloud changes the *shape* of an image's texture spectrum.  Over the ice
surface, thin cloud removes short-wavelength texture (crevasses, sastrugi)
and adds long-wavelength structure of its own; thick cloud flattens both;
shadow changes the balance again.  The surface's own spectrum varies from
place to place — smooth slow ice is long-wavelength dominated even when
perfectly clear — so the test is not against a fixed threshold but against
a per-pixel *reference spectrum* built from the clearest images of a stack
of the same place.

Unlike feature correlation, the comparison uses texture *statistics* over
~1 km windows, so it tolerates the advection and surface change of a
season-long stack far better: a crevasse field keeps its texture energy
while individual crevasses move, open and close.  Advection is removed
anyway, by moving every image's texture maps with the ITS_LIVE composite
velocity to a common epoch before comparing.

Tiers
-----
The reference is found iteratively:

1. *Seed*: every pair of images is compared, and the ``seed_k`` images
   that agree best with their nearest few neighbours seed the reference.
   The surface is the same every time and cloud never is, so clear images
   form a tight group while cloudy ones agree with nothing.  (Choosing by
   fine texture instead fails: the edges of broken cloud add fine texture.)
2. Score every image's departure from the reference; an image whose clean
   share is at least ``tier1_clean`` is *tier 1*.
3. Rebuild the reference from tier 1 only (each member judged against the
   others, and only where they were themselves clean) and repeat until
   tier 1 stops changing.

Tier-2 images (clean share between ``tier2_clean`` and ``tier1_clean``)
are the ones worth masking; tier 3 is mostly cloud.

Typical use::

    from cloudFreeImages.spectral import SpectralStack, assign_tiers

    stack = SpectralStack.from_images(images)          # same-grid Images
    tiers = assign_tiers(stack)
    tiers.table                                       # tier, clean share, ...
    tiers.write_mask(i, "mask.tif")                    # per image, full res
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .cloudmask import CLEAR, CLOUDY, NODATA, UNDETERMINED, Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpectralParams:
    """Settings for :class:`SpectralStack` and :func:`assign_tiers` (metres)."""

    bands_m: tuple[tuple[float, float], ...] = ((60.0, 240.0), (240.0, 1000.0))
    """Difference-of-Gaussian bands, as (inner, outer) sigma pairs: roughly
    120-500 m and 0.5-2 km wavelengths.  A 30-120 m band, ``(15, 60)``,
    carries thin-cloud signal but on 30 m Landsat it sits at the pixel scale,
    where the warp to the common grid smooths it by an amount that varies
    across the scene; over PIG it made clear Landsat dates disagree more
    (90th-percentile departure 0.29 against 0.22 without it)."""
    window_m: float = 1000.0
    """Window over which each band's texture (local std / local mean) is taken."""
    stride_m: float = 120.0
    """Spacing of the texture maps; masks are expanded back to full resolution."""
    max_departure: float = 0.25
    """RMS over bands of log10 texture departure from the reference above
    which a pixel is cloudy."""
    seed_k: int = 5
    """Images that seed the reference: those agreeing best with others."""
    seed_neighbours: int = 3
    """Each image's agreement is the median departure from its closest
    ``seed_neighbours`` other images."""
    tier1_clean: float = 0.9
    tier2_clean: float = 0.3
    min_cover: float = 0.3
    """Images covering less of the ROI than this are left out of tier 1."""
    min_ref_members: int = 2
    """Clean tier-1 images a pixel needs for a reference; otherwise undetermined."""
    max_iter: int = 8


# ------------------------------------------------------------------ #
# Texture maps                                                         #
# ------------------------------------------------------------------ #

def align_to(img: Image, ref: Image) -> Image:
    """Resample *img* onto *ref*'s grid (area-average when downsampling)."""
    from rasterio.warp import Resampling, reproject

    if img.shape == ref.shape and np.allclose(tuple(img.transform)[:6], tuple(ref.transform)[:6]):
        return img
    out = np.full(ref.shape, np.nan, "float32")
    method = Resampling.average if img.res < 0.9 * ref.res else Resampling.bilinear
    reproject(img.data, out, src_transform=img.transform, src_crs=img.crs,
              dst_transform=ref.transform, dst_crs=ref.crs, src_nodata=np.nan,
              dst_nodata=np.nan, resampling=method)
    return Image(out, ref.transform, ref.crs, img.date, img.name)


def _nan_gauss(a: np.ndarray, valid: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        return a
    w = ndi.gaussian_filter(valid.astype("float32"), sigma_px)
    return ndi.gaussian_filter(np.where(valid, a, 0.0), sigma_px) / np.maximum(w, 1e-6)


def band_texture(img: Image, params: SpectralParams = SpectralParams()):
    """log10 texture of each band on the stride grid, and where it is valid.

    Texture is the standard deviation of the band over the window divided by
    the local mean brightness, so a uniform brightening or dimming of the
    scene cancels.
    """
    res = img.res
    valid = np.isfinite(img.data)
    a = np.where(valid, img.data, 0.0).astype("float32")
    win = max(3, int(round(params.window_m / res)))
    step = max(1, int(round(params.stride_m / res)))
    n = ndi.uniform_filter(valid.astype("float32"), win)
    inv = 1.0 / np.maximum(n, 1e-6)
    mean = ndi.uniform_filter(a, win) * inv
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    smooth = {s: _nan_gauss(a, valid, s / res) for pair in params.bands_m for s in pair}
    out = []
    for inner, outer in params.bands_m:
        b = np.where(valid, smooth[inner] - smooth[outer], 0.0)
        m1 = ndi.uniform_filter(b, win) * inv
        m2 = ndi.uniform_filter(b * b, win) * inv
        std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        out.append(np.log10(np.maximum(std / np.maximum(mean, 1e-6), 1e-6))[sl])
    ok = (n[sl] > 0.9) & valid[sl]
    logt = np.stack(out).astype("float32")
    logt[:, ~ok] = np.nan
    return logt, ok


# ------------------------------------------------------------------ #
# The stack                                                            #
# ------------------------------------------------------------------ #

@dataclass
class SpectralStack:
    """Texture spectra of a stack of same-grid images, advected to one epoch."""

    names: list[str]
    dates: pd.DatetimeIndex
    logt: np.ndarray
    """``(n_images, n_bands, h, w)`` log10 texture, at the reference epoch."""
    valid: np.ndarray
    """``(n_images, h, w)``."""
    shift_px: np.ndarray
    """``(n_images, 2, h, w)``: where each epoch pixel sits in each image,
    in stride-grid pixels (row, col offsets) — for mapping masks back."""
    epoch: pd.Timestamp
    grid: Image
    """An empty :class:`Image` carrying the full-resolution grid."""
    params: SpectralParams
    cover: np.ndarray = field(default=None)
    """Share of the ROI each image covers."""
    full_shape: tuple[int, int] = (0, 0)
    """Shape of the full-resolution grid."""

    @property
    def stride(self) -> int:
        return max(1, int(round(self.params.stride_m / self.grid.res)))

    @classmethod
    def from_images(cls, images: Sequence[Image], params: SpectralParams = SpectralParams(),
                    velocity: Optional[tuple[np.ndarray, np.ndarray]] = None,
                    epoch=None, advect: bool = True) -> "SpectralStack":
        """Build the stack.  All *images* must share the first one's grid
        (use :func:`align_to`).  *velocity* is ``(vx, vy)`` m/yr on the full
        grid; by default the ITS_LIVE composite for the first image's year.
        """
        from .cloudmask import _same_grid, composite_velocity

        if not images:
            raise ValueError("empty stack")
        g = images[0]
        for im in images[1:]:
            if not _same_grid(g, im):
                raise ValueError(f"{im.name} is not on {g.name}'s grid; use align_to()")
        dates = pd.DatetimeIndex([im.date for im in images])
        if dates.tz is not None:
            dates = dates.tz_localize(None)
        epoch = pd.Timestamp(epoch) if epoch is not None else dates.sort_values()[len(dates) // 2]
        if epoch.tz is not None:
            epoch = epoch.tz_localize(None)

        step = max(1, int(round(params.stride_m / g.res)))
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        if advect:
            if velocity is None:
                velocity = composite_velocity(g)
            vx, vy = (np.asarray(v)[sl] for v in velocity)
        logts, valids, shifts = [], [], []
        for k, im in enumerate(images):
            logt, ok = band_texture(im, params)
            h, w = ok.shape
            if advect:
                dt_yr = (dates[k] - epoch).total_seconds() / (365.25 * 86400)
                # the ice at epoch pixel p is at p + v * dt in this image
                drow = (-vy[:h, :w] * dt_yr / params.stride_m).astype("float32")
                dcol = (vx[:h, :w] * dt_yr / params.stride_m).astype("float32")
                R, C = np.mgrid[0:h, 0:w].astype("float32")
                coords = [R + drow, C + dcol]
                logt = np.stack([ndi.map_coordinates(np.nan_to_num(b, nan=0.0), coords, order=1,
                                                     mode="constant", cval=0.0) for b in logt])
                okw = ndi.map_coordinates(ok.astype("float32"), coords, order=1,
                                          mode="constant", cval=0.0) > 0.99
                logt[:, ~okw] = np.nan
                ok = okw
                shifts.append(np.stack([drow, dcol]))
            else:
                shifts.append(np.zeros((2, h, w), "float32"))
            logts.append(logt)
            valids.append(ok)
            logger.debug("texture %s", im.name)
        return cls(names=[im.name for im in images], dates=dates, logt=np.stack(logts),
                   valid=np.stack(valids), shift_px=np.stack(shifts), epoch=epoch,
                   grid=Image(np.empty((0, 0), "float32"), g.transform, g.crs, epoch, "grid"),
                   params=params,
                   cover=np.array([np.isfinite(im.data).mean() for im in images]),
                   full_shape=g.shape)

    # -------------------------------------------------------------- #
    def reference(self, members: Sequence[int], clean: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-pixel median spectrum over *members*, using only pixels where
        each member is clean (if *clean* masks are given).  ``NaN`` where
        fewer than ``min_ref_members`` contribute."""
        members = list(members)
        if not members:
            return np.full(self.logt.shape[1:], np.nan, "float32")
        vals = self.logt[members].copy()
        if clean is not None:
            vals[~np.broadcast_to(clean[members][:, None], vals.shape)] = np.nan
        count = np.isfinite(vals[:, 0]).sum(axis=0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref = np.nanmedian(vals, axis=0)
        ref[:, count < self.params.min_ref_members] = np.nan
        return ref.astype("float32")

    def pairwise(self) -> np.ndarray:
        """``(n, n)`` median departure of image *i* (rows) from image *j*."""
        n = len(self.names)
        out = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                if i != j:
                    d, _ = self.departure(i, self.logt[j])
                    if np.isfinite(d).sum() >= 50:
                        out[i, j] = float(np.nanmedian(d))
        return out

    def departure(self, i: int, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """RMS over bands of the log texture departure of image *i* from *ref*.

        A whole-scene change of contrast (sun elevation, sensor) is removed
        first, without letting cloud define it:

        1. one offset *common to all bands* — it preserves the spectral
           shape, which is what cloud changes — estimated as the mode of the
           band-mean departure over the half of the pixels with the most
           texture in the finest band relative to the reference (cloud
           mostly removes fine texture, so that half leans clear);
        2. small per-band corrections (at most ``0.1``), from pixels already
           within ``0.15`` of the common offset in every band.

        Returns ``(departure, offsets per band)``.
        """
        d = self.logt[i] - ref
        ok = np.all(np.isfinite(d), axis=0)
        offs = np.zeros(d.shape[0], "float32")
        if ok.sum() < 50:
            return np.full(d.shape[1:], np.nan, "float32"), offs
        fine = d[0][ok]
        mean = d.mean(axis=0)[ok]
        leaning_clear = mean[fine >= np.median(fine)]
        common = _mode(leaning_clear)
        agree = ok & np.all(np.abs(d - common) < 0.15, axis=0)
        for b in range(d.shape[0]):
            v = d[b][agree]
            offs[b] = common + (float(np.clip(np.median(v) - common, -0.1, 0.1)) if v.size >= 50 else 0.0)
        d = d - offs[:, None, None]
        return np.sqrt(np.mean(d * d, axis=0)), offs


def _mode(v: np.ndarray, width: float = 0.15) -> float:
    """Centre of the densest ``±width`` interval of *v* (a robust mode)."""
    v = np.sort(v[np.isfinite(v)])
    if v.size == 0:
        return 0.0
    hi = np.searchsorted(v, v + 2 * width)
    k = int(np.argmax(hi - np.arange(v.size)))
    return float(np.median(v[k:hi[k]]))


# ------------------------------------------------------------------ #
# Tiers                                                                #
# ------------------------------------------------------------------ #

@dataclass
class Tiers:
    table: pd.DataFrame
    """Per image: date, tier, clean / cloudy / undetermined shares, cover,
    band offsets."""
    departure: np.ndarray
    """``(n_images, h, w)`` at the epoch, stride grid."""
    classes: np.ndarray
    """``(n_images, h, w)`` uint8 classes at the epoch, stride grid."""
    reference: np.ndarray
    stack: SpectralStack
    history: list = field(default_factory=list)
    pairwise: Optional[np.ndarray] = None
    """Median departure of each image (rows) from each other image."""

    def classes_for(self, i: int) -> np.ndarray:
        """Image *i*'s classes on its own full-resolution grid (advection undone)."""
        st = self.stack
        c = self.classes[i]
        h, w = c.shape
        drow, dcol = st.shift_px[i]
        # epoch pixel p sits at p + shift in the image; invert on the stride grid
        R, C = np.mgrid[0:h, 0:w].astype("float32")
        inv = ndi.map_coordinates(c.astype("float32"), [R - drow, C - dcol], order=0,
                                  mode="nearest")
        step = st.stride
        full = np.repeat(np.repeat(inv, step, axis=0), step, axis=1)
        H, W = st.full_shape
        out = np.full((H, W), UNDETERMINED, "uint8")
        hh, ww = min(H, full.shape[0]), min(W, full.shape[1])
        out[:hh, :ww] = full[:hh, :ww].astype("uint8")
        return out

    def write_mask(self, i: int, path: "str | Path", image: Optional[Image] = None) -> Path:
        """Write image *i*'s classes as a uint8 GeoTIFF on the full grid.
        Pass the *image* to mark its own no-data pixels as no-data."""
        import rasterio

        c = self.classes_for(i)
        if image is not None:
            c[~np.isfinite(image.data)] = NODATA
        st = self.stack
        path = Path(path)
        with rasterio.open(path, "w", driver="GTiff", height=c.shape[0], width=c.shape[1],
                           count=1, dtype="uint8", crs=st.grid.crs, transform=st.grid.transform,
                           nodata=NODATA, compress="deflate") as dst:
            dst.write(c, 1)
            row = self.table.iloc[i]
            dst.update_tags(1, classes="0=nodata 1=clear 2=cloudy 3=undetermined",
                            tier=str(row.tier), max_departure=str(st.params.max_departure),
                            reference=";".join(self.table.index[self.table.tier == 1]))
        return path


def _classify(dep: np.ndarray, valid: np.ndarray, ref_ok: np.ndarray, thr: float) -> np.ndarray:
    c = np.full(dep.shape, NODATA, "uint8")
    c[valid] = UNDETERMINED
    judged = valid & ref_ok & np.isfinite(dep)
    c[judged] = np.where(dep[judged] <= thr, CLEAR, CLOUDY)
    return c


def assign_tiers(stack: SpectralStack, params: Optional[SpectralParams] = None,
                 pairwise: Optional[np.ndarray] = None) -> Tiers:
    """Find the clearest tier iteratively, then score everything against it.

    *pairwise* (from :meth:`SpectralStack.pairwise`) can be passed in to
    avoid recomputing it when trying several thresholds.
    """
    p = params or stack.params
    n = len(stack.names)
    thr = p.max_departure

    if pairwise is None:
        pairwise = stack.pairwise()
    sym = np.fmax(pairwise, pairwise.T)                 # the worse of the two directions
    k = max(1, min(p.seed_neighbours, n - 1))
    agree = np.array([np.nanmedian(np.sort(r[np.isfinite(r)])[:k]) if np.isfinite(r).any()
                      else np.inf for r in sym])
    eligible = [i for i in np.argsort(agree) if stack.cover[i] >= p.min_cover]
    seed = tuple(eligible[:max(p.min_ref_members, min(p.seed_k, len(eligible)))])
    logger.info("seed: %s", [stack.names[i] for i in seed])
    ref = stack.reference(seed)
    tier1: tuple[int, ...] = ()
    clean_masks = None
    history = []
    for it in range(p.max_iter):
        deps, classes = [], []
        for i in range(n):
            if i in tier1:
                others = [j for j in tier1 if j != i]
                r = stack.reference(others, clean_masks) if len(others) >= p.min_ref_members else ref
            else:
                r = ref
            d, _ = stack.departure(i, r)
            deps.append(d)
            classes.append(_classify(d, stack.valid[i], np.isfinite(r[0]), thr))
        classes = np.stack(classes)
        judged = np.isin(classes, (CLEAR, CLOUDY)).sum(axis=(1, 2))
        clean_share = (classes == CLEAR).sum(axis=(1, 2)) / np.maximum(judged, 1)
        new = tuple(i for i in np.argsort(-clean_share)
                    if clean_share[i] >= p.tier1_clean and stack.cover[i] >= p.min_cover)
        history.append({"iteration": it, "tier1": [stack.names[i] for i in new]})
        logger.info("iteration %d: %d tier-1 images", it, len(new))
        clean_masks = classes == CLEAR
        if len(new) < p.min_ref_members:
            logger.warning("fewer than %d images reach tier 1; keeping the seed reference",
                           p.min_ref_members)
            tier1 = new
            break
        if set(new) == set(tier1):
            break
        tier1 = new
        ref = stack.reference(tier1, clean_masks)

    deps = np.stack(deps)
    rows = []
    for i in range(n):
        c = classes[i]
        v = max(int((c != NODATA).sum()), 1)
        j = max(int(np.isin(c, (CLEAR, CLOUDY)).sum()), 1)
        tier = 1 if i in tier1 else (2 if clean_share[i] >= p.tier2_clean else 3)
        rows.append(dict(name=stack.names[i], date=stack.dates[i], tier=tier,
                         clean_share=float(clean_share[i]),
                         clear=float((c == CLEAR).sum() / v), cloudy=float((c == CLOUDY).sum() / v),
                         undetermined=float((c == UNDETERMINED).sum() / v),
                         cover=float(stack.cover[i])))
    table = pd.DataFrame(rows).set_index("name")
    table["agreement"] = agree
    table["seed"] = [i in seed for i in range(n)]
    return Tiers(table=table, departure=deps, classes=classes, reference=ref, stack=stack,
                 history=history, pairwise=pairwise)
