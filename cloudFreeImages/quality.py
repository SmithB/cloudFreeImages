"""Judge each ITS_LIVE image pair over an ROI, pixel by pixel.

Why not just count matches
--------------------------
A feature-tracking match is evidence that both source images showed real
ground at that pixel, which is why match coverage works at all as a
cloud-free proxy.  But it is not proof: a match can also lock onto something
that is not the ice surface, and those matches are the ones that let an
obviously cloudy scene score well.

A false match gives itself away through the velocity it implies.  Real ice
motion is smooth and close to the long-term mean; a bad match is not.  So
each matched pixel is tested twice against the ITS_LIVE annual composite,
in units of *displacement* (metres) rather than velocity, because that is
where the matching error actually lives and it keeps short- and long-dt
pairs on the same footing:

``bias``
    How far the pair's displacement sits from the composite's.  Catches
    whole-field offsets — co-registration failures, and matches that
    tracked a coherently drifting cloud deck rather than the surface.

``scatter``
    The same residual after subtracting its local (5x5 cell) average.  A
    smooth field — real flow, real acceleration, a uniform mis-registration
    — leaves nothing behind; incoherent matches do.  This is the part that
    a plausible surface-velocity pattern cannot fake.

A pixel is *credible* when it has a real match and passes both tests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .catalog import CubeRef, find_cubes
from .cube import Cube, select_pairs
from .reference import Reference
from .roi import ROI, ROIGrid, make_grid

logger = logging.getLogger(__name__)


@dataclass
class QualityParams:
    """Thresholds for deciding whether a matched pixel is credible.

    Tolerances are displacement in metres and grow with the pair's time
    separation, since a longer interval leaves more room for genuine
    departures from the annual mean.
    """

    scatter_floor_m: float = 10.0
    """Local scatter allowed regardless of dt — the matching precision."""
    scatter_rel: float = 0.02
    """Extra scatter allowed, as a fraction of the reference displacement."""
    bias_floor_m: float = 30.0
    """Whole-field residual allowed regardless of dt."""
    bias_rel: float = 0.25
    """Extra bias allowed, as a fraction of the reference displacement.
    Covers real speed-up or slow-down relative to the composite year."""
    window: int = 5
    """Side of the square used to high-pass the residual, in grid cells."""
    seasonal: bool = True
    """Widen both tolerances by the composite's seasonal amplitude."""


@dataclass
class PairQuality:
    """Per-pair credibility over an ROI.

    Attributes
    ----------
    pairs:
        One row per image pair, indexed by granule name.  See
        :func:`pair_quality` for the columns.
    masks:
        ``(n_pairs, ny, nx)`` boolean stack of credible-pixel masks, on the
        grid decimated by ``stride``.  Row order matches ``pairs``.
    valid_masks:
        Same shape; pixels that merely have a match, credible or not.
    """

    pairs: pd.DataFrame
    masks: np.ndarray
    valid_masks: np.ndarray
    grid: ROIGrid
    stride: int
    params: QualityParams

    @property
    def mask_extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` for plotting ``masks`` with imshow."""
        from .roi import GRID_SPACING
        h = GRID_SPACING * self.stride / 2
        x = self.grid.x[::self.stride]
        y = self.grid.y[::self.stride]
        return (float(x[0]) - h, float(x[-1]) + h, float(y[-1]) - h, float(y[0]) + h)


# ------------------------------------------------------------------ #
# Internals                                                            #
# ------------------------------------------------------------------ #

def _box_mean(a: np.ndarray, w: int) -> np.ndarray:
    """NaN-aware moving mean over the last two axes of a 3-D stack."""
    from scipy.ndimage import uniform_filter

    ok = np.isfinite(a)
    total = uniform_filter(np.where(ok, a, 0.0), size=(1, w, w), mode="nearest")
    count = uniform_filter(ok.astype("float32"), size=(1, w, w), mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        # uniform_filter returns the *mean* of the indicator, so a count of
        # one cell in the window shows up as 1/w**2.
        enough = count > 0.5 / (w * w)
        return np.where(enough, total / np.maximum(count, 1e-6), np.nan)


def _tile_side(n_layers: int, budget_bytes: float) -> int:
    """Side of the square read tile that fits *n_layers* in the budget.

    Cubes put the whole time axis in one chunk, so a tile is read once and
    every pair is scored from it.  About ten float32 stacks of the tile are
    alive at the peak of the scoring, which sets the size.
    """
    cells = budget_bytes / max(n_layers * 4 * 10, 1)
    return int(np.clip(np.sqrt(cells), 10, 400))


#: Bin edges used to summarise per-pair residual distributions.  Medians
#: cannot be merged across read tiles, so counts per bin are accumulated
#: instead and the median is read back off the histogram.
_HIST_EDGES = np.concatenate([[0.0], np.logspace(-1, 4, 80)])


def _hist_median(counts: np.ndarray) -> float:
    """Median of a distribution summarised by :data:`_HIST_EDGES` counts."""
    total = counts.sum()
    if total == 0:
        return float("nan")
    cum = np.cumsum(counts)
    k = int(np.searchsorted(cum, total / 2.0))
    k = min(k, len(counts) - 1)
    lo, hi = _HIST_EDGES[k], _HIST_EDGES[k + 1]
    before = cum[k - 1] if k else 0.0
    frac = (total / 2.0 - before) / max(counts[k], 1e-9)
    return float(lo + frac * (hi - lo))


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #

def pair_quality(
    roi: ROI,
    start: Optional[str] = None,
    end: Optional[str] = None,
    *,
    optical_only: bool = True,
    max_dt_days: Optional[float] = None,
    min_dt_days: Optional[float] = None,
    params: Optional[QualityParams] = None,
    stride: int = 2,
    cubes: Optional[list[CubeRef]] = None,
    memory_budget: float = 1.5e9,
    progress: bool = True,
    source: str = "cube",
) -> PairQuality:
    """Score every ITS_LIVE pair over *roi* for match credibility.

    Parameters
    ----------
    roi:
        Region of interest.  Give it in the CRS the local ITS_LIVE cubes
        use (EPSG:3031 in Antarctica) so no resampling is needed.
    start, end:
        Keep pairs with at least one source image acquired in this window.
        ``None`` means no bound — the whole ITS_LIVE record.
    optical_only:
        Drop Sentinel-1 pairs.  SAR sees through cloud, so its matches say
        nothing about whether an optical scene was clear.
    max_dt_days, min_dt_days:
        Bounds on the pair's time separation.
    params:
        Credibility thresholds; see :class:`QualityParams`.
    stride:
        Decimation of the returned masks, in grid cells.  The statistics in
        ``pairs`` are always computed at full 120 m resolution; only the
        stored masks are thinned, to keep a long record in memory.
    cubes:
        Pre-resolved datacubes; by default they are looked up from the
        ITS_LIVE catalog.
    memory_budget:
        Approximate ceiling, in bytes, for the arrays alive while one read
        tile is scored.  The ROI is read in tiles sized to fit it, so a long
        record over a large ROI costs time rather than memory.  Lower this
        on a small machine.
    source:
        Where the per-pixel velocities are read from.  ``"cube"`` reads the
        datacube's 3-D variables, whose chunks span the whole time axis, so
        its cost is set by the ROI's area.  ``"granules"`` downloads each
        selected pair's source NetCDF instead and cuts the ROI out locally,
        so its cost is set by the number of pairs — much faster for a
        window of dates, and slower for the whole record over a small ROI.
        Pair selection, scoring and the result are the same either way; see
        :mod:`cloudFreeImages.granule`.

    Returns
    -------
    PairQuality
        ``pairs`` carries, per granule:

        ``match_frac``
            Fraction of ROI cells with a real (non-interpolated) match —
            this is the quantity a coverage-only approach would use.
        ``credible_frac``
            Fraction of ROI cells with a match that also passes both
            velocity tests.
        ``credibility``
            ``credible_frac / match_frac``: the share of this pair's
            matches that describe a plausible surface velocity.
        ``bias_m``, ``scatter_m``
            Median whole-field residual and median local scatter, metres
            of displacement.
    """
    if source not in ("cube", "granules"):
        raise ValueError(f"source must be 'cube' or 'granules', not {source!r}")
    params = params or QualityParams()
    if cubes is None:
        cubes = find_cubes(roi)

    opened = [Cube.open(c) for c in cubes]
    grid = make_grid(roi, float(opened[0].ds.x.values[0]), float(opened[0].ds.y.values[0]))
    ny, nx = grid.shape
    logger.info("ROI grid %d x %d cells (%.1f x %.1f km)", ny, nx, roi.width_km, roi.height_km)

    ms, ns = len(grid.y[::stride]), len(grid.x[::stride])
    state = _Accumulator(mask_shape=(ms, ns), stride=stride)

    plans = []
    for cube in opened:
        win = cube.window(grid)
        if win is None:
            logger.debug("%s does not reach the ROI", cube.ref.name)
            continue
        xs, ys, col0, row0 = win
        nyc, nxc = ys.stop - ys.start, xs.stop - xs.start

        sel = select_pairs(cube.pairs, start=start, end=end, optical_only=optical_only,
                           max_dt_days=max_dt_days, min_dt_days=min_dt_days)
        logger.info("%s: %d pairs over %d x %d ROI cells", cube.ref.name, len(sel), nyc, nxc)
        if sel.empty:
            continue

        ref = Reference.load(cube.ref, xs, ys)
        if not ref.defined.any():
            logger.warning("%s: no composite velocity over the ROI window", cube.ref.name)
            continue

        pos = state.register(sel, cube.ref.name)
        plans.append(_CubePlan(cube, xs, ys, col0, row0, sel, ref, pos))

    if source == "cube":
        for plan in plans:
            _score_from_cube(plan, params, state, memory_budget, progress)
    else:
        _score_from_granules(plans, grid, params, state, memory_budget, progress)

    return state.finish(grid, params)


@dataclass
class _CubePlan:
    """One cube's share of the ROI and the pairs to score over it."""

    cube: Cube
    xs: slice
    ys: slice
    col0: int
    row0: int
    sel: pd.DataFrame
    ref: Reference
    pos: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.ys.stop - self.ys.start, self.xs.stop - self.xs.start


def _progress(items, desc, unit, enabled):
    if not enabled:
        return items
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return items
    return tqdm(items, desc=desc, unit=unit)


def _score_from_cube(plan: _CubePlan, params, state, memory_budget, progress):
    """Score a cube's pairs by reading its 3-D variables in spatial tiles."""
    cube, sel, ref = plan.cube, plan.sel, plan.ref
    xs, ys = plan.xs, plan.ys
    nyc, nxc = plan.shape

    halo = params.window // 2
    side = _tile_side(len(sel), memory_budget)
    tiles = [(r, c) for r in range(0, nyc, side) for c in range(0, nxc, side)]
    logger.info("  reading %d tile(s) of up to %d x %d cells", len(tiles), side, side)
    tiles = _progress(tiles, cube.ref.name[-28:], "tile", progress)

    layers = sel["layer"].to_numpy()
    for r, c in tiles:
        # Read with a halo so the high-pass filter sees each tile's
        # neighbours; the halo is trimmed off before accumulating.
        r0, r1 = max(0, r - halo), min(nyc, r + side + halo)
        c0, c1 = max(0, c - halo), min(nxc, c + side + halo)
        data = cube.read_layers(
            layers,
            slice(xs.start + c0, xs.start + c1),
            slice(ys.start + r0, ys.start + r1),
        )
        keep = (slice(r - r0, r - r0 + min(side, nyc - r)),
                slice(c - c0, c - c0 + min(side, nxc - c)))
        _score_tile(sel, plan.pos, data, ref, params, state,
                    ref_window=(slice(r0, r1), slice(c0, c1)),
                    keep=keep, place=(plan.row0 + r, plan.col0 + c))
        del data


def _granule_batch(n_cells: int, budget_bytes: float) -> int:
    """Granules per batch, so a batch's arrays fit the budget.

    Granules put one pair in each file, so the natural read unit is a batch
    of pairs over the whole ROI rather than a spatial tile.  Per pair and
    cell, scoring keeps about ten float32 stacks alive (as in
    :func:`_tile_side`) on top of the decoded ``vx``/``vy``/``valid`` and the
    window cut from them — about 58 bytes.  The count is also capped so the
    raw files of a batch, plus the one prefetched behind it, stay a few
    hundred MB (granules are ~2 MB, rarely over 10 MB).
    """
    return int(np.clip(budget_bytes / max(n_cells * _BYTES_PER_PAIR_CELL, 1),
                       1, _MAX_GRANULE_BATCH))


#: Bytes held per pair per ROI cell while a granule batch is scored.
_BYTES_PER_PAIR_CELL = 4 * 10 + 2 * (4 + 4 + 1)
#: Most granule files fetched (and held undecoded) in one batch.
_MAX_GRANULE_BATCH = 64


def _score_from_granules(plans, grid, params, state, memory_budget, progress,
                         fetch=None, fetch_batch: int = 32):
    """Score every plan's pairs from the source granule files.

    Each distinct granule is downloaded once, however many cubes list it,
    and sampled onto the whole ROI grid; every cube listing it then scores
    its own window of that array against its own reference — exactly the
    work the cube path does, from a different read.  Batches are fetched one
    ahead of the batch being scored, so download and decoding overlap.
    Pairs whose granule cannot be used are read from the cube instead.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .granule import fetch_granules, granule_s3_path, read_granules

    if not plans:
        return
    fetch = fetch or (lambda paths: fetch_granules(paths, batch_size=fetch_batch))

    # Distinct granules, in first-seen order, with their S3 keys.
    order: dict[str, str] = {}
    for plan in plans:
        for g, url in zip(plan.sel["granule"], plan.sel["granule_url"]):
            order.setdefault(g, granule_s3_path(url))
    names = list(order)
    batch = _granule_batch(grid.size, memory_budget)
    batches = [names[i:i + batch] for i in range(0, len(names), batch)]
    logger.info("Reading %d granule(s) directly, %d per batch", len(names), batch)

    # Where each plan's pairs sit, by granule name.
    where = [{g: k for k, g in enumerate(plan.sel["granule"])} for plan in plans]
    fallback: list[list[int]] = [[] for _ in plans]
    epsg = _epsg_code(grid.crs)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(fetch, [order[g] for g in batches[0]])
        for b, names_b in enumerate(_progress(batches, "granules", "batch", progress)):
            blobs = pending.result()
            if b + 1 < len(batches):
                pending = pool.submit(fetch, [order[g] for g in batches[b + 1]])
            data, missing = read_granules(blobs, [order[g] for g in names_b],
                                          grid.x, grid.y, epsg)
            del blobs
            missing = {names_b[k] for k in missing}

            for p, plan in enumerate(plans):
                ks = [(j, where[p][g]) for j, g in enumerate(names_b)
                      if g in where[p] and g not in missing]
                fallback[p].extend(where[p][g] for g in names_b
                                   if g in where[p] and g in missing)
                if not ks:
                    continue
                j, k = map(list, zip(*ks))
                nyc, nxc = plan.shape
                win = (j, slice(plan.row0, plan.row0 + nyc),
                       slice(plan.col0, plan.col0 + nxc))
                sub = {key: arr[win[0]][:, win[1], win[2]] for key, arr in data.items()}
                _score_tile(plan.sel.iloc[k], plan.pos[k], sub, plan.ref, params, state,
                            ref_window=(slice(0, nyc), slice(0, nxc)),
                            keep=(slice(None), slice(None)),
                            place=(plan.row0, plan.col0))
                del sub
            del data

    for p, plan in enumerate(plans):
        if fallback[p]:
            k = sorted(fallback[p])
            logger.warning("%s: %d pair(s) unreadable from granules; reading the cube",
                           plan.cube.ref.name, len(k))
            _score_from_cube(
                _CubePlan(plan.cube, plan.xs, plan.ys, plan.col0, plan.row0,
                          plan.sel.iloc[k], plan.ref, plan.pos[k]),
                params, state, memory_budget, progress=False)


def _epsg_code(crs) -> Optional[int]:
    """EPSG code of *crs*, or ``None`` if it has none."""
    from pyproj import CRS
    return CRS.from_user_input(crs).to_epsg()


class _Accumulator:
    """ROI-wide running totals, keyed by granule."""

    def __init__(self, mask_shape, stride):
        self.ms, self.ns = mask_shape
        self.stride = stride
        self.index: dict[str, int] = {}
        self.rows: list[dict] = []
        self.good = []
        self.valid = []
        self.n_valid = []
        self.n_good = []
        self.bias_hist = []
        self.scat_hist = []

    def register(self, sel: pd.DataFrame, cube_name: str) -> np.ndarray:
        """Ensure every pair in *sel* has a slot; return its row positions."""
        pos = np.empty(len(sel), dtype=int)
        for k, (_, row) in enumerate(sel.iterrows()):
            g = row["granule"]
            i = self.index.get(g)
            if i is None:
                i = self.index[g] = len(self.rows)
                self.rows.append({
                    "granule": g,
                    "scene_1": row["scene_1"], "scene_2": row["scene_2"],
                    "platform_1": row["platform_1"], "platform_2": row["platform_2"],
                    "date_1": row["date_1"], "date_2": row["date_2"],
                    "mid_date": row["mid_date"], "date_dt": row["date_dt"],
                    "cube": cube_name,
                })
                self.good.append(np.zeros((self.ms, self.ns), dtype=bool))
                self.valid.append(np.zeros((self.ms, self.ns), dtype=bool))
                self.n_valid.append(0)
                self.n_good.append(0)
                self.bias_hist.append(np.zeros(len(_HIST_EDGES) - 1, dtype=np.int64))
                self.scat_hist.append(np.zeros(len(_HIST_EDGES) - 1, dtype=np.int64))
            pos[k] = i
        return pos

    def add(self, pos, good, valid, resid, scatter, place):
        """Merge one scored tile."""
        row, col = place
        s = self.stride
        # Decimated mask cells whose source pixel lands in this tile.
        dr0 = -(-row // s)
        dc0 = -(-col // s)
        sub_r = slice(dr0 * s - row, good.shape[1], s)
        sub_c = slice(dc0 * s - col, good.shape[2], s)
        dr1 = dr0 + len(range(*sub_r.indices(good.shape[1])))
        dc1 = dc0 + len(range(*sub_c.indices(good.shape[2])))

        n_valid = valid.sum(axis=(1, 2))
        n_good = good.sum(axis=(1, 2))
        for k, i in enumerate(pos):
            if n_valid[k] == 0:
                continue
            self.n_valid[i] += int(n_valid[k])
            self.n_good[i] += int(n_good[k])
            self.good[i][dr0:dr1, dc0:dc1] |= good[k, sub_r, sub_c]
            self.valid[i][dr0:dr1, dc0:dc1] |= valid[k, sub_r, sub_c]
            m = valid[k]
            self.bias_hist[i] += np.histogram(resid[k][m], bins=_HIST_EDGES)[0]
            self.scat_hist[i] += np.histogram(scatter[k][m], bins=_HIST_EDGES)[0]

    def finish(self, grid: ROIGrid, params: QualityParams) -> PairQuality:
        if not self.rows:
            empty = np.zeros((0, self.ms, self.ns), dtype=bool)
            return PairQuality(pd.DataFrame(), empty, empty.copy(), grid,
                               self.stride, params)
        pairs = pd.DataFrame(self.rows).set_index("granule")
        n_roi = grid.size
        pairs["match_frac"] = np.asarray(self.n_valid) / n_roi
        pairs["credible_frac"] = np.asarray(self.n_good) / n_roi
        pairs["credibility"] = (pairs["credible_frac"] /
                                pairs["match_frac"].replace(0, np.nan))
        pairs["bias_m"] = [_hist_median(h) for h in self.bias_hist]
        pairs["scatter_m"] = [_hist_median(h) for h in self.scat_hist]

        masks = np.stack(self.good)
        valid = np.stack(self.valid)
        logger.info("Scored %d pairs; masks %.0f MB", len(pairs),
                    (masks.nbytes + valid.nbytes) / 1e6)
        return PairQuality(pairs, masks, valid, grid, self.stride, params)


def _score_tile(sel, pos, data, ref, params, state, ref_window, keep, place):
    """Score one read tile for every pair, then hand it to the accumulator."""
    ys, xs = ref_window
    vx, vy, valid = data["vx"], data["vy"], data["valid"]
    dt_yr = (sel["date_dt"].to_numpy() / 365.25)[:, None, None]

    # Reference displacement for each layer's year.
    years = sel["mid_date"].dt.year.to_numpy()
    rvx = np.empty(vx.shape, dtype="float32")
    rvy = np.empty_like(rvx)
    for yr in np.unique(years):
        ax, ay = ref.for_year(int(yr))
        hit = years == yr
        rvx[hit] = ax[ys, xs]
        rvy[hit] = ay[ys, xs]

    dx = np.where(valid, (vx - rvx) * dt_yr, np.nan).astype("float32")
    dy = np.where(valid, (vy - rvy) * dt_yr, np.nan).astype("float32")
    del rvx, rvy

    resid = np.hypot(dx, dy)
    scatter = np.hypot(dx - _box_mean(dx, params.window),
                       dy - _box_mean(dy, params.window))
    del dx, dy

    # Tolerances, in metres of displacement.
    ref_disp = ref.v0[ys, xs][None] * dt_yr
    slack = (ref.amp[ys, xs][None] * dt_yr) if params.seasonal else 0.0
    bias_tol = params.bias_floor_m + params.bias_rel * ref_disp + slack
    scat_tol = params.scatter_floor_m + params.scatter_rel * ref_disp

    defined = ref.defined[ys, xs][None]
    good = valid & defined & (resid < bias_tol) & (scatter < scat_tol)
    valid = valid & defined

    kr, kc = keep
    state.add(pos,
              good[:, kr, kc], valid[:, kr, kc],
              resid[:, kr, kc], scatter[:, kr, kc], place)
