"""Cloud-mask a Greenland ROI's Landsat stack cell by cell, against clear overpasses close in time.

Over Crosson (``roi_classify.py``) each season's reference is the median of
its clear overpasses.  A Greenland melt season changes the surface within
the season (snow goes; bare ice, melt water and crevasses appear; the fjord
empties and fills with ice), and many overpasses reach only part of the ROI.
Measured over Umiamako 2020 (1.92 km windows, 30 m red band):

- Whole-image agreement (median over cells of the RMS spectral difference
  after one scalar offset per pair) is 0.06-0.4 between clear overpasses,
  ~1.0 between clear and overcast, **but 0.4-0.7 between two overcast ones**:
  featureless cloud has the same flat spectrum everywhere, so overcast
  overpasses vouch for each other and "cloud is never in the same place twice"
  does not hold for it.
- What does separate them is texture *level*: the median log power of the
  finest band is -4.6..-4.9 on clear overpasses and -7.5..-8.4 under overcast,
  against a sun effect of ~0.3 over the season.  A freely fitted offset hides
  exactly that, and so would hide thin cloud, which mostly attenuates texture.

So:

1. **Anchors** are overpasses whose texture level is within LEVEL_DROP of the
   most textured overpass within LEVEL_DAYS, and which agree (whole-image
   distance <= ANCHOR_D) with ANCHOR_K other such overpasses within
   ANCHOR_DAYS.
2. **Sun slope**: log power shifts with log10(cot sun elevation); one slope is
   fitted to the pair offsets between anchors.
3. **Reference** of each overpass: per cell, the median of the sun-normalised
   spectra of the anchors (other than itself) within WINDOW_DAYS, widened until
   REF_MIN anchors cover the cell.
4. **Departure** = RMS over bands of (spectrum - sun-shifted reference - offset),
   the offset measured on shape-clear cells but held within +-MAX_OFFSET, so a
   veil over the whole scene cannot be absorbed.
5. **Local noise.**  How far clear overpasses depart from their reference
   depends on the time of year: 0.04-0.11 (median over cells) in April, when the
   surface is still, 0.2-0.26 in July-August.  A thin veil (2023-04-11) departs
   0.26 -- clear by a fixed threshold, plainly not by its neighbours.  So the
   *noise* of an overpass is the median departure of the anchors within
   WINDOW_DAYS of it; an anchor departing more than ANCHOR_REL x its noise is
   demoted and the references rebuilt, and a cell is cloudy at or above
   THR_REL x noise, held within [THR_MIN, THRESHOLD].
6. Two kinds of cell are reported but not scored.  Those whose windows touch
   the fjord (no GRIMP velocity): open water and drifting icebergs agree with
   nothing.  And **smooth** ones, whose clear texture level (median over the
   anchors) is below LEVEL_MIN: on the snow plateau north-east of Umiamako clear
   and overcast spectra are the same (level < -6.5 either way), so cloud cannot be
   seen there, while melt changes the little texture there is between the sparse
   late-summer anchors (median anchor departure > 0.8 in July-August, against
   0.21-0.26 elsewhere).

Run from notebooks/, after gl_stack.py has filled the cache:

    python gl_classify.py Umiamako

Writes results/<roi>/classify.npz (per-cell departures and masks, gitignored)
and summary.csv, one row per overpass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import gl_stack as gs

ANCHOR_DAYS = 48    # partners an anchor is judged against come from within this many days
ANCHOR_D = 0.45     # whole-image distance at which two overpasses agree
ANCHOR_K = 2        # agreeing partners an anchor needs
LEVEL_DAYS = 30     # the texture level is compared with the most textured overpass this close in time
LEVEL_DROP = 1.0    # log10 power below that which rules an overpass out as an anchor
MIN_ANCHOR_DATA = 0.3   # share of the ROI's cells an anchor must cover
WINDOW_DAYS = 24    # anchors this close in time build an overpass's reference ...
REF_MIN = 2         # ... widened until this many cover the cell
SHAPE_CLEAR = 0.15  # shape departure below which a cell measures the scene offset
MIN_CLEAR = 2000    # shape-clear cells needed to measure it (of ~61k)
LEVEL_MIN = -6.0    # clear texture level below which a cell is too smooth to judge
MAX_OFFSET = 0.25   # largest scene offset allowed beyond the sun's
THRESHOLD = 0.50    # departure at which a cell is cloudy, at most ...
THR_MIN = 0.25      # ... and at least
THR_REL = 3.0       # ... and otherwise this many times the local noise
ANCHOR_REL = 2.0    # an anchor departing more than this x its local noise is demoted
MAX_PASSES = 12     # ... in up to this many rounds
SHAPE_GATE = 0.25   # quantile of shape distance below which cells set a pair's offset
MIN_OVERLAP = 400   # cells two overpasses must share to be compared


# ------------------------------------------------------------------ inputs
def load(name: str):
    """``(meta, P)``: the cached overpasses in date order and their spectra (n, nb, ny, nx)."""
    inv = pd.read_csv(gs.inventory_file(name))
    inv["date"] = pd.to_datetime(inv.date, utc=True, format="ISO8601")
    files = {f.stem.replace("_", " "): f for f in gs.cache_dir(name).glob("*.npz") if ".part" not in f.name}
    # Only what the inventory still selects: a cache built before gl_stack.triage existed can
    # hold overpasses it would now skip, and classifying them would not match a fresh run.
    meta = gs.selected(inv)
    meta = meta[meta.key.isin(files)].sort_values("date").reset_index(drop=True)
    P = None
    for i, k in enumerate(meta.key):
        with np.load(files[k]) as z:
            p = z["P"]
        if P is None:
            P = np.empty((len(meta),) + p.shape, "float32")
        P[i] = p
    return meta, P


ICE_MASK = Path(__file__).with_name("downloads") / "zenodo_23198759" / "GreenlandIceMask_2018.1_2026.5_100m_v5.tif"
ICE_MASK_URL = "https://zenodo.org/records/23198759"   # Smith & Sutterley, ICESat-2 ATL14/15 ice masks, v5


def grimp_gaps(name: str, year: int, T, shape):
    """Where the season's annual GRIMP mosaic (Dec-Nov) has no velocity, or None if there is no mosaic.

    The window is cached in results/<roi>/grimp_annual_<year>_vv.npz.
    """
    import gl_grimp as gg
    from affine import Affine
    f = gs.RESULTS / name.lower() / f"grimp_annual_{year}_vv.npz"
    if not f.exists():
        g = gg.granules("annual", f"{year}-06-01", f"{year}-06-02")
        if g.empty:
            return None
        a, Ta = gg.read(g.vv.iloc[0], gs.grid(name)[0])
        np.savez_compressed(f, vv=a, transform=np.array(Ta)[:6])
    z = np.load(f)
    return ~np.isfinite(gg.to_grid(z["vv"], Affine(*z["transform"]), T, shape, "nearest"))


def ice_mask(T, shape):
    """``(times, ice)``: the ATL14/15 ice mask's time slices (decimal years) and ice (bool) on a grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    if not ICE_MASK.exists():
        raise FileNotFoundError(
            f"{ICE_MASK} is missing (25 MB, {ICE_MASK_URL}).  Download it with\n"
            f"    wget -P {ICE_MASK.parent} {ICE_MASK_URL}/files/{ICE_MASK.name}\n"
            "(on NASA MAAP use wget: Zenodo has refused Python's requests from there)")
    with rasterio.open(ICE_MASK) as ds:
        times = np.array([float(ds.tags(i)["time"]) for i in range(1, ds.count + 1)])
        ice = np.zeros((ds.count,) + tuple(shape), "uint8")
        for i in range(ds.count):
            reproject(rasterio.band(ds, i + 1), ice[i], dst_transform=T, dst_crs=f"EPSG:{gs.EPSG}",
                      resampling=Resampling.nearest)
    return times, ice == 1


def season_fjord(name: str, T, shape):
    """``{season: fjord}`` on a grid: open water and melange in each season of SEASONS.

    Where GRIMP has an annual mosaic for the season (v5 ends with Dec 2022-Nov 2023)
    the fjord is where it has no velocity: GRIMP covers rock, so its gaps are the fjord
    alone.  Later seasons take the ATL14/15 ice mask (ICE_MASK, ~5 slices a year at 100 m):
    pixels non-ice in any of its slices within the season, less *land* -- pixels non-ice
    in every slice that have velocity in every GRIMP year.  Over Umiamako_front in
    2019-2023 the two agree to within 1-3 km2 of ~25 km2, and the terminus has stayed
    within ~300 m since 2019.
    """
    out, missing = {}, []
    for year in gs.SEASONS:
        g = grimp_gaps(name, year, T, shape)
        if g is None:
            missing.append(year)
        else:
            out[year] = g
    if missing:
        if not out:
            raise RuntimeError("no GRIMP year to tell rock from fjord in the ice mask")
        times, ice = ice_mask(T, shape)
        land = (~ice).all(0) & ~np.any(list(out.values()), 0)
        for year in missing:
            t0, t1 = (_decimal_year(pd.Timestamp(d)) for d in gs.SEASONS[year])
            sel = (times >= t0) & (times <= t1)
            if not sel.any():                            # past the mask's last slice: the nearest one
                sel = np.abs(times - (t0 + t1) / 2) == np.abs(times - (t0 + t1) / 2).min()
            out[year] = (~ice[sel]).any(0) & ~land
    return out


def _decimal_year(t: pd.Timestamp) -> float:
    y0 = pd.Timestamp(year=t.year, month=1, day=1)
    return t.year + (t - y0) / (pd.Timestamp(year=t.year + 1, month=1, day=1) - y0)


def zones(name: str, shape):
    """``(inside, fjord)`` on the cell grid: cell centre inside the polygon; window touching the fjord.

    The fjord is the union of every season's (:func:`season_fjord`), so it spans the
    terminus's positions over the years, dilated by half a window.
    """
    from scipy import ndimage as ndi
    from shapely import contains_xy
    T = gs.cell_transform(name)
    jj, ii = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    x, y = T * (jj + 0.5, ii + 0.5)
    inside = contains_xy(gs.polygon(name), x, y)
    water = np.any(list(season_fjord(name, T, shape).values()), 0)
    half = int(np.ceil(gs.N_LW * gs.RES / (gs.RES * gs.DEC)))           # half a window, in cells
    fjord = ndi.binary_dilation(water, iterations=half)
    return inside, fjord




# ------------------------------------------------------------------ 1. anchors
def pair_offset(a, b):
    """Scalar offset of spectra *a* - *b* (nb, n) over the cells whose shapes agree best; NaN if too few."""
    d = a - b
    m = d.mean(0)
    shape = np.sqrt(((d - m) ** 2).mean(0))
    ok = np.isfinite(shape)
    if ok.sum() < MIN_OVERLAP:
        return np.nan
    gate = np.quantile(shape[ok], SHAPE_GATE)
    return float(np.median(m[ok & (shape <= gate)]))


def days(meta):
    return meta.date.values.astype("datetime64[s]").astype("int64") / 86400.0


def agreement(X, meta, max_days=ANCHOR_DAYS):
    """``(M, O)``: whole-image distance and pair offset between overpasses within *max_days*."""
    n, t = len(X), days(meta)
    M, O = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(t[j] - t[i]) > max_days or meta.season[i] != meta.season[j]:
                continue
            o = pair_offset(X[i], X[j])
            if np.isfinite(o):
                M[i, j] = M[j, i] = np.nanmedian(np.sqrt(((X[i] - X[j] - o) ** 2).mean(0)))
                O[i, j], O[j, i] = o, -o
    return M, O


def texture_level(X):
    """Median over cells of each overpass's band-mean log power."""
    with np.errstate(invalid="ignore"):
        return np.nanmedian(X.mean(1), 1)


def anchors(meta, X, M, verbose=True):
    """Overpasses textured like the clearest nearby and agreeing with ANCHOR_K others."""
    t, L = days(meta), texture_level(X)
    data = np.isfinite(X).all(1).mean(1)
    top = np.array([np.nanmax(np.where(np.abs(t - ti) <= LEVEL_DAYS, L, np.nan)) for ti in t])
    cand = (L >= top - LEVEL_DROP) & (data >= MIN_ANCHOR_DATA)
    for _ in range(3):                                 # partners must themselves be candidates
        Mc = np.where(cand[None, :], M, np.inf)
        np.fill_diagonal(Mc, np.inf)
        kth = np.sort(np.where(np.isfinite(Mc), Mc, np.inf), 1)[:, ANCHOR_K - 1]
        new = cand & (kth <= ANCHOR_D)
        if (new == cand).all():
            break
        cand = new
    if verbose:
        print(f"  {cand.sum()} anchors of {len(cand)} "
              f"({', '.join(f'{s}: {cand[meta.season.values == s].sum()}' for s in np.unique(meta.season))})",
              flush=True)
    return cand, L, top


# ------------------------------------------------------------------ 2-4. reference and departure
def sun_slope(meta, O, anc):
    """Slope of pair offset against the pair's difference in log10(cot sun elevation), over anchors."""
    from cloudFreeImages.fftcloud import log_cot
    lc = log_cot(meta.sun_el.values)
    i, j = np.nonzero(np.isfinite(O) & anc[:, None] & anc[None, :])
    x, y = lc[i] - lc[j], O[i, j]
    return float((x * y).sum() / (x * x).sum()), lc


def departures(meta, X, anc, slope, lc):
    """Per cell of each overpass: departure from its reference, its offset and its anchors."""
    n, t = len(X), days(meta)
    Xn = X - (slope * lc)[:, None, None]                     # sun-normalised spectra
    dep = np.full((n, X.shape[-1]), np.nan, "float32")
    lev = np.full((n, X.shape[-1]), np.nan, "float32")       # band-mean residual: < 0 is a veil
    off = np.zeros(n)
    used = []
    for i in range(n):
        others = anc & (np.arange(n) != i)
        ref = np.full(X.shape[1:], np.nan, "float32")
        w = WINDOW_DAYS
        while np.isnan(ref).any() and w <= 4 * WINDOW_DAYS:
            near = np.flatnonzero(others & (np.abs(t - t[i]) <= w))
            cover = np.isfinite(Xn[near]).all(1).sum(0) >= REF_MIN if len(near) else np.zeros(X.shape[-1], bool)
            fill = np.isnan(ref).any(0) & cover
            if fill.any():
                ref[:, fill] = np.nanmedian(Xn[near][:, :, fill], 0)
            w += 8
        used.append(";".join(meta.key.values[near]))
        d = Xn[i] - ref
        m = d.mean(0)
        shape = np.sqrt(((d - m) ** 2).mean(0))
        ok = shape < SHAPE_CLEAR
        if ok.sum() >= MIN_CLEAR:
            off[i] = np.clip(np.median(m[ok]), -MAX_OFFSET, MAX_OFFSET)
        dep[i] = np.sqrt(((d - off[i]) ** 2).mean(0))
        lev[i] = m - off[i]
    return dep, lev, off, used


def local_noise(meta, med, anc):
    """Median departure of the anchors (other than itself) within WINDOW_DAYS of each overpass, widened to 2."""
    t = days(meta)
    out = np.full(len(meta), np.nan)
    for i in range(len(meta)):
        for w in range(WINDOW_DAYS, 5 * WINDOW_DAYS, 8):
            near = anc & (np.abs(t - t[i]) <= w) & (np.arange(len(meta)) != i) & np.isfinite(med)
            if near.sum() >= 2:
                out[i] = np.median(med[near])
                break
    return out


def on_grid(v, cells, fill=np.nan):
    out = np.full(v.shape[:-1] + cells.shape, fill, "float32")
    out[..., cells] = v
    return out


# ------------------------------------------------------------------ main
def run(name: str, thr: float = THRESHOLD, verbose: bool = True):
    meta, P = load(name)
    inside, fjord = zones(name, P.shape[-2:])
    cells = inside & ~fjord
    X = P[:, :, cells]
    if verbose:
        print(f"{len(meta)} overpasses, {cells.sum()} scored cells ({fjord[inside].mean():.0%} of the ROI is fjord)",
              flush=True)
    M, O = agreement(X, meta)
    anc, L, top = anchors(meta, X, M, verbose)
    slope, lc = sun_slope(meta, O, anc)
    if verbose:
        print(f"  sun slope {slope:+.2f} per unit log10(cot elev)", flush=True)
    with np.errstate(invalid="ignore"):
        smooth = np.nanmedian((X[anc] - (slope * lc[anc])[:, None, None]).mean(1), 0) < LEVEL_MIN
    if verbose:
        print(f"  {smooth.mean():.0%} of the cells outside the fjord are too smooth to judge", flush=True)
    for it in range(MAX_PASSES):        # five seasons took four passes to settle
        dep, lev, off, used = departures(meta, X, anc, slope, lc)
        dep[:, smooth] = np.nan
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(dep, 1)
        noise = local_noise(meta, med, anc)
        demote = anc & (med > ANCHOR_REL * noise)
        if verbose:
            print(f"  pass {it + 1}: demoted {', '.join(meta.key[demote]) or 'none'}", flush=True)
        if not demote.any():
            break
        anc = anc & ~demote
    else:
        print(f"  WARNING: anchors still being demoted after {MAX_PASSES} passes", flush=True)
    thr_i = np.clip(THR_REL * noise, THR_MIN, thr)
    scored = (~smooth).sum()
    data = np.isfinite(dep)
    clear = dep < thr_i[:, None]
    summ = meta[["key", "sensor", "date", "season", "path", "roi_cover", "catalog_cc", "sun_el"]].copy()
    summ["anchor"] = anc
    summ["level"] = L
    summ["level_top"] = top
    summ["offset"] = off
    summ["noise"] = noise
    summ["threshold"] = thr_i
    summ["data_share"] = data.mean(1)
    summ["clear_share"] = clear.sum(1) / scored                    # of all scored cells of the ROI
    with np.errstate(invalid="ignore"):
        summ["clear_of_data"] = clear.sum(1) / data.sum(1)
        summ["median_dep"] = med
    summ["reference"] = used
    out = gs.RESULTS / name.lower()
    summ.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    np.savez_compressed(out / "classify.npz", keys=np.array(meta.key.tolist(), "U"), cells=cells, inside=inside,
                        fjord=fjord, smooth=on_grid(smooth, cells, False).astype(bool),
                        departure=on_grid(dep, cells), level=on_grid(lev, cells),
                        M=M.astype("float32"), threshold=thr_i, slope=slope)
    return summ


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Umiamako"
    s = run(name)
    print(s.assign(date=s.date.dt.strftime("%Y-%m-%d"))[
        ["key", "roi_cover", "catalog_cc", "anchor", "level", "offset", "data_share", "clear_share",
         "clear_of_data", "median_dep"]].to_string(float_format=lambda v: f"{v:.2f}"))
