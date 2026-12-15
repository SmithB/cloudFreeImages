"""Standing water on the glacier surface of a Greenland ROI, from its clear Landsat overpasses.

From June to August melt water ponds on Umiamako's trunk and shows blue in the
movies of ``gl_movie.py``.  A pixel is water when its red is depressed well
below its green.  Water absorbs red roughly ten times more strongly than green,
while ice, snow and rock in sun keep green/red near 1-1.3.  Snow in shadow is
blue as well, lit by the sky, but the sky reddens it evenly across the spectrum
(Rayleigh, ~ wavelength^-4), so its blue/green and green/red ratios rise
together; water's green/red rises much more than its blue/green.  So, on TOA
reflectance:

    log(g/r) > GR_MIN   and   log(g/r) - log(b/g) > BEND_MIN

and clusters smaller than MIN_PX are dropped.  The plain blue-red index
(NDWI_ice) cannot be used here: every shaded snow slope passes it.  Measured on
Umiamako_front: the 20 clear March-April frames, when the surface is frozen, give
~27 water pixels per frame on the glacier, against ~690 per frame in June-July.
The fjord (no GRIMP velocity, or off the ATL14/15 ice mask, in any season; plus FJORD_PAD) is left out: open
water and melange pass the test.  Cloud: pixels under the broad cloudy patches
that the movie veils are not looked at.  Scattered cells the classifier calls
cloudy on clear days are not removed, because ponding is itself a surface change
the classifier flags.

1. **Frequency map**: per pixel, the share of the clear June-August frames (the
   movie's frames, clear_share >= MIN_CLEAR) in which it is water, over a
   greyscale clear late-summer frame.
2. **Regions**: pixels that are water in at least CORE_SHARE of the frames (any month),
   merged within MERGE_PX, kept where at least REGION_MIN_PX of them lie on the
   glacier polygon.  Named A, B, ... from upstream (farthest from the terminus
   point) down.
3. **Water area** of each region in every overpass that sees at least SEEN_MIN
   of the region (data, outside the cloud veil), drawn as one line per season,
   the seasons stacked with a vertical offset.

Run from notebooks/, after gl_classify.py:

    python gl_water.py Umiamako_front

Writes, in results/<roi>/water/: water_frequency.png (the map), water_regions.png
(the stacked area plots), water_area.csv (one row per overpass and region),
water_frequency.tif and water_regions.geojson (EPSG:3413, for QGIS).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import gl_movie as gm
import gl_stack as gs

GR_MIN = 0.25       # log(green / red) of water ...
BEND_MIN = 0.12     # ... and how far it exceeds log(blue / green): red absorbed, not just a bluer light
MIN_PX = 5          # smallest cluster of water pixels counted (4500 m2)
FJORD_PAD = 5       # pixels added around the no-velocity fjord
MELT_MONTHS = (6, 7, 8)   # frames the frequency map counts
MIN_SEEN = 5        # clear melt-season views a pixel needs to get a frequency
CORE_SHARE = 0.04   # share of the frames a pixel must be water in to seed a region (3 of 76, 8 of 212) ...
CORE_MIN = 3        # ... and never fewer frames than this.  A fixed count let more seasons seed more
                    # pixels, until rarely-wet ones bridged A with C and E-G: the regions should not
                    # change because seasons were added (A-G are the same from 76 frames or 212)
MERGE_PX = 20       # ... merged with others within this many pixels (600 m) ...
REGION_MIN_PX = 50  # ... and kept with at least this many seed pixels on the glacier
SEEN_MIN = 0.95     # share of a region an overpass must see for its water area to count
GLACIER = "Umiamako_trunk"   # polygon in greenland_ROI_polys.geojson
# Figure tokens (dataviz reference palette): sequential blue ramp, five categorical slots, ink.
RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
SERIES = RAMP[3]    # every season's line: each has its own labelled row, so position, not hue, says which
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


# ------------------------------------------------------------------ per overpass
def frame_transform(name: str):
    from affine import Affine
    rows, cols = gm.frame_window(name)
    return gs.grid(name)[1] * Affine.translation(cols.start, rows.start)


def fjord_mask(name: str):
    """Frame pixels that are fjord in any season (gl_classify.season_fjord), padded."""
    from scipy import ndimage as ndi
    import gl_classify as gc
    rows, cols = gm.frame_window(name)
    shp = (rows.stop - rows.start, cols.stop - cols.start)
    water = np.any(list(gc.season_fjord(name, frame_transform(name), shp).values()), 0)
    return ndi.binary_dilation(water, iterations=FJORD_PAD)


def water_mask(rgb, valid):
    """Water pixels of a (3, ny, nx) TOA reflectance frame, clusters under MIN_PX dropped."""
    from scipy import ndimage as ndi
    r, g, b = rgb
    ok = valid & (rgb > 0.01).all(0)
    with np.errstate(all="ignore"):
        lgr = np.log(g / r)
        w = ok & (lgr > GR_MIN) & (lgr - np.log(b / g) > BEND_MIN)
    lab, _ = ndi.label(w)
    big = np.bincount(lab.ravel()) >= MIN_PX
    big[0] = False
    return big[lab]


def one(args):
    """``(water, seen)`` of one overpass on the frame, bit-packed."""
    name, key, cloudy, fjord = args
    rows, cols = gm.frame_window(name)
    with np.load(gs.cache_dir(name) / (key.replace(" ", "_") + ".npz")) as z:
        rgb = z["rgb"][:, rows, cols].astype("float32") / 1e4
    seen = (rgb > 0).all(0) & ~fjord & ~(gm.cloud_veil(name, cloudy)[rows, cols] > 0.5)
    return np.packbits(water_mask(rgb, seen)), np.packbits(seen)


def scan(name: str, summ, c, fjord, workers: int = 4):
    """Water and seen masks of every overpass, (n, ny, nx) bool."""
    keys = list(c["keys"])
    jobs = []
    for k in summ.key:
        i = keys.index(k)
        dep = c["departure"][i]
        jobs.append((name, k, np.isfinite(dep) & (dep >= c["threshold"][i]), fjord))
    W = np.empty((len(jobs),) + fjord.shape, bool)
    S = np.empty_like(W)
    n = fjord.size
    with ProcessPoolExecutor(workers) as ex:
        for i, (w, s) in enumerate(ex.map(one, jobs, chunksize=4)):
            W[i] = np.unpackbits(w, count=n).reshape(fjord.shape).astype(bool)
            S[i] = np.unpackbits(s, count=n).reshape(fjord.shape).astype(bool)
    return W, S


# ------------------------------------------------------------------ regions
def regions(name: str, W_frames, glacier):
    """Labelled region footprints (0 = none), lettered from upstream down."""
    from scipy import ndimage as ndi
    core = W_frames.sum(0) >= max(CORE_MIN, round(CORE_SHARE * len(W_frames)))
    lab, n = ndi.label(ndi.binary_dilation(core, iterations=MERGE_PX))     # groups (diamond reach)
    dist, (ri, ci) = ndi.distance_transform_edt(~core, return_indices=True)
    lab = np.where(dist <= MERGE_PX, lab[ri, ci], 0)                         # footprints: round, nearest group
    keep = [k for k in range(1, n + 1) if (core & glacier & (lab == k)).sum() >= REGION_MIN_PX]
    # upstream first: farthest from the terminus point
    T = frame_transform(name)
    c, r = ~T * gm.POINT
    def dist(k):
        rr, cc = np.nonzero(core & (lab == k))
        return np.hypot(rr.mean() - r, cc.mean() - c)
    keep.sort(key=dist, reverse=True)
    out = np.zeros(lab.shape, "uint8")
    for j, k in enumerate(keep, 1):
        out[lab == k] = j
    return out, [chr(64 + j) for j in range(1, len(keep) + 1)]


def glacier_mask(name: str):
    from shapely import contains_xy
    rows, cols = gm.frame_window(name)
    jj, ii = np.meshgrid(np.arange(cols.stop - cols.start) + 0.5, np.arange(rows.stop - rows.start) + 0.5)
    x, y = frame_transform(name) * (jj, ii)
    return contains_xy(gs.polygon(GLACIER), x, y)


# ------------------------------------------------------------------ figures
def backdrop(name: str, summ, frames):
    """Greyscale of the clearest July-August frame, and its key."""
    late = summ[frames & summ.date.dt.month.isin([7, 8])]
    key = late.sort_values("clear_share").key.iloc[-1]
    rows, cols = gm.frame_window(name)
    with np.load(gs.cache_dir(name) / (key.replace(" ", "_") + ".npz")) as z:
        rgb = z["rgb"][:, rows, cols].astype("float32") / 1e4
    v = np.clip((rgb.mean(0) - gm.LO) / (gm.HI - gm.LO), 0, 1) ** gm.GAMMA
    return 0.12 + 0.7 * v, key                    # held off black and white so the blues read on both


def extent_km(T, shape, r0=0, r1=None, c0=0, c1=None):
    """imshow extent (km) of rows r0:r1, columns c0:c1 of a grid with transform T."""
    r1 = shape[0] if r1 is None else r1
    c1 = shape[1] if c1 is None else c1
    x0, y1 = T * (c0, r0)
    x1, y0 = T * (c1, r1)
    return [x0 / 1e3, x1 / 1e3, y0 / 1e3, y1 / 1e3]


def outline(ax, m, ext, lw=0.9):
    """A footprint's edge, dark on a white halo."""
    h, w = m.shape
    xs, ys = np.linspace(ext[0], ext[1], w), np.linspace(ext[3], ext[2], h)
    ax.contour(xs, ys, m, [0.5], colors="white", linewidths=lw + 1.3)
    ax.contour(xs, ys, m, [0.5], colors=INK, linewidths=lw)


def scale_bar(ax, x, y, km, lw=3, fs=11):
    from matplotlib import patheffects as pe
    ax.plot([x, x + km], [y, y], color="white", lw=lw + 3, solid_capstyle="butt")
    ax.plot([x, x + km], [y, y], color=INK, lw=lw, solid_capstyle="butt")
    ax.annotate(f"{km:g} km", (x + km / 2, y), xytext=(0, lw / 2 + 3), textcoords="offset points", ha="center",
                va="bottom", fontsize=fs, color=INK, path_effects=[pe.withStroke(linewidth=3, foreground="white")])


def label_spot(lab, j, gap=8):
    """``(col, row, ha, va)`` for region j's letter: above its footprint, else left, below or right of it --
    the first spot that is in the frame and clear of every footprint."""
    h, w = lab.shape
    rr, cc = np.nonzero(lab == j)
    top, bot, lef, rig = rr.argmin(), rr.argmax(), cc.argmin(), cc.argmax()
    spots = [(cc[top], rr[top] - gap, "center", "bottom"), (cc[lef] - gap, rr[lef], "right", "center"),
             (cc[bot], rr[bot] + gap, "center", "top"), (cc[rig] + gap, rr[rig], "left", "center")]
    for c, r, ha, va in spots:
        dr = {"bottom": -2 * gap, "top": 2 * gap}.get(va, 0)      # the letter's own body
        dc = {"right": -2 * gap, "left": 2 * gap}.get(ha, 0)
        probe = [(r, c), (r + dr, c + dc), (r + dr // 2, c + dc // 2)]
        if all(0 <= a < h and 0 <= b < w and lab[a, b] == 0 for a, b in probe):
            return c, r, ha, va
    return spots[0]


def plot_map(name, freq, lab, letters, fjord, grey, grey_key, n_frames, span, f):
    """The frequency map over the whole frame, and a zoom on each region below it."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.colors import BoundaryNorm, ListedColormap
    T = frame_transform(name)
    h, w = freq.shape
    top = np.nanmax(freq)
    bounds = [1e-3, 0.05, 0.1, 0.2, 0.3, 0.4, max(top, 0.41)]
    cmap = ListedColormap(RAMP)
    norm = BoundaryNorm(bounds, cmap.N)
    wet = np.ma.masked_where(~(freq > 0), freq)
    ncol = 4
    nzoom_rows = int(np.ceil(len(letters) / ncol))
    fig = plt.figure(figsize=(14, 13.2 + 3.6 * nzoom_rows), layout="constrained")
    top_f, bot_f = fig.subfigures(2, 1, height_ratios=[13.2, 3.6 * nzoom_rows])
    ax = top_f.subplots()
    ext = extent_km(T, freq.shape)
    ax.imshow(grey, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax.imshow(wet, cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
    xs, ys = np.linspace(ext[0], ext[1], w), np.linspace(ext[3], ext[2], h)
    ax.contour(xs, ys, fjord, [0.5], colors="white", linewidths=1.0, linestyles="--")
    for j, L in enumerate(letters, 1):
        m = lab == j
        outline(ax, m, ext)
        c, r, ha, va = label_spot(lab, j)
        lx, ly = T * (c + 0.5, r + 0.5)
        ax.text(lx / 1e3, ly / 1e3, L, ha=ha, va=va, fontsize=15, fontweight="bold", color=INK,
                path_effects=[pe.withStroke(linewidth=4, foreground="white")])
    px, py = gm.POINT
    ax.plot(px / 1e3, py / 1e3, "o", ms=14, mfc="none", mec="#ffd200", mew=2.5)
    scale_bar(ax, ext[0] + 1.0, ext[3] - 1.2, 5)
    ax.set_xlabel("x (km, EPSG:3413)", color=INK2)
    ax.set_ylabel("y (km, EPSG:3413)", color=INK2)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_color(MUTED)
    cb = top_f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.55, pad=0.015,
                        ticks=bounds)
    cb.ax.set_yticklabels([f"{1 / n_frames:.0%} (1 view)"] + [f"{b:.0%}" for b in bounds[1:]])
    cb.set_label(f"share of the {n_frames} clear June-August views ({span}) showing standing water",
                 color=INK2)
    cb.outline.set_edgecolor(MUTED)
    ax.set_title(f"Umiamako Glacier: where melt water stands, June-August {span}", loc="left", fontsize=15,
                 color=INK, pad=10)
    # zooms: a square around each region, the same size for all
    half = max(max(np.ptp(np.nonzero(lab == j)[0]), np.ptp(np.nonzero(lab == j)[1]))
               for j in range(1, len(letters) + 1)) // 2 + 10
    zax = bot_f.subplots(nzoom_rows, ncol, squeeze=False).ravel()
    for a, (j, L) in zip(zax, enumerate(letters, 1)):
        rr, cc = np.nonzero(lab == j)
        rc, ccen = (rr.min() + rr.max()) // 2, (cc.min() + cc.max()) // 2
        r0, c0 = int(np.clip(rc - half, 0, h - 2 * half)), int(np.clip(ccen - half, 0, w - 2 * half))
        r1, c1 = r0 + 2 * half, c0 + 2 * half
        e = extent_km(T, freq.shape, r0, r1, c0, c1)
        a.imshow(grey[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1, extent=e, interpolation="nearest")
        a.imshow(wet[r0:r1, c0:c1], cmap=cmap, norm=norm, extent=e, interpolation="nearest")
        outline(a, lab[r0:r1, c0:c1] == j, e, lw=0.7)
        a.text(0.04, 0.96, L, transform=a.transAxes, ha="left", va="top", fontsize=14, fontweight="bold",
               color=INK, path_effects=[pe.withStroke(linewidth=4, foreground="white")])
        scale_bar(a, e[1] - 1.25, e[2] + 0.3, 1, lw=2, fs=9)
        a.set_xticks([])
        a.set_yticks([])
    for a in zax[len(letters):]:
        a.axis("off")
    note = (f"Backdrop: {grey_key},\ngreyscale.\n\nTransparent: never seen blue.\n\nDashed: fjord (no GRIMP velocity),"
            f"\nnot assessed.\n\nLettered outlines: the regions\nin water_regions.png.\n\nYellow circle: terminus point.")
    spare = zax[len(letters)] if len(zax) > len(letters) else None
    if spare is not None:
        spare.text(0.05, 0.95, note, transform=spare.transAxes, fontsize=9.5, color=INK2, ha="left", va="top")
    else:
        bot_f.suptitle(note.replace("\n\n", "  ").replace("\n", " "), fontsize=9, color=INK2, y=0.0, va="bottom")
    fig.savefig(f, dpi=200)
    plt.close(fig)


def plot_series(name, area, lab, letters, grey, f):
    """One panel per region: water area per overpass, one line per season, the seasons stacked."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    seasons = sorted(area.season.unique())
    n = len(letters)
    ncol = 2
    nrow = int(np.ceil((n + 1) / ncol))
    row_h = 0.9 + 0.4 * len(seasons)                          # 5.7 in for twelve seasons
    fig, axs = plt.subplots(nrow, ncol, figsize=(14, row_h * nrow), layout="constrained")
    axs = axs.ravel()
    t0, t1 = pd.Timestamp("2001-03-20"), pd.Timestamp("2001-09-23")
    for ax, (j, L) in zip(axs, enumerate(letters, 1)):
        a = area[area.region == L]
        top = max(a.area_km2.max(), 0.01)
        step = 1.3 * top
        for s_i, season in enumerate(seasons):
            off = (len(seasons) - 1 - s_i) * step                    # first season on top
            s = a[a.season == season].sort_values("date")
            col = SERIES
            ax.axhline(off, color=GRID, lw=1, zorder=1)
            if len(s):
                d = pd.to_datetime("2001-" + s.date.dt.strftime("%m-%d"))
                y = off + s.area_km2.to_numpy()
                fr = s.frame.to_numpy()
                ax.plot(d, y, color=col, lw=2, zorder=3, solid_joinstyle="round")
                ax.plot(d[fr], y[fr], "o", ms=5, color=col, mec="white", mew=1, zorder=4)
                ax.plot(d[~fr], y[~fr], "o", ms=5, color="white", mec=col, mew=1.3, zorder=4)
            ax.text(t0 - pd.Timedelta(days=2), off, str(season), ha="right", va="bottom", fontsize=10,
                    color=INK2, clip_on=False)
        # vertical scale bar
        nice = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
        bar = max(v for v in nice if v <= 0.75 * top) if top * 0.75 >= nice[0] else nice[0]
        bx = t1 + pd.Timedelta(days=3)
        ax.plot([bx, bx], [0, bar], color=INK, lw=2.5, solid_capstyle="butt", clip_on=False)
        ax.text(bx + pd.Timedelta(days=2), bar / 2, f"{bar:g} km²", va="center", ha="left", fontsize=9,
                color=INK, clip_on=False)
        ax.set_xlim(t0, t1)
        ax.set_ylim(-0.08 * step, (len(seasons) - 1) * step + 1.1 * top)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(axis="x", colors=INK2)
        for k in ("left", "right", "top"):
            ax.spines[k].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Region {L}: up to {a.area_km2.max():.2f} km² of water", loc="left", fontsize=12,
                     color=INK)
    # locator map in the next free panel
    ax = axs[n]
    T = frame_transform(name)
    ext = extent_km(T, grey.shape)
    ax.imshow(grey, cmap="gray", vmin=0, vmax=1, extent=ext)
    for j, L in enumerate(letters, 1):
        m = lab == j
        outline(ax, m, ext, lw=0.8)
        c, r, ha, va = label_spot(lab, j, gap=12)
        lx, ly = T * (c + 0.5, r + 0.5)
        ax.text(lx / 1e3, ly / 1e3, L, ha=ha, va=va, fontsize=11, fontweight="bold", color=INK,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Regions", loc="left", fontsize=12, color=INK)
    for ax in axs[n + 1:]:
        ax.set_visible(False)
    fig.suptitle("Umiamako Glacier: area of standing water in each region, one line per spring-summer",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, -0.005, "Lines are offset vertically; the black bar on the right of each panel is its area scale.  "
             "Filled dots: movie frames (>= 75% of the ROI clear).  Open dots: other overpasses that see at least "
             f"{SEEN_MIN:.0%} of the region outside cloud.", fontsize=9, color=INK2, ha="left", va="top")
    fig.savefig(f, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def write_geo(name, freq, lab, letters, area, out):
    """water_frequency.tif and water_regions.geojson, EPSG:3413.

    Each region's properties: its letter; footprint_km2; dist_km, its footprint centroid's
    distance from the terminus point (gl_movie.POINT); views, the overpasses seeing
    SEEN_MIN of it, and frame_views, those that are movie frames; max_water_km2 and
    max_water_date, its largest water area and when; max_frequency, its wettest pixel's
    share of the clear June-August frames; span, the seasons looked at.
    """
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    T = frame_transform(name)
    with rasterio.open(out / "water_frequency.tif", "w", driver="GTiff", height=freq.shape[0], width=freq.shape[1],
                       count=1, dtype="float32", crs=f"EPSG:{gs.EPSG}", transform=T, nodata=np.nan,
                       compress="deflate") as ds:
        ds.write(freq.astype("float32"), 1)
    px, py = gm.POINT
    feats = []
    for j, L in enumerate(letters, 1):
        m = lab == j
        geom = unary_union([shape(g) for g, v in shapes(m.astype("uint8"), transform=T) if v == 1])
        a = area[area.region == L]
        top = a.loc[a.area_km2.idxmax()]
        cx, cy = geom.centroid.x, geom.centroid.y
        props = dict(region=L, footprint_km2=round(m.sum() * gs.RES ** 2 / 1e6, 2),
                     dist_km=round(float(np.hypot(cx - px, cy - py)) / 1e3, 1),
                     views=int(len(a)), frame_views=int(a.frame.sum()),
                     max_water_km2=round(float(top.area_km2), 3), max_water_date=f"{top.date:%Y-%m-%d}",
                     max_frequency=round(float(np.nanmax(np.where(m, freq, np.nan))), 3),
                     span=f"{area.season.min()}-{area.season.max()}")
        feats.append(dict(type="Feature", properties=props, geometry=mapping(geom)))
    (out / "water_regions.geojson").write_text(json.dumps(dict(
        type="FeatureCollection", name=f"{name.lower()}_water_regions",
        crs=dict(type="name", properties=dict(name=f"urn:ogc:def:crs:EPSG::{gs.EPSG}")),
        features=feats), indent=1))


# ------------------------------------------------------------------ main
def main(name: str, workers: int):
    out = gs.RESULTS / name.lower()
    wd = out / "water"
    wd.mkdir(exist_ok=True)
    summ = pd.read_csv(out / "summary.csv")
    summ["date"] = pd.to_datetime(summ.date, utc=True, format="ISO8601")
    c = np.load(out / "classify.npz")
    fjord = fjord_mask(name)
    W, S = scan(name, summ, c, fjord, workers)
    frames = (summ.clear_share >= gm.MIN_CLEAR).to_numpy()
    melt = frames & summ.date.dt.month.isin(MELT_MONTHS).to_numpy()
    n_seen = S[melt].sum(0)
    freq = np.where(n_seen >= MIN_SEEN, (W[melt] & S[melt]).sum(0) / np.maximum(n_seen, 1), np.nan)
    print(f"{frames.sum()} frames, {melt.sum()} in June-August; water in "
          f"{(freq > 0).sum() * gs.RES ** 2 / 1e6:.1f} km2 at least once", flush=True)
    lab, letters = regions(name, W[frames], glacier_mask(name))
    rows = []
    for j, L in enumerate(letters, 1):
        m = lab == j
        seen = S[:, m].mean(1)
        wet = (W[:, m] & S[:, m]).sum(1) * gs.RES ** 2 / 1e6
        for i in np.flatnonzero(seen >= SEEN_MIN):
            rows.append(dict(region=L, key=summ.key[i], date=summ.date[i], season=summ.season[i],
                             frame=bool(frames[i]), seen=seen[i], area_km2=wet[i]))
        print(f"  region {L}: {m.sum() * gs.RES ** 2 / 1e6:.1f} km2 footprint, {(seen >= SEEN_MIN).sum()} views, "
              f"max water {wet[seen >= SEEN_MIN].max():.3f} km2", flush=True)
    area = pd.DataFrame(rows)
    area.to_csv(wd / "water_area.csv", index=False, float_format="%.4f")
    grey, grey_key = backdrop(name, summ, pd.Series(frames))
    span = f"{summ.season.min()}-{summ.season.max()}"
    plot_map(name, freq, lab, letters, fjord, grey, grey_key, int(melt.sum()), span, wd / "water_frequency.png")
    plot_series(name, area, lab, letters, grey, wd / "water_regions.png")
    write_geo(name, freq, lab, letters, area, wd)
    print(f"wrote {wd}/water_frequency.png, water_regions.png, water_area.csv, .tif, .geojson", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", default="Umiamako_front")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.name, a.workers)
