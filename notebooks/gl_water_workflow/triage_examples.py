"""Where the thumbnail test works and where it fails: a coastal glacier against interior snow.

The download triage in ``gl_stack.triage`` rejects an overpass before fetching its bands when
its browse JPEG (the 256 m preview stored beside the bands) is much less textured than the best
browse within 30 days.  The idea is that cloud hides surface texture.  This script checks that
idea on two 24 x 24 km boxes:

- **Umiamako_demo**, a crevassed outlet glacier on the west coast, where the surface is rough and
  the cached classifier verdicts (``results/umiamako_demo/summary.csv``) give the truth;
- **Summit**, around Summit Station at 3200 m in the middle of the ice sheet, where the snow is
  nearly featureless and the classifier refuses to judge.  The truth there comes from the
  station itself: a dark 30 m landmark that shows only when the ground can be seen, and that is
  far too small for the 256 m browse to resolve, so it cannot leak into the score it checks.

Run from notebooks/::

    python gl_water_workflow/triage_examples.py fetch     # Summit 2023 imagery: ~5 min, ~330 MB
    python gl_water_workflow/triage_examples.py figures   # scores, statistics and two figures

Outputs go to ``results/triage_examples/``; the Summit imagery to ``results/summit/cache/``.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gl_stack as gs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = gs.RESULTS / "triage_examples"
COAST, INLAND = "Umiamako_demo", "Summit"
STATION_LONLAT = (-38.4592, 72.5796)          # Summit Station, the landmark used as inland truth
SUMMIT_SEASON = {2023: ("2023-03-20", "2023-09-23")}
COAST_SEASONS = {2023: ("2023-03-20", "2023-09-23"), 2024: ("2024-03-20", "2024-09-22")}

# Both boxes in one ROI file, set at import so worker processes see it too.
OUT.mkdir(parents=True, exist_ok=True)
ROIS = OUT / "rois.geojson"
if not ROIS.exists():
    from pyproj import Transformer
    fc = json.loads((HERE / "roi.geojson").read_text())
    x, y = Transformer.from_crs(4326, 3413, always_xy=True).transform(-38.46, 72.58)
    x, y, h = round(x / 1000) * 1000, round(y / 1000) * 1000, 12000
    fc["features"].append({"type": "Feature",
                           "properties": {"name": INLAND, "note": "24 x 24 km box centred near Summit "
                                          "Station, Greenland (72.58 N, 38.46 W, ~3200 m): interior snow"},
                           "geometry": {"type": "Polygon", "coordinates": [[[x - h, y - h], [x + h, y - h],
                                        [x + h, y + h], [x - h, y + h], [x - h, y - h]]]}})
    ROIS.write_text(json.dumps(fc, indent=1))
gs.ROI_FILE = ROIS


def summit_inventory() -> pd.DataFrame:
    f = gs.inventory_file(INLAND)
    if f.exists():
        return pd.read_csv(f)
    gs.SEASONS = SUMMIT_SEASON
    inv = gs.inventory(INLAND, [2023])
    f.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(f, index=False)
    return inv


def fetch():
    """Download every usable 2023 Summit overpass; nothing is triaged, since that is under test."""
    inv = summit_inventory()
    gs.cache_dir(INLAND).mkdir(parents=True, exist_ok=True)
    todo = inv[inv.use]
    todo = todo[[not (gs.cache_dir(INLAND) / (k.replace(" ", "_") + ".npz")).exists() for k in todo.key]]
    print(f"{int(inv.use.sum())} usable Summit overpasses in 2023, {len(todo)} to fetch", flush=True)
    n_fail = 0
    with ProcessPoolExecutor(4) as ex:
        futs = [ex.submit(gs.fetch, r.key, r.ids, r.sun_el, INLAND) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, out = f.result()
            n_fail += out.startswith("FAILED")
            if i % 20 == 0 or out.startswith("FAILED"):
                print(f"  {i}/{len(futs)} {key}: {out if out.startswith('FAILED') else 'ok'}", flush=True)
    print(f"done, {n_fail} failed", flush=True)


# ------------------------------------------------------------------ the truth at each site
CLEAR, CLOUDY = 0.75, 0.25          # coast: share of the judged part of the box the classifier calls clear
VISIBLE, HIDDEN = 5.0, 2.0          # inland: station contrast at or above which the ground shows / at or below which it does not
MIN_JUDGED = 0.3                    # coast: share of the box the classifier must judge for a verdict


def coast_truth() -> pd.DataFrame:
    """The classifier's verdict on every usable coastal overpass, the ones the triage skips included.

    The notebook's ``summary.csv`` holds only the overpasses the triage kept, so the classifier is
    run again over all of them, into ``results/triage_examples/coast_all/`` (the cache is linked,
    not copied, and the notebook's own results are left alone).
    """
    import gl_classify as gc
    root = OUT / "coast_all"
    d = root / COAST.lower()
    if not (d / "summary.csv").exists():
        src = (gs.RESULTS / COAST.lower()).resolve()
        d.mkdir(parents=True, exist_ok=True)
        for f in ["cache"] + [p.name for p in src.glob("grimp_*.npz")]:
            if not (d / f).exists():
                (d / f).symlink_to(src / f)
        inv = pd.read_csv(src / "inventory.csv")
        inv.drop(columns=["skip", "skip_why", "browse_texture", "browse_rel"], errors="ignore").to_csv(
            d / "inventory.csv", index=False)
        saved = gs.RESULTS, gs.SEASONS
        gs.RESULTS, gs.SEASONS = root, COAST_SEASONS
        try:
            gc.run(COAST, verbose=False)
        finally:
            gs.RESULTS, gs.SEASONS = saved
    s = pd.read_csv(d / "summary.csv")
    s["truth_value"] = np.where(s.data_share >= MIN_JUDGED, s.clear_of_data, np.nan)
    s["truth"] = np.select([s.truth_value >= CLEAR, s.truth_value <= CLOUDY, s.truth_value.notna()],
                           ["clear", "cloudy", "mixed"], "")
    s["usable"] = s.clear_share >= 0.75            # gl_movie.MIN_CLEAR: what the workflow keeps as a frame
    return s[["key", "truth_value", "truth", "usable", "clear_share", "data_share"]]


def station_window(red: np.ndarray, half_m: float = 3000.0) -> np.ndarray:
    from pyproj import Transformer
    sx, sy = Transformer.from_crs(4326, 3413, always_xy=True).transform(*STATION_LONLAT)
    _, T, _ = gs.grid(INLAND)
    c, r = ~T * (sx, sy)
    h = int(half_m / gs.RES)
    return red[int(r) - h:int(r) + h, int(c) - h:int(c) + h]


def red_band(name: str, key: str) -> np.ndarray:
    with np.load(gs.cache_dir(name) / (key.replace(" ", "_") + ".npz")) as z:
        red = z["rgb"][0].astype("float32") / 1e4
    return np.where(red > 0, red, np.nan)


def inland_truth(keys) -> pd.DataFrame:
    """How plainly Summit Station shows in each overpass: the inland truth.

    The station is a small dark mark on bright snow.  *Station contrast* is how far the darkest
    0.1 % of a 6 km window around it sits below the window's smoothed background, in units of
    that background's own variation: ~10-30 when the station is plain, below 2 when nothing of
    the surface shows.
    """
    from scipy import ndimage as ndi
    rows = []
    for k in keys:
        f = gs.cache_dir(INLAND) / (k.replace(" ", "_") + ".npz")
        v = np.nan
        if f.exists():
            w = station_window(red_band(INLAND, k))
            if np.isfinite(w).mean() >= 0.9:
                bg = ndi.median_filter(np.nan_to_num(w, nan=np.nanmedian(w)), size=15)
                v = float(np.nanpercentile(bg - w, 99.9) / max(np.nanstd(bg), 1e-6))
        rows.append(v)
    t = pd.DataFrame(dict(key=list(keys), truth_value=rows))
    t["truth"] = np.select([t.truth_value >= VISIBLE, t.truth_value <= HIDDEN, t.truth_value.notna()],
                           ["clear", "cloudy", "mixed"], "")
    return t


# ------------------------------------------------------------------ scores
def scores(name: str, inv: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Each usable overpass with its thumbnail score, the decisions, and the truth."""
    inv = inv[inv.use].reset_index(drop=True)
    alone = gs.triage(inv, name, catalogue=False)            # the thumbnail test by itself
    shipped = gs.triage(inv, name)                            # catalogue cut first, as gl_stack runs it
    t = alone[["key", "date", "path", "roi_cover", "catalog_cc", "ids", "browse_texture", "browse_rel"]].copy()
    t["thumb_reject"] = t.browse_rel < gs.BROWSE_REL
    t["cat_reject"] = t.catalog_cc > gs.BROWSE_CC
    t["shipped_skip"] = shipped.skip.to_numpy()
    return t.merge(truth, on="key", how="left")


def stats_text(t: pd.DataFrame, site: str, truth_def: str) -> str:
    j = t[(t.truth != "") & t.truth.notna() & t.browse_rel.notna()]
    lines = [f"### {site}", "", f"{len(t)} usable overpasses; {len(j)} have both a thumbnail score and a "
             f"verdict.  Truth: {truth_def}", ""]
    r = j.browse_rel.corr(j.truth_value, method="spearman")
    lines += [f"Rank (Spearman) correlation of the thumbnail score with the truth measure: **{r:+.2f}** "
              "(+1 = the test orders the overpasses exactly as the truth does; 0 = no relation; "
              "negative = the wrong way round).", ""]
    lines += ["| truth | overpasses | median thumbnail score | rejected by the thumbnail test | "
              "rejected by the catalogue cut |", "|---|---:|---:|---:|---:|"]
    for c in ("clear", "mixed", "cloudy"):
        g = j[j.truth == c]
        if len(g):
            lines.append(f"| {c} | {len(g)} | {g.browse_rel.median():.2f} | {int(g.thumb_reject.sum())} "
                         f"({g.thumb_reject.mean():.0%}) | {int(g.cat_reject.sum())} ({g.cat_reject.mean():.0%}) |")
    lines += ["", f"Thumbnail score = browse texture / the most textured browse within {gs.BROWSE_DAYS} days "
              f"(a number from 0 to 1); the test rejects below {gs.BROWSE_REL:g}.  Catalogue cut = USGS "
              f"scene cloud cover above {gs.BROWSE_CC:.0f} %.", ""]
    if "usable" in t:
        u = t.usable.fillna(False).astype(bool)
        lines += [f"As shipped (catalogue cut, then the thumbnail test): skips {int(t.shipped_skip.sum())} of "
                  f"{len(t)}, of which {int((t.shipped_skip & u).sum())} would have been usable movie frames "
                  f"(≥ 75 % of the box judged clear; {int(u.sum())} in all).", ""]
    else:
        lines += [f"As shipped (catalogue cut, then the thumbnail test): skips {int(t.shipped_skip.sum())} of "
                  f"{len(t)}, of which {int((t.shipped_skip & (t.truth == 'clear')).sum())} show the ground "
                  f"plainly at the station ({int((t.truth == 'clear').sum())} in all).", ""]
    return "\n".join(lines)


def seam_text(tables: dict) -> str:
    """Does the dark seam between an overpass's scenes decide the outcome?  Score again without it."""
    lines = ["### Does the seam between scenes matter?", "",
             "Where an overpass's scenes meet, the JPEG fill is not exactly 0, so a dark seam crosses the "
             "box and adds texture of its own.  Scored again with each scene's fill edge trimmed before "
             "stitching (`gl_stack.browse_grey(..., trim=k)`, k browse pixels of ~256 m):", "",
             "| site | trim (browse px) | rank correlation | rejected: clear | mixed | cloudy |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, t in tables.items():
        for k in (0, 3, 6):
            with ProcessPoolExecutor(8) as ex:
                got = {key: tex for key, tex, _ in ex.map(gs.browse_texture,
                                                          [(r.key, r.ids, name, k) for r in t.itertuples()])}
            tex = t.key.map(got).to_numpy(float)
            d = pd.DatetimeIndex(pd.to_datetime(t.date, utc=True, format="ISO8601")).asi8 / 86400e9
            near = np.abs(d[:, None] - d[None, :]) <= gs.BROWSE_DAYS
            with np.errstate(invalid="ignore"):
                rel = pd.Series(tex / np.nanmax(np.where(near, tex[None, :], np.nan), 1), index=t.index)
            j = t.truth.isin(["clear", "mixed", "cloudy"]) & rel.notna()
            rho = rel[j].corr(t.truth_value[j], method="spearman")
            rej = [f"{(rel[j & (t.truth == c)] < gs.BROWSE_REL).mean():.0%}" for c in ("clear", "mixed", "cloudy")]
            lines.append(f"| {name} | {k} | {rho:+.2f} | {' | '.join(rej)} |")
    lines += ["", "Trim 0 is the test as shipped.  At the coast the seams barely matter.  At Summit, removing "
              "them makes the test worse: the seams were adding texture at random, and without them clear "
              "snow is rejected more often than cloud.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ figures
INK, INK2, RULE = "#191919", "#666666", "#d9d9d9"
NODATA_RGB = np.array([0xe6, 0xe6, 0xe6]) / 255     # light grey where a thumbnail has no data
COLOUR = {"clear": "#257de0", "mixed": "#9c9c9c", "cloudy": "#f47230"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8)


def stretch(a, lo=2, hi=98):
    a = np.where(np.isfinite(a), a, np.nan)
    if not np.isfinite(a).any():
        return a
    p, q = np.nanpercentile(a, [lo, hi])
    return np.clip((a - p) / max(q - p, 1e-6), 0, 1)


def score_figure(sites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (title, t, labels) in zip(axes, sites):
        j = t[(t.truth != "") & t.truth.notna() & t.browse_rel.notna()]
        ax.axvspan(0, gs.BROWSE_REL, color="#f2f2f2", zorder=0)
        ax.axvline(gs.BROWSE_REL, color=INK2, lw=1, ls="--", zorder=1)
        ax.text(gs.BROWSE_REL / 2, 2.62, "rejected", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.text((1 + gs.BROWSE_REL) / 2, 2.62, "kept", ha="center", va="bottom", fontsize=8, color=INK2)
        for y, c in enumerate(("cloudy", "mixed", "clear")):
            g = j[j.truth == c]
            if not len(g):
                continue
            ax.scatter(g.browse_rel, y + rng.uniform(-0.22, 0.22, len(g)), s=34, color=COLOUR[c],
                       edgecolor="white", linewidth=0.8, zorder=3)
            m = g.browse_rel.median()
            ax.plot([m, m], [y - 0.32, y + 0.32], color=INK, lw=2, zorder=4)
            ax.text(1.03, y, f"{int(g.thumb_reject.sum())} of {len(g)}\nrejected", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color=INK)
        r = j.browse_rel.corr(j.truth_value, method="spearman")
        ax.set_yticks([0, 1, 2], labels)
        ax.set_ylim(-0.6, 2.9)
        ax.set_xlim(0, 1.0)
        ax.set_title(f"{title}\nrank correlation of score with truth: {r:+.2f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel(f"thumbnail score: texture ÷ the most textured thumbnail within {gs.BROWSE_DAYS} days",
                      fontsize=8.5, color=INK2)
        _style(ax)
    fig.text(0.01, 0.01, "Each dot is one overpass; black bars are medians.  Coast truth: the 30 m "
             "texture classifier's share of the imaged box judged clear.  Inland truth: station contrast, "
             "how plainly the 30 m Summit Station mark shows\n(darkest 0.1 % of a 6 km window below its "
             "background, in units of the background's variation).  The thumbnail test alone is shown; "
             "the catalogue cloud-cover cut is not applied.", fontsize=7.5, color=INK2, va="bottom")
    plt.tight_layout(rect=(0, 0.07, 0.97, 1))
    f = OUT / "triage_scores.png"
    plt.savefig(f, dpi=110)
    plt.close(fig)
    return f


OUTCOMES = [("clear", False, "WORKS: clear, kept"),
            ("cloudy", True, "WORKS: cloudy, rejected"),
            ("clear", True, "FAILS: clear, rejected"),
            ("cloudy", False, "FAILS: cloudy, kept")]


def pick(t: pd.DataFrame, truth: str, reject: bool):
    g = t[(t.truth == truth) & (t.thumb_reject == reject) & t.browse_rel.notna()]
    if g.empty:
        return None
    full = g[g.roi_cover >= 0.9]
    g = full if len(full) else g
    # the plainest case of each outcome: clearest when the truth is clear, cloudiest when cloudy;
    # for a kept cloudy pass, the one the test rates highest
    if truth == "clear":
        return g.loc[g.truth_value.idxmax()]
    if reject:
        return g.loc[g.truth_value.idxmin()]
    return g.loc[g.browse_rel.idxmax()]


def example_figure(name: str, t: pd.DataFrame, site: str, truth_col_title: str, truth_panel, note: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi
    grey_cm = matplotlib.colormaps["gray"].copy()
    grey_cm.set_bad("#e6e6e6")
    fig, axes = plt.subplots(4, 4, figsize=(14, 14.2))
    empty = []
    for row, (truth, reject, label) in enumerate(OUTCOMES):
        r = pick(t, truth, reject)
        ax0 = axes[row, 0]
        ax0.set_ylabel(label, fontsize=10, color=INK, labelpad=10, fontweight="bold")
        if r is None:
            n = int(((t.truth == truth)).sum())
            ax0.set_xticks([]); ax0.set_yticks([])          # frameless, keeping the row label
            for s in ax0.spines.values():
                s.set_visible(False)
            for ax in axes[row, 1:]:
                ax.axis("off")
            empty.append((row, f"no such overpass\n(none of the {n} {truth} ones was "
                               f"{'rejected' if reject else 'kept'})"))
            continue
        rgb = gs.browse_rgb(r.ids, name)
        g = rgb.mean(-1)                                   # exactly what browse_texture measures
        shown = np.where(np.isfinite(rgb), rgb / 255, NODATA_RGB)
        ax0.imshow(shown, interpolation="nearest")
        ax0.set_title(f"thumbnail in colour, 256 m, as stored\n{r.key}, catalogue {r.catalog_cc:.0f} % cloud",
                      fontsize=8.5, color=INK)
        ax1 = axes[row, 1]
        ax1.imshow(np.ma.masked_invalid(stretch(g)), cmap=grey_cm, vmin=0, vmax=1, interpolation="nearest")
        m = ndi.binary_erosion(np.isfinite(g), iterations=gs.BROWSE_EDGE)
        if not m.all():
            ax1.contour(m.astype(float), levels=[0.5], colors=["#f2a600"], linewidths=1.0)
        ax1.set_title(f"the same in grey, stretched: what the test measures\nscore {r.browse_rel:.2f} -> "
                      f"{'REJECTED' if r.thumb_reject else 'kept'}", fontsize=8.5, color=INK)
        axes[row, 2].imshow(np.ma.masked_invalid(stretch(red_band(name, r.key))), cmap=grey_cm, vmin=0, vmax=1)
        axes[row, 2].set_title("red band, 30 m, stretched: what is there", fontsize=8.5, color=INK)
        truth_panel(axes[row, 3], r)
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(RULE)
    fig.suptitle(site, fontsize=12, color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.005, note + "\n\nThe colour thumbnail is shown as the JPEG stores it, unstretched.  "
             "Every grey image has its own 2-98 % stretch, so a featureless scene still shows its faint "
             "structure:\nthe scores, not the look, say how much texture there is.  The test measures the "
             "mean of the thumbnail's three colours.  Yellow line: the part it measures (1 km is left out\n"
             f"along missing data); light grey: no data.  Score = texture ÷ the most textured thumbnail within "
             f"{gs.BROWSE_DAYS} days; rejected below {gs.BROWSE_REL:g}.  Examples are the plainest case of "
             "each outcome.", fontsize=7.5, color=INK2, va="bottom")
    axes[0, 3].set_title(truth_col_title + "\n" + axes[0, 3].get_title(), fontsize=8.5, color=INK)
    plt.tight_layout(rect=(0, 0.085, 1, 0.975))
    for row, text in empty:                      # one label centred on the empty row, after layout
        a, b = axes[row, 1].get_position(), axes[row, 2].get_position()
        fig.text((a.x1 + b.x0) / 2, (a.y0 + a.y1) / 2, text, ha="center", va="center", fontsize=9, color=INK2)
    f = OUT / f"triage_examples_{name.lower()}.png"
    plt.savefig(f, dpi=90)
    plt.close(fig)
    return f


def figures():
    import matplotlib
    from matplotlib.colors import ListedColormap

    # coast
    inv_c = pd.read_csv(gs.inventory_file(COAST)).drop(columns=["skip", "skip_why", "browse_texture",
                                                                "browse_rel"], errors="ignore")
    tc = scores(COAST, inv_c, coast_truth())
    tc.to_csv(OUT / "scores_coast.csv", index=False)
    z = np.load(OUT / "coast_all" / COAST.lower() / "classify.npz")
    kidx = {k: i for i, k in enumerate(z["keys"])}
    verdict_cm = ListedColormap([COLOUR["clear"], COLOUR["cloudy"]])
    verdict_cm.set_bad("#e6e6e6")

    def coast_panel(ax, r):
        i = kidx[r.key]
        dep = z["departure"][i]
        v = np.where(np.isfinite(dep), (dep >= z["threshold"][i]).astype(float), np.nan)
        ax.imshow(np.ma.masked_invalid(v), cmap=verdict_cm, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"classifier, 240 m cells: blue clear, orange cloudy\n{r.truth_value:.0%} of the "
                     f"judged box clear", fontsize=8.5, color=INK)

    # inland
    inv_i = summit_inventory()
    ti = scores(INLAND, inv_i, inland_truth(inv_i[inv_i.use].key))
    ti.to_csv(OUT / "scores_inland.csv", index=False)
    missing = int(ti.truth_value.isna().sum())

    def inland_panel(ax, r):
        grey_cm = matplotlib.colormaps["gray"].copy()
        grey_cm.set_bad("#e6e6e6")
        ax.imshow(np.ma.masked_invalid(stretch(station_window(red_band(INLAND, r.key)))), cmap=grey_cm,
                  vmin=0, vmax=1)
        ax.set_title(f"6 km around Summit Station, 30 m\nstation contrast {r.truth_value:.1f} "
                     f"(visible >= {VISIBLE:g}, hidden <= {HIDDEN:g})", fontsize=8.5, color=INK)

    coast_def = (f"the 30 m texture classifier's share of the judged part of the box that is clear: "
                 f"clear >= {CLEAR:.0%}, cloudy <= {CLOUDY:.0%}, mixed between; passes with under "
                 f"{MIN_JUDGED:.0%} of the box judged get no verdict.")
    inland_def = (f"station contrast (see the script's ``inland_truth``): ground visible >= {VISIBLE:g}, "
                  f"hidden <= {HIDDEN:g}, ambiguous between.  It judges a 6 km window at the station, "
                  f"not the whole 24 km box.  {missing} overpasses had too little data at the station.")
    md = ["# Where the thumbnail test works and where it fails", "",
          "Made by `notebooks/gl_water_workflow/triage_examples.py`.", "",
          stats_text(tc, "Coastal glacier: Umiamako_demo, 2023-24 melt seasons", coast_def),
          stats_text(ti, "Interior snow: Summit, 2023 melt season", inland_def)]
    md.append(seam_text({COAST: tc, INLAND: ti}))
    (OUT / "stats.md").write_text("\n".join(md))
    print("\n".join(md))

    out = [score_figure([("Coastal glacier: Umiamako, 2023-24", tc,
                          ["cloudy\n(<= 25 % clear)", "mixed", "clear\n(>= 75 % clear)"]),
                         ("Interior snow: Summit, 2023", ti,
                          ["surface hidden\n(contrast <= 2)", "ambiguous", "ground visible\n(contrast >= 5)"])])]
    out.append(example_figure(
        COAST, tc, "Coastal glacier, Umiamako: the thumbnail test on rough, crevassed ice", "the truth:",
        coast_panel, "What fails here: thin cloud that veils the glacier but leaves the mountains showing.  The "
        "rock relief keeps the thumbnail\ntextured, so the overpass is kept; the cost is a wasted download, "
        "not a lost image.  No clear overpass was rejected."))
    out.append(example_figure(
        INLAND, ti, "Interior snow, Summit: the thumbnail test on featureless snow", "the truth:",
        inland_panel, "What fails here: clear snow has almost no texture at 256 m, and its JPEG posterises "
        "into flat blocks, so clear passes score low.\nA black speckled line across a thumbnail is the seam "
        "between the two scenes of one overpass (JPEG fill is not exactly 0): it, not\nthe snow, supplies "
        "the texture that keeps some passes.  With the seams removed the test does worse here, not better "
        "(stats.md)."))
    for f in out:
        print(f"wrote {f}")


if __name__ == "__main__":
    {"fetch": fetch, "figures": figures}[sys.argv[1]]()
