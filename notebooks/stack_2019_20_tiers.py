"""Tier the 2019-20 PIG stack and mask the second tier.

Inputs: the red-band mosaics fetched by stack_2019_20_download.py.
Every image is brought onto the LC08 path-231 grid (Sentinel-2 area-averaged
from 10 m to 30 m), its texture spectrum computed and advected to mid-season
with the ITS_LIVE composite, and the stack tiered by
:func:`cloudFreeImages.spectral.assign_tiers`.

The departure threshold is chosen on the user's ground truth:
    LC08 p231 2019-10-24  P1 cloud / P2 shadow polygons; the rest mostly clear
    LC08 p231 2019-11-09  clear (a small shadow in the lower-left corner)
    LC08 p231 2019-12-27  thin cloud and shadow throughout: not tier 1

Run from notebooks/:  python stack_2019_20_tiers.py
"""
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from matplotlib.path import Path as MplPath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from cloudFreeImages.cloudmask import CLEAR, CLOUDY, NODATA, UNDETERMINED, composite_velocity, read_image
from cloudFreeImages.spectral import SpectralParams, SpectralStack, align_to, assign_tiers
from cloudFreeImages.visual import load_polygons

logging.basicConfig(level=logging.WARNING)
OUT = Path("results/stack_2019_20"); OUT.mkdir(parents=True, exist_ok=True)
inv = pd.read_csv("results/stack_2019_20_inventory.csv", parse_dates=["date"])


def good(f):
    if not isinstance(f, str) or f.startswith("FAILED") or not Path(f).exists():
        return False
    try:
        with rasterio.open(f) as src:
            src.read(1, window=((0, 8), (0, 8)))
        return True
    except Exception:
        return False


# Landsat mosaics fetched earlier for the same ROI stand in for any the
# stack download could not get.
cached = {}
for f in Path("downloads/mosaics").glob("LC08_*_B4.tif"):
    parts = f.stem.split("_")                       # LC08_231-113_231-114_20191024_B4
    date, path = parts[-2], int(parts[1].split("-")[0])
    cached[f"LC08 {date[:4]}-{date[4:6]}-{date[6:]} p{path:03d}"] = str(f)
inv["file"] = [f if good(f) else cached.get(k, f) for k, f in zip(inv.key, inv.file)]
inv = inv[inv.use & inv.file.map(good)].reset_index(drop=True)
print(f"{len(inv)} overpasses with imagery ({inv.sensor.value_counts().to_dict()})")

REF_FILE = next(f for f in inv.file if "LC08_231-113_231-114_20191024" in f)
ref_img = read_image(REF_FILE, date="2019-10-24")
t = time.time()
images = []
for r in inv.itertuples():
    im = read_image(r.file, date=r.date.tz_localize(None) if r.date.tzinfo else r.date, name=r.key)
    images.append(align_to(im, ref_img))
print(f"read + aligned {len(images)} images in {time.time() - t:.0f} s")

import pickle
CACHE = OUT / f"stack_{len(images)}.pkl"
if CACHE.exists():
    stack, pairwise = pickle.load(open(CACHE, "rb"))
    print(f"loaded cached texture stack {CACHE}")
else:
    vel = composite_velocity(ref_img)
    t = time.time()
    stack = SpectralStack.from_images(images, velocity=vel)
    print(f"texture spectra for {len(images)} images in {time.time() - t:.0f} s; epoch {stack.epoch:%Y-%m-%d}")
    t = time.time()
    pairwise = stack.pairwise()
    print(f"pairwise agreement in {time.time() - t:.0f} s")
    pickle.dump((stack, pairwise), open(CACHE, "wb"))

# ---------------------------------------------------------------- labels (image frame, full res)
ny, nx = ref_img.shape
T = ref_img.transform
X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * T.a, T.f + (np.arange(ny) + .5) * T.e)
polys = load_polygons("results/marks.geojson", 3031)
pts = np.column_stack([X.ravel(), Y.ravel()])
in_p1 = MplPath(polys["p1"]).contains_points(pts).reshape(ny, nx)
in_p2 = MplPath(polys["p2"]).contains_points(pts).reshape(ny, nx)
idx = {k: i for i, k in enumerate(inv.key)}
k1024, k1109, k1227 = "LC08 2019-10-24 p231", "LC08 2019-11-09 p231", "LC08 2019-12-27 p231"
# 11-09's small shadow is in the lower-left corner: leave the lower-left 15% out of its check
ll = (Y < Y.min() + 0.15 * (Y.max() - Y.min())) & (X < X.min() + 0.15 * (X.max() - X.min()))

rows = []
results = {}
for thr in (0.15, 0.18, 0.2, 0.22, 0.25, 0.3):
    tiers = assign_tiers(stack, SpectralParams(max_departure=thr), pairwise=pairwise)
    results[thr] = tiers
    c24 = tiers.classes_for(idx[k1024])
    c09 = tiers.classes_for(idx[k1109])
    tb = tiers.table
    judged = lambda c, m: m & np.isin(c, (CLEAR, CLOUDY))
    r = {"max_departure": thr, "n_tier1": int((tb.tier == 1).sum()),
         "n_tier2": int((tb.tier == 2).sum()),
         "10-24 P1 cloudy": (c24[judged(c24, in_p1)] == CLOUDY).mean(),
         "10-24 P2 cloudy": (c24[judged(c24, in_p2)] == CLOUDY).mean(),
         "10-24 outside clear": (c24[judged(c24, ~in_p1 & ~in_p2)] == CLEAR).mean(),
         "11-09 clear (excl. corner)": (c09[judged(c09, ~ll)] == CLEAR).mean(),
         "11-09 tier": int(tb.loc[k1109, "tier"]), "12-27 tier": int(tb.loc[k1227, "tier"]),
         "12-27 clean share": tb.loc[k1227, "clean_share"]}
    r["score"] = np.mean([r["10-24 P1 cloudy"], r["10-24 P2 cloudy"], r["10-24 outside clear"],
                          r["11-09 clear (excl. corner)"]]) - 0.25 * (r["12-27 tier"] == 1)
    rows.append(r)
sweep = pd.DataFrame(rows).set_index("max_departure")
pd.set_option("display.width", 220)
print("\nthreshold sweep against the ground truth")
print(sweep.round(3).to_string())
best = float(sweep.score.idxmax())
tiers = results[best]
print(f"\nchosen max_departure = {best}")

tb = tiers.table.join(inv.set_index("key")[["sensor", "catalog_cc", "sun_el", "roi_cover"]])
tb.to_csv(OUT / "tiers.csv")
print(f"\ntier counts: {tb.tier.value_counts().sort_index().to_dict()}")
print("\ntier 1 (reference):")
print(tb[tb.tier == 1][["sensor", "clean_share", "agreement", "seed", "clear", "undetermined", "cover", "catalog_cc"]]
      .round(3).to_string())
print("\ntier 2 (masked):")
print(tb[tb.tier == 2][["sensor", "clean_share", "agreement", "clear", "cloudy", "undetermined", "cover", "catalog_cc"]]
      .round(3).to_string())
for k in (k1024, k1109, k1227):
    print(f"  {k}: tier {tb.loc[k, 'tier']}, clean share {tb.loc[k, 'clean_share']:.2f}, catalog cc {tb.loc[k, 'catalog_cc']:.1f}%")

# masks for tiers 1 and 2
for i, k in enumerate(inv.key):
    if tb.loc[k, "tier"] <= 2:
        tiers.write_mask(i, OUT / f"mask_{k.replace(' ', '_')}.tif", images[i])

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(13, 4.5))
colors = {1: "#1a9850", 2: "#fdae61", 3: "#d73027"}
for s, marker in (("LC08", "o"), ("S2B", "s")):
    sub = tb[tb.sensor == s]
    ax.scatter(sub.date, sub.clean_share, c=sub.tier.map(colors), marker=marker, s=45,
               edgecolor="k", linewidth=.4, label=s)
ax.axhline(0.9, color="k", ls="--", lw=.7); ax.axhline(0.3, color="k", ls=":", lw=.7)
for k in (k1024, k1109, k1227):
    ax.annotate(k[5:15], (tb.loc[k, "date"], tb.loc[k, "clean_share"]), fontsize=7,
                xytext=(4, 6), textcoords="offset points")
ax.set_ylabel("clean share of judged pixels"); ax.set_ylim(-0.02, 1.02)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
ax.set_title(f"2019-20 PIG stack: tier 1 green, tier 2 orange, tier 3 red (max_departure {best})")
ax.legend(); plt.tight_layout(); plt.savefig(OUT / "timeline.png", dpi=80)

# catalog cloud cover vs our clean share
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(tb.catalog_cc, tb.clean_share, c=tb.tier.map(colors), s=25, edgecolor="k", linewidth=.3)
ax.set_xlabel("catalog cloud cover (%)"); ax.set_ylabel("clean share (texture test)")
plt.tight_layout(); plt.savefig(OUT / "catalog_cc_vs_clean.png", dpi=80)

ext = (X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0])


def panel(a, i, title):
    d = images[i].data
    lo, hi = np.nanpercentile(d, [2, 98])
    a.imshow(d[::2, ::2], extent=ext, cmap="gray", vmin=lo, vmax=hi)
    c = tiers.classes_for(i)[::2, ::2]
    rgba = np.zeros(c.shape + (4,), "float32")
    rgba[c == CLOUDY] = (1, .2, .1, .5)
    rgba[c == UNDETERMINED] = (.3, .5, 1, .35)
    rgba[~np.isfinite(d[::2, ::2])] = 0
    a.imshow(rgba, extent=ext, interpolation="nearest")
    a.set_title(title, fontsize=8); a.set_xticks([]); a.set_yticks([])


for tier_no in (1, 2):
    keys = list(tb[tb.tier == tier_no].sort_values("date").index)
    if not keys:
        continue
    ncol = 6
    nrow = -(-len(keys) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3.1 * nrow))
    axs = np.atleast_1d(axs).ravel()
    for a, k in zip(axs, keys):
        panel(a, idx[k], f"{k}\nclean {tb.loc[k, 'clean_share']:.0%}  cc {tb.loc[k, 'catalog_cc']:.0f}%")
    for a in axs[len(keys):]:
        a.axis("off")
    fig.suptitle(f"Tier {tier_no} — red: cloudy, blue: undetermined", y=1.0)
    plt.tight_layout(); plt.savefig(OUT / f"tier{tier_no}.png", dpi=60)
print("figures and masks in", OUT)
