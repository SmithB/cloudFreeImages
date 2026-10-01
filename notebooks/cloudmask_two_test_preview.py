"""Preview of a two-test cloud mask for LC08 2019-10-24 over PIG.

A pixel is clear if, against at least one partner:
  1. structure matches — NCC of a 1 km band-pass over a 1 km window, and
  2. texture is not dimmed — the gain (slope of target on partner) of the
     120 m high-pass over a 240 m window, normalised to the scene's typical
     value, is within [g, 1/g] of 1.

The two thresholds are tuned jointly on the PIG labels plus the clear
2019-11-09 image as target (which should come out clear).  Compared with
the current NCC-only mask at its tuned threshold (0.65).

Run from notebooks/:  python cloudmask_two_test_preview.py
"""
import logging

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cloudFreeImages.cloudmask import (MaskParams, Motion, _px, _warp, cloud_mask,
                                       composite_velocity, fit_partner, highpass,
                                       read_image, CLEAR)
from cloudFreeImages.visual import load_polygons

logging.basicConfig(level=logging.WARNING)
M = "downloads/mosaics/"
img = {d: read_image(M + f"LC08_231-113_231-114_{d}_B4.tif", date=d)
       for d in ("20191024", "20191109", "20191227")}
vel = composite_velocity(img["20191024"])
speed = np.hypot(*vel)
res = img["20191024"].res
ny, nx = img["20191024"].shape
T = img["20191024"].transform
X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * T.a, T.f + (np.arange(ny) + .5) * T.e)
polys = load_polygons("results/marks.geojson", 3031)
pts = np.column_stack([X.ravel(), Y.ravel()])
in_p1 = MplPath(polys["p1"]).contains_points(pts).reshape(ny, nx)
in_p2 = MplPath(polys["p2"]).contains_points(pts).reshape(ny, nx)
fast = speed >= 1000
outside = ~in_p1 & ~in_p2
labels = {"clear-trunk": fast & outside, "clear-slow": ~fast & outside,
          "thin-cloud": in_p1 & fast, "thick-cloud": in_p1 & ~fast, "shadow": in_p2}
vrow = (-vel[1] / 365.25 / res).astype("float32")
vcol = (vel[0] / 365.25 / res).astype("float32")
box = ndi.uniform_filter


def stats(t, p, w):
    valid = np.isfinite(t) & np.isfinite(p)
    t0, p0 = np.where(valid, t, 0), np.where(valid, p, 0)
    n = np.maximum(box(valid.astype("float32"), w), 1e-6)
    mt, mp = box(t0, w) / n, box(p0, w) / n
    vt = np.maximum(box(t0 * t0, w) / n - mt ** 2, 0)
    vp = np.maximum(box(p0 * p0, w) / n - mp ** 2, 0)
    cov = box(t0 * p0, w) / n - mt * mp
    bad = n < 0.5
    return (np.where(bad, np.nan, vt), np.where(bad, np.nan, vp), np.where(bad, np.nan, cov))


def two_tests(target, partner):
    """(coarse NCC, symmetric normalised gain) of target against one partner."""
    t_hp, p_hp = highpass(target.data, 120 / res), highpass(partner.data, 120 / res)
    m, fit = fit_partner(t_hp, p_hp, Motion(vrow, vcol, (partner.date - target.date).days),
                         res, MaskParams(), partner.name)
    # 1. structure: 1 km band-pass, 1 km window
    t_bp = highpass(target.data, 1000 / res)
    p_bp = _warp(highpass(partner.data, 1000 / res), m)
    vt, vp, cov = stats(t_bp, p_bp, _px(1000, res, 3))
    ncc_c = cov / np.sqrt(np.maximum(vt * vp, 1e-12))
    # 2. texture: gain of the fine high-pass, 240 m window
    vt, vp, cov = stats(t_hp, _warp(p_hp, m), _px(240, res, 3))
    gain = cov / np.maximum(vp, 1e-6)
    ref = np.nanmedian(gain[ncc_c > 0.8])             # the scene's typical clear gain
    g = gain / ref
    g_sym = np.where(g > 0, np.minimum(g, 1 / np.maximum(g, 1e-6)), 0.0)
    g_sym = box(np.nan_to_num(g_sym), _px(240, res))   # light smoothing, as for NCC
    return ncc_c, np.where(np.isfinite(gain), g_sym, np.nan), fit


targets = {"20191024": ("20191109", "20191227"), "20191109": ("20191024", "20191227")}
maps = {t: [two_tests(img[t], img[p]) for p in ps] for t, ps in targets.items()}
for t, ms in maps.items():
    for (_, _, f) in ms:
        print(f"{t} vs {f.name[-14:-3]}: scale {f.scale:.2f} shift {f.shift_m}")


def classify(t, tc, gmin):
    passes = [(np.nan_to_num(nc) >= tc) & (np.nan_to_num(g) >= gmin) for nc, g, _ in maps[t]]
    valid = np.isfinite(img[t].data)
    return np.logical_or.reduce(passes) & valid, valid


rows = []
for tc in np.round(np.arange(0.30, 0.91, 0.05), 2):
    for gmin in np.round(np.arange(0.20, 0.81, 0.05), 2):
        clear24, _ = classify("20191024", tc, gmin)
        clear09, v09 = classify("20191109", tc, gmin)
        r = {"tc": tc, "gmin": gmin, **{k: clear24[m].mean() for k, m in labels.items()},
             "11-09 clear": clear09[v09].mean()}
        keep = np.mean([r["clear-trunk"], r["clear-slow"], r["11-09 clear"]])
        drop = 1 - np.mean([r["thin-cloud"], r["thick-cloud"], r["shadow"]])
        r["balanced"] = (keep + drop) / 2
        rows.append(r)
sweep = pd.DataFrame(rows)
best = sweep.loc[sweep.balanced.idxmax()]
tc, gmin = float(best.tc), float(best.gmin)
pd.set_option("display.width", 200)
print("\nbest thresholds:", f"coarse NCC >= {tc:.2f}, gain within [{gmin:.2f}, {1/gmin:.2f}]")
print(sweep.sort_values("balanced", ascending=False).head(8).round(3).to_string(index=False))

# the NCC-only mask at its tuned threshold, same partners, for comparison
old = cloud_mask(img["20191024"], [img["20191109"], img["20191227"]], velocity=vel,
                 params=MaskParams(min_contrast=0.0, ncc_clear=0.65))
old09 = cloud_mask(img["20191109"], [img["20191024"], img["20191227"]], velocity=vel,
                   params=MaskParams(min_contrast=0.0, ncc_clear=0.65))
new24, v24 = classify("20191024", tc, gmin)
new09, v09 = classify("20191109", tc, gmin)
cmp = pd.DataFrame({
    "NCC only (0.65)": {**{k: (old.classes[m] == CLEAR).mean() for k, m in labels.items()},
                        "11-09 clear": (old09.classes[v09] == CLEAR).mean(),
                        "10-24 overall": (old.classes[v24] == CLEAR).mean()},
    "two-test": {**{k: new24[m].mean() for k, m in labels.items()},
                 "11-09 clear": new09[v09].mean(), "10-24 overall": new24[v24].mean()},
})
print("\nshare called CLEAR")
print(cmp.round(3).to_string())

# ---------------------------------------------------------------- figure
ext = (X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0])
fig, ax = plt.subplots(2, 3, figsize=(18, 12))
lo, hi = np.nanpercentile(img["20191024"].data, [2, 98])
ax[0, 0].imshow(img["20191024"].data, extent=ext, cmap="gray", vmin=lo, vmax=hi)
ax[0, 0].set_title("LC08 2019-10-24 red (2–98% stretch)")
nc_best = np.fmax(*[np.nan_to_num(m[0], nan=-1) for m in maps["20191024"]])
g_best = np.fmax(*[np.nan_to_num(m[1], nan=0) for m in maps["20191024"]])
a1 = ax[0, 1].imshow(nc_best, extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
ax[0, 1].set_title("test 1: structure — 1 km NCC (best partner)")
fig.colorbar(a1, ax=ax[0, 1], shrink=.75)
a2 = ax[0, 2].imshow(g_best, extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
ax[0, 2].set_title("test 2: texture not dimmed — min(g, 1/g) (best partner)")
fig.colorbar(a2, ax=ax[0, 2], shrink=.75)


def overlay(a, clear, valid, title):
    a.imshow(img["20191024"].data if "10-24" in title else img["20191109"].data,
             extent=ext, cmap="gray", vmin=lo, vmax=hi)
    rgba = np.zeros(clear.shape + (4,), "float32")
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 1.0, 0.25, 0.1
    rgba[..., 3] = np.where(valid & ~clear, 0.5, 0.0)
    a.imshow(rgba, extent=ext, interpolation="nearest")
    a.set_title(f"{title}: {clear[valid].mean():.0%} clear (masked in red)")


overlay(ax[1, 0], old.classes == CLEAR, v24, "10-24, NCC only (0.65)")
overlay(ax[1, 1], new24, v24, f"10-24, two-test (NCC1km≥{tc:.2f}, gain≥{gmin:.2f})")
overlay(ax[1, 2], new09, v09, "11-09 (clear image), two-test")
for a in ax.ravel():
    for name, poly in polys.items():
        v = np.vstack([poly, poly[:1]])
        a.plot(v[:, 0], v[:, 1], "c-" if name == "p1" else "m-", lw=1.2)
    a.contour(X[0], Y[:, 0], speed, levels=[1000], colors="k", linewidths=.5)
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Two-test cloud mask preview — cyan P1 cloud, magenta P2 shadow, black 1000 m/yr")
plt.tight_layout()
plt.savefig("results/cloudmask_two_test_20191024.png", dpi=70)
sweep.to_csv("results/cloudmask_two_test_sweep.csv", index=False)
