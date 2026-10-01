"""Tune the cloud-mask thresholds over the Pine Island Glacier trunk.

Target: LC08 path 231, 2019-10-24 (the top-ranked overpass, with a marked
cloud bank P1 and shadow P2 in results/marks.geojson).  Partners: the same
path on 2019-11-09, 12-11 and 12-27.

Labels
    clear-trunk   speed >= 1000 m/yr, outside P1/P2
    clear-slow    speed <  1000 m/yr, outside P1/P2
    thin-cloud    P1 on the trunk (surface visibly shows through)
    thick-cloud   P1 off the trunk
    shadow        P2

Also: the same partners judging the clear 11-09 image, the Sentinel-2B
2019-10-24 image against its own partners, and a comparison of correlating
at the composite-fitted offset against ITS_LIVE's own pair offset.

Run from notebooks/:  python cloudmask_thresholds_pig.py
"""
import json
import logging
import time

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cloudFreeImages.cloudmask import (MaskParams, cloud_mask, composite_velocity,
                                       read_image, CLEAR, CLOUDY, UNDETERMINED)
from cloudFreeImages.visual import load_polygons

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
for noisy in ("botocore", "s3fs", "aiobotocore", "fsspec"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

M = "downloads/mosaics/"
L8 = {d: M + f"LC08_231-113_231-114_{d}_B4.tif" for d in ("20191024", "20191109", "20191227")}
L8["20191211"] = M + "LC08_231-114_20191211_B4.tif"
OUT = "results/"

img = {d: read_image(p, date=d) for d, p in L8.items()}
target = img["20191024"]
vel = composite_velocity(target)
speed = np.hypot(*vel)

# ---------------------------------------------------------------- labels
polys = load_polygons("results/marks.geojson", 3031)
ny, nx = target.shape
T = target.transform
X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * T.a, T.f + (np.arange(ny) + .5) * T.e)
pts = np.column_stack([X.ravel(), Y.ravel()])
in_p1 = MplPath(polys["p1"]).contains_points(pts).reshape(ny, nx)
in_p2 = MplPath(polys["p2"]).contains_points(pts).reshape(ny, nx)
fast = speed >= 1000
outside = ~in_p1 & ~in_p2
labels = {
    "clear-trunk": fast & outside,
    "clear-slow": ~fast & outside,
    "thin-cloud": in_p1 & fast,
    "thick-cloud": in_p1 & ~fast,
    "shadow": in_p2,
}

# ---------------------------------------------------------------- run
base = MaskParams(min_contrast=0.0)
t = time.time()
cm = cloud_mask(target, [img["20191109"], img["20191211"], img["20191227"]],
                velocity=vel, params=base, keep_per_partner=True)
print(f"\ncloud_mask on {ny}x{nx} with 3 partners: {time.time() - t:.1f} s")
for f in cm.fits:
    print(f"  {f.name:32s} dt {f.dt_days:+4.0f} d  scale {f.scale:.2f}  "
          f"shift ({f.shift_m[0]:+.0f}, {f.shift_m[1]:+.0f}) m  NCC {f.unfitted_ncc:.2f} -> {f.fit_ncc:.2f}")

# texture of the best partner, by label: where does min_contrast bite?
print("\npartner contrast (best partner) percentiles 5/25/50 by label")
for k, m in labels.items():
    v = cm.contrast[m & np.isfinite(cm.contrast)]
    print(f"  {k:12s} " + " ".join(f"{q:.4f}" for q in np.percentile(v, [5, 25, 50])))

# ---------------------------------------------------------------- sweep
rows = []
for thr in np.round(np.arange(0.20, 0.91, 0.05), 2):
    c = cm.reclassify(ncc_clear=thr)
    r = {"ncc_clear": thr}
    for k, m in labels.items():
        r[k] = float((c.classes[m] == CLEAR).mean())
    rows.append(r)
sweep = pd.DataFrame(rows).set_index("ncc_clear")
print("\nshare of each label called CLEAR, by threshold")
print(sweep.round(3).to_string())

# Two operating points:
#   surface-visible: keep thin cloud through which the surface correlates;
#                    separate clear-slow / thin-cloud from thick-cloud / shadow
#   strict:          also mask thin cloud; separate clear-trunk from thin-cloud
def balanced(clear_keys, cloud_keys):
    keep = sweep[clear_keys].mean(axis=1)
    drop = 1 - sweep[cloud_keys].mean(axis=1)
    return ((keep + drop) / 2)

bal_vis = balanced(["clear-trunk", "clear-slow", "thin-cloud"], ["thick-cloud", "shadow"])
bal_strict = balanced(["clear-trunk"], ["thin-cloud"])
thr_vis, thr_strict = float(bal_vis.idxmax()), float(bal_strict.idxmax())
print(f"\nsurface-visible threshold {thr_vis:.2f} (balanced accuracy {bal_vis.max():.3f})")
print(f"strict threshold          {thr_strict:.2f} (balanced accuracy {bal_strict.max():.3f})")

# ---------------------------------------------------------------- texture gate
# Where the partner has too little texture to judge, call it UNDETERMINED
# instead.  How much does that clean up clear-slow, and what does it cost?
print("\nshares clear / cloudy / undetermined at the surface-visible threshold, by min_contrast")
for mc in (0.0, 0.002, 0.004, 0.006, 0.008, 0.012):
    c = cm.reclassify(ncc_clear=thr_vis, min_contrast=mc)
    parts = []
    for k, m in labels.items():
        cl = c.classes[m]
        parts.append(f"{k} {(cl == CLEAR).mean():.2f}/{(cl == CLOUDY).mean():.2f}/{(cl == UNDETERMINED).mean():.2f}")
    print(f"  min_contrast {mc:.3f}: " + "  ".join(parts))

# Window size: the same run with a 480 m window.
cm480 = cloud_mask(target, [img["20191109"], img["20191211"], img["20191227"]],
                   velocity=vel, params=MaskParams(min_contrast=0.0, window_m=480.0,
                                                   smooth_m=480.0), keep_per_partner=True)
rows = []
for thr in np.round(np.arange(0.20, 0.91, 0.05), 2):
    c = cm480.reclassify(ncc_clear=thr)
    rows.append({"ncc_clear": thr, **{k: float((c.classes[m] == CLEAR).mean()) for k, m in labels.items()}})
sweep480 = pd.DataFrame(rows).set_index("ncc_clear")
print("\n480 m window: share called CLEAR, by threshold")
print(sweep480.round(3).to_string())

# ---------------------------------------------------------------- clear target
t2 = time.time()
cm_clear = cloud_mask(img["20191109"], [target, img["20191211"], img["20191227"]],
                      velocity=vel, params=MaskParams(min_contrast=0.0, ncc_clear=thr_vis))
fr = cm_clear.fractions()
fast_frac = lambda c, sel: float((c.classes[sel] == CLEAR).mean())
print(f"  clear target: trunk {fast_frac(cm_clear, fast):.1%} clear, slow ice {fast_frac(cm_clear, ~fast):.1%} clear")
print(f"\nclear target 2019-11-09 at {thr_vis:.2f}: {fr}  ({time.time() - t2:.0f} s)")
fr_s = cm_clear.reclassify(ncc_clear=thr_strict).fractions()
print(f"clear target 2019-11-09 at {thr_strict:.2f}: {fr_s}")

# ---------------------------------------------------------------- pair offsets
# ITS_LIVE's own measured displacement for 10-24 x 11-09, both rows, as the
# motion instead of the fitted composite.
import h5py
import s3fs
import xarray as xr
from scipy import ndimage as ndi
from cloudFreeImages import ROI, find_cubes, Cube
from cloudFreeImages.cloudmask import highpass, local_ncc, Motion, _warp, _px

BBOX = (-1_608_886 - 1e4, -286_925 - 1e4, -1_569_486 + 1e4, -251_379 + 1e4)
ps = pd.concat([Cube.open(r).pairs for r in find_cubes(ROI(bbox=BBOX, crs=3031))])
sel = ps[ps.scene_1.str.contains("231113_20191024|231114_20191024", regex=True)
         & ps.scene_2.str.contains("_20191109_")].drop_duplicates("granule")
fs = s3fs.S3FileSystem(anon=True)
pvx = np.full((ny, nx), np.nan, "float32"); pvy = pvx.copy()
for u in sel.granule_url:
    with fs.open("its-live-data/" + u.split(".amazonaws.com/")[1], "rb") as f:
        h = h5py.File(f, "r")
        gx, gy = h["x"][:], h["y"][:]
        a = {}
        for v in ("vx", "vy"):
            d = h[v][...].squeeze().astype("float32")
            d[d == h[v].attrs["_FillValue"]] = np.nan
            a[v] = d
        im = h["interp_mask"][...].squeeze()
        for v in a:
            a[v][im == 1] = np.nan
    da = xr.Dataset({k: (("y", "x"), a[k]) for k in a}, coords={"x": gx, "y": gy})
    g = da.interp(x=xr.DataArray(X[0], dims="x"), y=xr.DataArray(Y[:, 0], dims="y"), method="nearest")
    gap = ~np.isfinite(pvx)
    pvx[gap] = g.vx.values[gap]; pvy[gap] = g.vy.values[gap]
have_pair = np.isfinite(pvx)
res = target.res
win = _px(240, res, 3)
t_hp = highpass(target.data, 120 / res)
p_hp = highpass(img["20191109"].data, 120 / res)
dt = 16.0
pair_motion = Motion((-np.nan_to_num(pvy) / 365.25 / res).astype("float32"),
                     (np.nan_to_num(pvx) / 365.25 / res).astype("float32"), dt)
ncc_pair = local_ncc(t_hp, _warp(p_hp, pair_motion), win)
f0 = cm.fits[0]
fit_motion = Motion((-vel[1] / 365.25 / res).astype("float32"),
                    (vel[0] / 365.25 / res).astype("float32"), f0.dt_days, f0.scale,
                    (f0.shift_m[0] / res, f0.shift_m[1] / res))
ncc_fit = local_ncc(t_hp, _warp(p_hp, fit_motion), win)
print("\n10-24 x 11-09: median NCC at the ITS_LIVE pair offset vs the fitted composite offset"
      " (pixels where the pair has a value)")
for k, m in labels.items():
    mm = m & have_pair
    print(f"  {k:12s} pair has value {mm.sum() / max(m.sum(), 1):4.0%}   "
          f"pair-offset {np.nanmedian(ncc_pair[mm]):.2f}   fitted-composite {np.nanmedian(ncc_fit[mm]):.2f}")

# ---------------------------------------------------------------- Sentinel-2
# Only the mosaics written on the same grid (same tile set) can be compared
# directly; 11-23 and 09-14 came out at a slightly different pixel size.
S2 = {"20191024": "S2B_13CES_14CMB_14CMC_20191024_B04.tif",
      "20191103": "S2B_13CES_14CMB_14CMC_20191103_B04.tif",
      "20191223": "S2B_13CES_14CMB_14CMC_20191223_B04.tif"}
s2 = {d: read_image(M + p, date=d) for d, p in S2.items()}
t3 = time.time()
cm_s2 = cloud_mask(s2["20191024"], [s2["20191103"], s2["20191223"]],
                   params=MaskParams(min_contrast=0.0, ncc_clear=thr_vis), keep_per_partner=True)
print(f"\nSentinel-2 10-24 ({s2['20191024'].shape}, 2 partners): {time.time() - t3:.0f} s")
for f in cm_s2.fits:
    print(f"  {f.name:40s} dt {f.dt_days:+4.0f} d  scale {f.scale:.2f}  NCC {f.unfitted_ncc:.2f} -> {f.fit_ncc:.2f}")
sT = cm_s2.transform
sy, sx = cm_s2.classes.shape
SX, SY = np.meshgrid(sT.c + (np.arange(sx) + .5) * sT.a, sT.f + (np.arange(sy) + .5) * sT.e)
spts = np.column_stack([SX.ravel(), SY.ravel()])
s_p1 = MplPath(polys["p1"]).contains_points(spts).reshape(sy, sx)
s_p2 = MplPath(polys["p2"]).contains_points(spts).reshape(sy, sx)
print("  S2 share called CLEAR (surface-visible / strict), by region — note the"
      " polygons were drawn on the Landsat scene 45 min earlier")
for name, m in (("inside P1", s_p1), ("inside P2", s_p2), ("outside", ~s_p1 & ~s_p2)):
    m = m & (cm_s2.classes != 0)
    a1 = (cm_s2.classes[m] == CLEAR).mean()
    a2 = (cm_s2.reclassify(ncc_clear=thr_strict).classes[m] == CLEAR).mean()
    print(f"    {name:10s} {a1:.1%} / {a2:.1%}  (n={m.sum()})")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 3, figsize=(17, 11))
ext = (X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0])
lo, hi = np.nanpercentile(target.data, [2, 98])
ax[0, 0].imshow(target.data, extent=ext, cmap="gray", vmin=lo, vmax=hi)
ax[0, 0].set_title("LC08 2019-10-24 red")
im = ax[0, 1].imshow(cm.ncc, extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
ax[0, 1].set_title("best-partner NCC (3 partners, fitted)")
fig.colorbar(im, ax=ax[0, 1], shrink=.8)
cmap = matplotlib.colors.ListedColormap(["white", "#2c7fb8", "#d95f0e", "#bdbdbd"])
for a_, thr, name in ((ax[0, 2], thr_vis, "surface-visible"), (ax[1, 0], thr_strict, "strict")):
    a_.imshow(cm.reclassify(ncc_clear=thr).classes, extent=ext, cmap=cmap, vmin=0, vmax=3,
              interpolation="nearest")
    a_.set_title(f"{name}: NCC >= {thr:.2f}  (blue clear, orange cloudy)")
ax[1, 1].imshow(np.where(have_pair, ncc_pair, np.nan), extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
ax[1, 1].set_title("10-24 x 11-09: NCC at ITS_LIVE's own pair offset")
ax[1, 2].imshow(np.where(have_pair, ncc_fit, np.nan), extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
ax[1, 2].set_title("10-24 x 11-09: NCC at fitted composite offset")
for a_ in ax.ravel():
    for name, poly in polys.items():
        v = np.vstack([poly, poly[:1]])
        a_.plot(v[:, 0], v[:, 1], "c-" if name == "p1" else "m-", lw=1.2)
    a_.contour(X[0], Y[:, 0], speed, levels=[1000], colors="k", linewidths=.5)
    a_.set_xticks([]); a_.set_yticks([])
plt.tight_layout()
plt.savefig(OUT + "cloudmask_pig_tuning.png", dpi=75)

json.dump({"surface_visible": thr_vis, "strict": thr_strict,
           "fits": [f.__dict__ for f in cm.fits],
           "sweep": sweep.reset_index().to_dict(orient="list")},
          open(OUT + "cloudmask_pig_tuning.json", "w"), indent=1, default=float)
