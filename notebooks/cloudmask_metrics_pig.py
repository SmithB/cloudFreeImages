"""Which local metric separates cloud from clear best over PIG?

NCC of high-passed imagery ignores gain and offset, and thin cloud acts
mostly as a gain loss (the surface texture is attenuated) plus an offset
(it adds brightness).  Compare NCC with metrics that keep that information,
on the labels used in cloudmask_thresholds_pig.py, for the target
LC08 2019-10-24 against its best partner, 2019-11-09 (fitted motion).

Scores are ROC AUCs (probability a random clear pixel scores "clearer"
than a random cloudy one; 0.5 = no skill), so no threshold is involved.

Run from notebooks/:  python cloudmask_metrics_pig.py
"""
import logging

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import ndimage as ndi
from scipy.stats import rankdata

from cloudFreeImages.cloudmask import (MaskParams, Motion, _px, _warp, composite_velocity,
                                       fit_partner, highpass, read_image)
from cloudFreeImages.visual import load_polygons

logging.basicConfig(level=logging.WARNING)

M = "downloads/mosaics/"
target = read_image(M + "LC08_231-113_231-114_20191024_B4.tif", date="20191024")
partners = {
    "11-09 (+16 d)": read_image(M + "LC08_231-113_231-114_20191109_B4.tif", date="20191109"),
    "12-27 (+64 d)": read_image(M + "LC08_231-113_231-114_20191227_B4.tif", date="20191227"),
}
vel = composite_velocity(target)
speed = np.hypot(*vel)
res = target.res
ny, nx = target.shape
T = target.transform
X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * T.a, T.f + (np.arange(ny) + .5) * T.e)
polys = load_polygons("results/marks.geojson", 3031)
pts = np.column_stack([X.ravel(), Y.ravel()])
in_p1 = MplPath(polys["p1"]).contains_points(pts).reshape(ny, nx)
in_p2 = MplPath(polys["p2"]).contains_points(pts).reshape(ny, nx)
fast = speed >= 1000
outside = ~in_p1 & ~in_p2
labels = {"clear-trunk": fast & outside, "clear-slow": ~fast & outside,
          "thin-cloud": in_p1 & fast, "thick-cloud": in_p1 & ~fast, "shadow": in_p2}
TESTS = {
    # name: (clear labels, cloud labels)
    "strict (clear-trunk vs thin-cloud)": (["clear-trunk"], ["thin-cloud"]),
    "all clear vs all cloud": (["clear-trunk", "clear-slow"], ["thin-cloud", "thick-cloud", "shadow"]),
    "slow ice (clear-slow vs thick+shadow)": (["clear-slow"], ["thick-cloud", "shadow"]),
}


def auc(clear_vals, cloud_vals):
    clear_vals = clear_vals[np.isfinite(clear_vals)]
    cloud_vals = cloud_vals[np.isfinite(cloud_vals)]
    rng = np.random.default_rng(0)
    if len(clear_vals) > 200_000:
        clear_vals = rng.choice(clear_vals, 200_000, replace=False)
    if len(cloud_vals) > 200_000:
        cloud_vals = rng.choice(cloud_vals, 200_000, replace=False)
    r = rankdata(np.concatenate([clear_vals, cloud_vals]))
    n1 = len(clear_vals)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(cloud_vals))


def box(a, w):
    return ndi.uniform_filter(a, w)


def local_stats(t, p, w):
    """Means, stds and covariance of two co-registered arrays over a window."""
    valid = np.isfinite(t) & np.isfinite(p)
    t0, p0 = np.where(valid, t, 0), np.where(valid, p, 0)
    n = np.maximum(box(valid.astype("float32"), w), 1e-6)
    mt, mp = box(t0, w) / n, box(p0, w) / n
    vt = box(t0 * t0, w) / n - mt ** 2
    vp = box(p0 * p0, w) / n - mp ** 2
    cov = box(t0 * p0, w) / n - mt * mp
    bad = n < 0.5
    out = [np.where(bad, np.nan, x) for x in (mt, mp, np.sqrt(np.maximum(vt, 0)),
                                              np.sqrt(np.maximum(vp, 0)), cov)]
    return out


def rel(a, ref_mask):
    """Normalise a ratio by its typical value where the scene looks clear."""
    return a / np.nanmedian(a[ref_mask & np.isfinite(a)])


rows = []
for pname, partner in partners.items():
    t_hp = highpass(target.data, 120 / res)
    p_hp = highpass(partner.data, 120 / res)
    motion, fit = fit_partner(t_hp, p_hp, Motion((-vel[1] / 365.25 / res).astype("float32"),
                                                 (vel[0] / 365.25 / res).astype("float32"),
                                                 (partner.date - target.date).days),
                              res, MaskParams(), partner.name)
    pw_hp = _warp(p_hp, motion)
    pw_raw = _warp(partner.data, motion)
    # a gentler band-pass keeps the kilometre-scale structure cloud has
    t_bp = highpass(target.data, 1000 / res)
    pw_bp = _warp(highpass(partner.data, 1000 / res), motion)

    for w_m in (240, 480):
        w = _px(w_m, res, 3)
        mt_hp, mp_hp, st, sp, cov = local_stats(t_hp, pw_hp, w)
        ncc = cov / np.maximum(st * sp, 1e-6)
        gain = cov / np.maximum(sp ** 2, 1e-6)                  # slope of target on partner
        mt_raw, mp_raw, *_ = local_stats(target.data, pw_raw, w)
        relcon = (st / mt_raw) / np.maximum(sp / mp_raw, 1e-9)   # texture per brightness
        bright = mt_raw / mp_raw                                 # brightness ratio
        _, _, sbt, sbp, covb = local_stats(t_bp, pw_bp, _px(1000, res, 3))
        ncc_coarse = covb / np.maximum(sbt * sbp, 1e-6)

        ref = (ncc > 0.8) & fast                                   # "looks clear" for normalising
        g = rel(gain, ref)
        rc = rel(relcon, ref)
        b = rel(bright, ref)
        metrics = {
            "NCC (high-pass)": ncc,
            "gain (norm.)": -np.abs(np.log(np.clip(g, 1e-3, None))),      # best at 1
            "rel. contrast ratio (norm.)": -np.abs(np.log(np.clip(rc, 1e-3, None))),
            "brightness ratio (norm.)": -np.abs(np.log(np.clip(b, 1e-3, None))),
            "NCC coarse (1 km band)": ncc_coarse,
            "NCC x min(gain,1/gain)": ncc * np.minimum(g, 1 / np.maximum(g, 1e-6)),
            "NCC x min(rc,1/rc)": ncc * np.minimum(rc, 1 / np.maximum(rc, 1e-6)),
            "NCC x min(rc,1/rc) x NCC coarse+": ncc * np.minimum(rc, 1 / np.maximum(rc, 1e-6))
                                              * np.clip(ncc_coarse, 0, 1),
        }
        for mname, v in metrics.items():
            r = {"partner": pname, "window": w_m, "metric": mname}
            for tname, (cl, cd) in TESTS.items():
                cm = np.zeros_like(fast); cdm = np.zeros_like(fast)
                for k in cl: cm |= labels[k]
                for k in cd: cdm |= labels[k]
                r[tname] = auc(v[cm], v[cdm])
            rows.append(r)
        if w_m == 240:
            print(f"\n{pname}: fit scale {fit.scale:.2f}; medians of the normalised ratios by label")
            for k, m in labels.items():
                print(f"  {k:12s} gain {np.nanmedian(g[m]):.2f}  rel.contrast {np.nanmedian(rc[m]):.2f}  "
                      f"brightness {np.nanmedian(b[m]):.2f}  NCC {np.nanmedian(ncc[m]):.2f}  "
                      f"NCC coarse {np.nanmedian(ncc_coarse[m]):.2f}")

df = pd.DataFrame(rows).set_index(["partner", "window", "metric"])
pd.set_option("display.width", 200)
print("\nROC AUC (1 = perfect, 0.5 = no skill)")
print(df.round(3).to_string())
df.to_csv("results/cloudmask_metrics_pig.csv")
