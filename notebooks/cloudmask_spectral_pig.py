"""Does the long/short-wavelength texture ratio discriminate cloud?

Hypothesis (user's): cloud adds texture at long wavelengths and removes it
at short wavelengths, so the ratio of the two rises under cloud.  It is a
single-image measure — no partner, no motion correction.

Texture in three difference-of-Gaussian bands, as local contrast (std of the
band over a 1 km window, divided by local brightness):
    short   ~ 30-120 m     (sigma 15 -> 60 m)
    mid     ~ 120-500 m    (sigma 60 -> 240 m)
    long    ~ 0.5-2 km     (sigma 240 -> 1000 m)

Scored with ROC AUC on the PIG labels of LC08 2019-10-24, both as a
single-image measure and relative to the clear 2019-11-09 image at the same
place (a 1 km window needs no precise motion correction).

Run from notebooks/:  python cloudmask_spectral_pig.py
"""
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import ndimage as ndi
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cloudFreeImages.cloudmask import composite_velocity, read_image
from cloudFreeImages.visual import load_polygons

M = "downloads/mosaics/"
dates = ("20191024", "20191109", "20191227")
img = {d: read_image(M + f"LC08_231-113_231-114_{d}_B4.tif", date=d) for d in dates}
t0 = img["20191024"]
res = t0.res
ny, nx = t0.shape
T = t0.transform
X, Y = np.meshgrid(T.c + (np.arange(nx) + .5) * T.a, T.f + (np.arange(ny) + .5) * T.e)
speed = np.hypot(*composite_velocity(t0))
polys = load_polygons("results/marks.geojson", 3031)
pts = np.column_stack([X.ravel(), Y.ravel()])
in_p1 = MplPath(polys["p1"]).contains_points(pts).reshape(ny, nx)
in_p2 = MplPath(polys["p2"]).contains_points(pts).reshape(ny, nx)
fast = speed >= 1000
outside = ~in_p1 & ~in_p2
labels = {"clear-trunk": fast & outside, "clear-slow": ~fast & outside,
          "thin-cloud": in_p1 & fast, "thick-cloud": in_p1 & ~fast, "shadow": in_p2}
TESTS = {"strict (clear-trunk vs thin-cloud)": (["clear-trunk"], ["thin-cloud"]),
         "all clear vs all cloud": (["clear-trunk", "clear-slow"], ["thin-cloud", "thick-cloud", "shadow"]),
         "slow ice (clear-slow vs thick+shadow)": (["clear-slow"], ["thick-cloud", "shadow"])}
W = int(round(1000 / res))


def g(a, sigma_m):
    return ndi.gaussian_filter(a, sigma_m / res) if sigma_m > 0 else a


def bands(im):
    a = np.nan_to_num(im.data, nan=np.nanmean(im.data)).astype("float32")
    s15, s60, s240, s1000 = g(a, 15), g(a, 60), g(a, 240), g(a, 1000)
    mean = ndi.uniform_filter(a, W)
    out = {}
    for name, b in (("short", s15 - s60), ("mid", s60 - s240), ("long", s240 - s1000)):
        m1 = ndi.uniform_filter(b, W); m2 = ndi.uniform_filter(b * b, W)
        out[name] = np.sqrt(np.maximum(m2 - m1 ** 2, 0)) / mean
    out["long/short"] = out["long"] / np.maximum(out["short"], 1e-9)
    out["long/mid"] = out["long"] / np.maximum(out["mid"], 1e-9)
    valid = np.isfinite(im.data)
    return {k: np.where(valid, v, np.nan) for k, v in out.items()}


def auc(clear_vals, cloud_vals):
    clear_vals = clear_vals[np.isfinite(clear_vals)]; cloud_vals = cloud_vals[np.isfinite(cloud_vals)]
    rng = np.random.default_rng(0)
    clear_vals = rng.choice(clear_vals, min(len(clear_vals), 200_000), replace=False)
    cloud_vals = rng.choice(cloud_vals, min(len(cloud_vals), 200_000), replace=False)
    r = rankdata(np.concatenate([clear_vals, cloud_vals])); n1 = len(clear_vals)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(cloud_vals))


B = {d: bands(img[d]) for d in dates}
b = B["20191024"]; ref = B["20191109"]

print("median local contrast by band (x1000), 10-24 image; ratio columns unitless")
rows = []
for k, m in labels.items():
    rows.append({"label": k, **{n: np.nanmedian(b[n][m]) * (1 if "/" in n else 1000)
                                for n in ("short", "mid", "long", "long/short", "long/mid")},
                 "clear 11-09 long/short same place": np.nanmedian(ref["long/short"][m])})
print(pd.DataFrame(rows).set_index("label").round(3).to_string())

# "clearer" must score higher for the AUC, so negate measures that rise under cloud
metrics = {
    "single image: -log(long/short)": -np.log(b["long/short"]),
    "single image: -log(long/mid)": -np.log(b["long/mid"]),
    "single image: short contrast": b["short"],
    "vs clear 11-09: -|log ratio of long/short|": -np.abs(np.log(b["long/short"] / ref["long/short"])),
    "vs clear 11-09: -log(long/short ratio)": -np.log(b["long/short"] / ref["long/short"]),
    "vs clear 11-09: short contrast ratio": b["short"] / ref["short"],
}
out = []
for name, v in metrics.items():
    r = {"metric": name}
    for tname, (cl, cd) in TESTS.items():
        cm = np.zeros_like(fast); cdm = np.zeros_like(fast)
        for k in cl: cm |= labels[k]
        for k in cd: cdm |= labels[k]
        r[tname] = auc(v[cm], v[cdm])
    out.append(r)
pd.set_option("display.width", 200)
print("\nROC AUC (1 = perfect, 0.5 = no skill); for comparison the partner-based\n"
      "metrics scored: NCC 0.885/0.715/0.768, NCC 1 km 0.918/0.879/0.881, NCC x gain 0.950/0.773/0.676")
print(pd.DataFrame(out).set_index("metric").round(3).to_string())

fig, ax = plt.subplots(2, 3, figsize=(17, 11))
ext = (X[0, 0], X[0, -1], Y[-1, 0], Y[0, 0])
lr = {d: np.log10(B[d]["long/short"]) for d in dates}
lo, hi = np.nanpercentile(np.concatenate([v[np.isfinite(v)] for v in lr.values()]), [2, 98])
for j, d in enumerate(dates):
    a = img[d].data
    p2, p98 = np.nanpercentile(a, [2, 98])
    ax[0, j].imshow(a, extent=ext, cmap="gray", vmin=p2, vmax=p98); ax[0, j].set_title(d)
    im = ax[1, j].imshow(lr[d], extent=ext, cmap="magma", vmin=lo, vmax=hi)
    ax[1, j].set_title(f"{d}: log10(long / short texture)")
fig.colorbar(im, ax=ax[1, :], shrink=.7, label="log10 long/short (higher = more cloud-like?)")
for a_ in ax.ravel():
    for name, poly in polys.items():
        v = np.vstack([poly, poly[:1]]); a_.plot(v[:, 0], v[:, 1], "c-" if name == "p1" else "m-", lw=1)
    a_.contour(X[0], Y[:, 0], speed, levels=[1000], colors="w", linewidths=.5)
    a_.set_xticks([]); a_.set_yticks([])
plt.savefig("results/cloudmask_spectral_pig.png", dpi=65, bbox_inches="tight")
