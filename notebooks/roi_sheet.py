"""Contact sheets of an ROI's overpasses with the cloud verdict drawn on them.

Each panel is the cached 120 m image, locally normalised so that texture is
visible whatever the sun elevation (the Wallis stretch of
``fft_landsat_history.py``), with the cells the classifier called cloudy
veiled in red and the polygon outlined.  This is how a verdict gets checked:
the classifier's numbers mean nothing until the images agree with them.

Run from notebooks/:

    python roi_sheet.py Crosson --top 16 --out results/crosson/clearest.png
    python roi_sheet.py Crosson --keys "LC08 2016-01-09 p006,..." --out /tmp/x.png
    python roi_sheet.py Crosson --spread 12      # over the whole range of clear_frac
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import roi_fft as rf

WALLIS_SIGMA = 16   # display pixels (120 m): a ~2 km Gaussian for the local mean and sd
WALLIS_C = 0.5
WALLIS_GAIN = 0.15


def wallis(a, sigma=WALLIS_SIGMA, c=WALLIS_C, gain=WALLIS_GAIN):
    """Local-contrast display values (0.5 = local mean) of one image."""
    from scipy.ndimage import gaussian_filter
    m = np.isfinite(a)
    x = np.where(m, a, 0).astype("float32")
    W = np.maximum(gaussian_filter(m.astype("float32"), sigma, mode="constant"), 1e-6)
    mu = gaussian_filter(x, sigma, mode="constant") / W
    sd = np.sqrt(np.maximum(gaussian_filter(x * x, sigma, mode="constant") / W - mu ** 2, 1e-10))
    div = c * sd + (1 - c) * np.median(sd[m])
    return np.where(m, 0.5 + gain * (a - mu) / div, np.nan)


def panel(ax, name, key, clear=None, label=None, veil=0.55):
    """One overpass: its image, the cloudy cells veiled, the polygon outlined."""
    from matplotlib.patches import Polygon as MplPoly
    bbox, T, shp = rf.grid(name)
    img = rf.display_image(name, key)
    ext = (bbox[0] / 1e3, bbox[0] / 1e3 + img.shape[1] * rf.RES * rf.DISP / 1e3,
           bbox[3] / 1e3 - img.shape[0] * rf.RES * rf.DISP / 1e3, bbox[3] / 1e3)
    ax.imshow(np.clip(wallis(img), 0, 1), cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    if clear is not None:
        inside = rf.cells(name)[2]
        rgba = np.zeros(clear.shape + (4,), "float32")
        rgba[..., 0] = 1.0
        rgba[..., 3] = np.where(clear | ~inside, 0, veil)   # only the polygon is judged
        Tc, _, _ = rf.cells(name)
        ce = (Tc.c / 1e3, (Tc.c + clear.shape[1] * Tc.a) / 1e3,
              (Tc.f + clear.shape[0] * Tc.e) / 1e3, Tc.f / 1e3)
        ax.imshow(rgba, extent=ce, interpolation="nearest")
    xy = np.array(rf.polygon(name).exterior.coords) / 1e3
    ax.add_patch(MplPoly(xy, closed=True, fill=False, ec="deepskyblue", lw=0.8))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    if label:
        ax.set_title(label, fontsize=8.5)


def sheet(name, keys, labels=None, clear=None, ncol=4, out=None, scale=3.4, title=None):
    """A grid of panels, one per key."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, shp = rf.grid(name)
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * scale, nrow * scale * shp[0] / shp[1] * 1.08),
                            squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for j, k in enumerate(keys):
        ax = axs[j // ncol, j % ncol]
        ax.axis("on")
        panel(ax, name, k, None if clear is None else clear[j], None if labels is None else labels[j])
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985 if title else 1))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=90)
        print("wrote", out, flush=True)
    return fig


def load(name, keys):
    """Summary rows and clear masks for *keys*, in that order."""
    d = Path(f"results/{name.lower()}")
    tab = pd.read_csv(d / "summary.csv").set_index("key")
    k = np.load(d / "classify.npz", allow_pickle=True)
    order = {key: i for i, key in enumerate(k["keys"])}
    return tab.loc[list(keys)], k["clear"][[order[key] for key in keys]]


def label_of(r):
    return (f"{r.name}\n{'asc' if r.family == 'ascending' else 'desc'}  sun {r.sun_el:.0f}/{r.sun_az:.0f}  "
            f"clear {r.clear_frac:.2f}  d {r.partner_d:.2f}")


if __name__ == "__main__":
    name = [a for a in sys.argv[1:] if not a.startswith("--")][0]
    args = dict(zip([a.lstrip("-") for a in sys.argv[1:] if a.startswith("--")],
                    [sys.argv[i + 1] for i, a in enumerate(sys.argv[1:], 1) if a.startswith("--")]))
    tab = pd.read_csv(f"results/{name.lower()}/summary.csv")
    tab = tab[tab.family == args.get("family", "descending")]
    if "keys" in args:
        keys = args["keys"].split(",")
    elif "spread" in args:
        n = int(args["spread"])
        keys = list(tab.sort_values("clear_frac", ascending=False).iloc[
            np.linspace(0, len(tab) - 1, n).astype(int)].key)
    else:
        keys = list(tab.sort_values("clear_frac", ascending=False).head(int(args.get("top", 12))).key)
    rows, clear = load(name, keys)
    sheet(name, keys, [label_of(r) for _, r in rows.iterrows()], clear,
          ncol=int(args.get("ncol", 4)), out=args.get("out", f"results/{name.lower()}/sheet.png"))
