"""Where the FFT test disagrees with the hand labels (Sentinel-2), for a closer look.

Run from notebooks/ after fft_apply_vouches.py:  python fft_label_errors.py

Errors at THR: vetoed (cloudy) cells with departure < THR from the hand reference, and
hand-vouched (clear) cells with departure >= THR from a reference rebuilt without their
own image (as in fft_threshold_from_labels.py).  Each row is one image, in its own frame:
whole image with errors filled and labels outlined | zoom on the densest errors | the
departure there.

Writes results/spectral_fft/label_errors.png.
"""
import matplotlib
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage as ndi

from fft_stack_figures import km_axes, tif
from fft_threshold_from_labels import held_out
from vouch_gui import STACKS, THR, Vouches, read_gray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

R = STACKS["s2"]["results"]
SEL = ["S2B 20201111T14", "S2B 20201117T15", "S2B 20181118T15", "S2B 20200122T15", "S2B 20191227T14"]
HALF = 15e3                      # zoom half-width (m)
VETO, HAND = "#d10d8c", "#1baf7a"


def errors(v, h, i):
    """Epoch-grid departure for image i's labelled cells, and the two error masks."""
    d = np.where(v.veto[i], h["dep_hand"][i], np.nan)
    if v.hand[i].any():
        dh, _ = held_out(v, i, v.hand[i])
        d = np.where(v.hand[i], dh, d)
    with np.errstate(invalid="ignore"):
        return d, v.veto[i] & (d < THR), v.hand[i] & (d >= THR)


def fill(ax, m, color, extent):
    ax.imshow(np.where(m, 1.0, np.nan), cmap=ListedColormap([color]), alpha=0.55, extent=extent,
              interpolation="nearest")


def outline(ax, m, color, extent):
    if m.any():
        ax.contour(m, levels=[0.5], colors=color, linewidths=1.0, extent=extent, origin="upper")


if __name__ == "__main__":
    v = Vouches("s2")
    h = np.load(R / "classify_vouched.npz", allow_pickle=True)
    ext = tuple(x / 1e3 for x in v.extent)
    fig, axs = plt.subplots(len(SEL), 3, figsize=(22, 7 * len(SEL)), layout="constrained", squeeze=False)
    for r, nm in enumerate(SEL):
        i = v.names.index(nm)
        d, miss, false = errors(v, h, i)
        # everything into the image's frame
        d_f = v.to_image_frame(i, d, order=0)
        veto_f, hand_f = (v.to_image_frame(i, m.astype(float)) > 0.5 for m in (v.veto[i], v.hand[i]))
        miss_f, false_f = (v.to_image_frame(i, m.astype(float)) > 0.5 for m in (miss, false))
        err = miss_f | false_f
        rr, cc = np.unravel_index(np.argmax(ndi.uniform_filter(err.astype(float), 31)), err.shape)
        x0, x1, y0, y1 = v.extent                       # keep the zoom inside the grid
        xc, yc = np.clip(v.xc[cc], x0 + HALF, x1 - HALF), np.clip(v.yc[rr], y0 + HALF, y1 - HALF)
        zoom = (xc - HALF, xc + HALF, yc - HALF, yc + HALF)

        a, e, lo, hi = read_gray(tif(nm))
        ax = axs[r, 0]
        ax.imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=tuple(x / 1e3 for x in e))
        for m, col in [(miss_f, VETO), (false_f, HAND)]:
            fill(ax, m, col, ext)
        outline(ax, veto_f, VETO, ext)
        outline(ax, hand_f, HAND, ext)
        ax.plot(np.array(zoom)[[0, 1, 1, 0, 0]] / 1e3, np.array(zoom)[[2, 2, 3, 3, 2]] / 1e3, "y", lw=1.5)
        n_v, n_h = int((v.veto[i] & np.isfinite(d)).sum()), int((v.hand[i] & np.isfinite(d)).sum())
        ax.set_title(f"{nm}: vetoed scored clean {miss.sum():,}/{n_v:,}, "
                     f"vouched scored cloudy {false.sum():,}/{n_h:,}\n"
                     f"filled = error, outline = label (magenta veto, green vouch); yellow = zoom")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])

        with rasterio.open(tif(nm)) as s:
            w = from_bounds(zoom[0], zoom[2], zoom[1], zoom[3], s.transform)
            z = s.read(1, window=w, boundless=True, fill_value=0).astype(float)
        z[z == 0] = np.nan
        zlo, zhi = np.nanpercentile(z, [1, 99]) if np.isfinite(z).any() else (0, 1)
        zext = tuple(x / 1e3 for x in zoom)
        ax = axs[r, 1]
        ax.imshow(z, cmap="gray", vmin=zlo, vmax=zhi, extent=zext)
        for m, col in [(miss_f, VETO), (false_f, HAND)]:
            outline(ax, m, col, ext)
        ax.set_title("zoom, 1-99% stretch; outline = error cells")
        ax = axs[r, 2]
        ax.set_facecolor("#e1e0d9")
        m = ax.imshow(d_f, cmap="inferno", vmin=0, vmax=1, extent=ext, interpolation="nearest")
        ax.contour(np.nan_to_num(d_f, nan=-1) >= THR, levels=[0.5], colors="c", linewidths=0.8,
                   extent=ext, origin="upper")
        ax.set_title(f"departure of the labelled cells (cyan = {THR} contour)")
        fig.colorbar(m, ax=ax, shrink=0.8)
        for ax in axs[r, 1:]:
            ax.set_xlim(zext[0], zext[1]); ax.set_ylim(zext[2], zext[3])
        for ax in axs[r]:
            km_axes(ax)
    fig.suptitle(f"Sentinel-2: where the FFT test (threshold {THR}) disagrees with the hand labels", fontsize=17)
    fig.savefig(R / "label_errors.png", dpi=80)
    print("wrote", R / "label_errors.png")
