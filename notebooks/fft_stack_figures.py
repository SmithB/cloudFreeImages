"""Figures for the FFT spectral cloud test (results/spectral_fft/).

Run from notebooks/ after fft_stack_classify.py:  python fft_stack_figures.py

- reference_maps.png   per-band clear reference (2019-20), members, IL vs all
- departure_hist.png   departure distributions per season, smooth vs rough
- scenes_2019a.png     image | spectral departure | ITS_LIVE clear fraction
- chips_*.png          image chips around one cell, with departure and IL
"""
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from rasterio.enums import Resampling

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
R = Path("results/spectral_fft")
DPI = 110
THR = 0.3

c = np.load(R / "classify.npz", allow_pickle=True)
names = list(c["names"])
T = c["transform"]
ny, nx = c["speed"].shape
EXT = (T[2] / 1e3, (T[2] + T[0] * nx) / 1e3, (T[5] + T[4] * ny) / 1e3, T[5] / 1e3)
SEASONS = list(c["seasons"])
SC = c["scales_m"]


def tif(nm):
    return f"downloads/fft_stack/{nm.replace(' ', '_')}_B04_60m.tif"


def cell(x_km, y_km):
    return int((y_km * 1e3 - T[5]) / T[4]), int((x_km * 1e3 - T[2]) / T[0])


def km_axes(ax):
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")


# ------------------------------------------------------------------ #
def reference_maps(season=2019):
    k = SEASONS.index(season)
    fig, axs = plt.subplots(3, 4, figsize=(22, 15), layout="constrained")
    for row, tag in enumerate(["il", "all"]):
        ref = c["ref_" + tag][k]
        for b in range(4):
            lo, hi = np.nanpercentile(c["ref_il"][k][b], [2, 98])
            m = axs[row, b].imshow(ref[b], extent=EXT, cmap="magma", vmin=lo, vmax=hi)
            axs[row, b].set_title(f"{'ITS_LIVE-filtered' if tag == 'il' else 'unfiltered'} reference\n"
                                  f"log10 P, {SC[b]:.0f}-{2 * SC[b]:.0f} m")
            fig.colorbar(m, ax=axs[row, b], shrink=0.8)
    a, b_ = c["ref_all"][k], c["ref_il"][k]
    panels = [
        (np.sqrt(np.mean((a - b_) ** 2, 0)), "RMS(unfiltered - filtered)", "viridis", 0, 1),
        (c["nmem_il"][k].astype(float), "members, filtered reference", "viridis", 0, 12),
        (c["nmem_all"][k].astype(float), "members, unfiltered reference", "viridis", 0, 12),
        (np.log10(np.maximum(c["speed"], 1)), "log10 speed (m/yr)", "viridis", 0, 4),
    ]
    for ax, (v, title, cmap, lo, hi) in zip(axs[2], panels):
        m = ax.imshow(v, extent=EXT, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        fig.colorbar(m, ax=ax, shrink=0.8)
    for ax in axs.flat:
        km_axes(ax)
    fig.suptitle(f"Per-cell clear-sky reference spectra, {season}-{season + 1 - 2000} season",
                 fontsize=17)
    fig.savefig(R / "reference_maps.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ #
def departure_hist():
    season = c["season"]
    fig, axs = plt.subplots(2, 4, figsize=(24, 11), sharex=True, layout="constrained")
    bins = np.linspace(0, 2, 81)
    handles = {}
    for col, yr in enumerate(SEASONS):
        k = SEASONS.index(yr)
        ii = np.flatnonzero(season == yr)
        for row, tag in enumerate(["il", "all"]):
            ref = c["ref_" + tag][k]
            dep = c["dep_" + tag][ii]
            il = c["il"][ii]
            smooth = ref[0] < -6.3
            ax = axs[row, col]
            for lab, m, ls in [("IL clear", il >= 0.5, "-"), ("IL not clear", il < 0.5, "--"),
                               ("no IL verdict", np.isnan(il), ":")]:
                for rough, colr in [(False, "C0"), (True, "C3")]:
                    sel = m & np.isfinite(dep) & ((~smooth if rough else smooth)[None])
                    if sel.sum() < 100:
                        continue
                    h = ax.hist(dep[sel], bins=bins, histtype="step", density=True, ls=ls,
                                color=colr, lw=1.8)[2][0]
                    handles[f"{lab}, {'rough' if rough else 'smooth'} ice"] = h
            ax.axvline(THR, color="k", lw=0.8)
            ax.set_title(f"{yr}-{yr + 1 - 2000}: departure from\n"
                         f"{'ITS_LIVE-filtered' if tag == 'il' else 'unfiltered'} reference")
            if row == 1:
                ax.set_xlabel("RMS log10 departure")
            if col == 0:
                ax.set_ylabel("density")
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=3, fontsize=13)
    fig.suptitle("Spectral departure by ITS_LIVE verdict; smooth = reference 120-240 m power "
                 "< -6.3; black line = 0.3", fontsize=16)
    fig.savefig(R / "departure_hist.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ #
def scenes(tag_out, sel, tag="il"):
    fig, axs = plt.subplots(len(sel), 3, figsize=(21, 6.2 * len(sel)), layout="constrained")
    for r, nm in enumerate(sel):
        i = names.index(nm)
        with rasterio.open(tif(nm)) as s:
            a = s.read(1, out_shape=(833, 1000), resampling=Resampling.average).astype(float)
            e = s.bounds
        a[a == 0] = np.nan
        lo, hi = np.nanpercentile(a, [2, 98])
        axs[r, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi,
                         extent=(e.left / 1e3, e.right / 1e3, e.bottom / 1e3, e.top / 1e3))
        axs[r, 0].set_title(f"{nm}  (red band, 2-98% stretch)")
        d = c["dep_" + tag][i]
        clean = np.mean(d[np.isfinite(d)] < THR)
        m = axs[r, 1].imshow(d, extent=EXT, cmap="inferno", vmin=0, vmax=1)
        axs[r, 1].set_title(f"spectral departure; clean (<{THR}) = {clean:.2f}")
        fig.colorbar(m, ax=axs[r, 1], shrink=0.85)
        m = axs[r, 2].imshow(c["il"][i], extent=EXT, cmap="RdYlGn", vmin=0, vmax=1)
        axs[r, 2].set_title("ITS_LIVE clear fraction (IL)")
        fig.colorbar(m, ax=axs[r, 2], shrink=0.85)
        for ax in axs[r]:
            km_axes(ax)
    fig.savefig(R / f"scenes_{tag_out}.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ #
def chips(tag_out, x_km, y_km, sel, half=70, ncol=5):
    """Chips of +-half px (60 m) around a cell; the red box is the 1.92 km FFT window."""
    i, j = cell(x_km, y_km)
    if isinstance(sel, int):                       # auto: span the departure range in a season
        d = c["dep_il"][:, i, j]
        ii = [k for k in np.argsort(d) if np.isfinite(d[k]) and c["season"][k] == sel]
        sel = [names[ii[int(round(q))]] for q in np.linspace(0, len(ii) - 1, min(10, len(ii)))]
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 5.4 * nrow), layout="constrained",
                            squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, nm in zip(axs.flat, sel):
        k = names.index(nm)
        with rasterio.open(tif(nm)) as s:
            r, cc = s.index(x_km * 1e3, y_km * 1e3)
            a = s.read(1, window=((r - half, r + half), (cc - half, cc + half))).astype(float)
        a[a == 0] = np.nan
        lo, hi = np.nanpercentile(a, [1, 99])
        ax.imshow(a, cmap="gray", vmin=lo, vmax=hi)
        ax.plot(half + np.array([-16, 16, 16, -16, -16]), half + np.array([-16, -16, 16, 16, -16]),
                "r", lw=1.2)
        il = c["il"][k, i, j]
        ax.set_title(f"{nm}\ndeparture {c['dep_il'][k, i, j]:.2f}   "
                     f"IL {'none' if np.isnan(il) else f'{il:.2f}'}", fontsize=14)
    fig.suptitle(f"Chips around ({x_km:.0f}, {y_km:.0f}) km, {2 * half * 0.06:.1f} km across; "
                 f"red box = 1.92 km FFT window", fontsize=16)
    fig.savefig(R / f"chips_{tag_out}.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    reference_maps()
    departure_hist()
    scenes("2019a", ["S2B 20191207T14", "S2B 20191227T14", "S2B 20200106T14", "S2B 20200126T14"])
    chips("smooth_lr", -1560, -292, ["S2B 20191207T14", "S2B 20191228T14", "S2B 20200107T14",
                                     "S2B 20200126T14", "S2B 20200106T14", "S2B 20200215T14"],
          half=100, ncol=3)
    chips("sm1", -1556, -287, 2019)
    chips("sm2", -1600, -225, 2019)
    print("figures written to", R)
