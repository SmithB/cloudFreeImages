"""FFT spectral cloud test on the 2019-20 Landsat 8 stack over the PIG ROI.

Inputs: the red-band mosaics from stack_2019_20_download.py (30 m, one grid)
and results/spectral_fft/itslive_clearance.pkl (fft_stack_itslive.py).

Same analysis as the Sentinel-2 stack (fft_stack_spectra.py, _classify.py),
with N_LW = 32 px so the windows are again 1.92 km and the output 480 m.
The 60-120 m band is computed but left out of the reference and the
departure: bilinear warping of 30 m pixels damps it unevenly.  The other
four bands (120 m - 1.92 km) are the Sentinel-2 ones.

Collection 2 L1 DNs carry an additive offset (reflectance = 2e-5 DN - 0.1),
which is removed before the log; otherwise the relative contrast would
depend on sun elevation.

Run from notebooks/:  python fft_landsat_stack.py
Writes results/spectral_fft_landsat/{classify.npz, summary.csv, *.png}.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling

from cloudFreeImages.fftspectra import band_power, output_transform
from cloudFreeImages.visual import load_polygons
from fft_stack_classify import advect, departure, itslive_masks, reference

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
R = Path("results/spectral_fft_landsat")
N_LW = 32
BANDS = slice(1, None)          # drop 60-120 m
THR = 0.3
DPI = 110
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#898781"
TRUTH = ["LC08 2019-10-24 p231", "LC08 2019-11-09 p231", "LC08 2019-12-27 p231"]


def one(path):
    with rasterio.open(path) as src:
        dn = src.read(1).astype("float32")
        T = src.transform
    refl = np.where(dn > 0, 2e-5 * dn - 0.1, np.nan)
    P, g = band_power(refl, N_LW, take_log=True)
    return P, T, g.scales * T.a


def compute():
    inv = pd.read_csv("results/stack_2019_20_inventory.csv", parse_dates=["date"])
    inv = inv[inv.use & (inv.sensor == "LC08") & inv.file.map(lambda f: isinstance(f, str) and Path(f).exists())]
    inv = inv.sort_values("date").reset_index(drop=True)
    with ProcessPoolExecutor(3) as pool:
        res = list(pool.map(one, inv.file))
    T_in, scales = res[0][1], res[0][2]
    from cloudFreeImages.fftspectra import geometry
    T = output_transform(T_in, geometry(N_LW))
    names = list(inv.key)
    dates = pd.DatetimeIndex(inv.date.dt.tz_localize(None))
    P0 = np.stack([r[0] for r in res])[:, BANDS]
    scales = scales[BANDS]
    P, speed, shifts = advect(P0, dates, T)
    il, _ = itslive_masks(names, dates, T, P.shape[2:], shifts)
    valid = np.isfinite(P).all(1)
    out = {}
    for tag, cand in [("il", valid & (il >= 0.5)), ("all", valid)]:
        ref, n_mem, spread = reference(P, cand)
        out.update({f"ref_{tag}": ref, f"nmem_{tag}": n_mem, f"spread_{tag}": spread,
                    f"dep_{tag}": departure(P, ref)})
        print(f"{tag}: {len(names)} images; cells with a reference: "
              f"{np.isfinite(ref[0]).mean():.3f}; median members "
              f"{np.median(n_mem[n_mem > 0]) if (n_mem > 0).any() else 0}", flush=True)
    np.savez_compressed(R / "classify.npz", P=P.astype("float32"), il=il, speed=speed,
                        names=np.array(names), dates=dates.values, files=np.array(inv.file),
                        transform=np.array(tuple(T)[:6]), scales_m=scales, **out)
    rows = []
    for i, nm in enumerate(names):
        row = dict(name=nm, date=dates[i].date(), path=nm.split()[-1], roi_cover=inv.roi_cover[i],
                   catalog_cc=inv.catalog_cc[i], sun_el=inv.sun_el[i],
                   cells=valid[i].mean(), il_clear=np.nanmean(il[i] >= 0.5) if np.isfinite(il[i]).any() else np.nan)
        for tag in ("il", "all"):
            d = out[f"dep_{tag}"][i]
            ok = np.isfinite(d)
            row[f"clean_{tag}"] = np.mean(d[ok] < THR) if ok.sum() > 50 else np.nan
            row[f"median_dep_{tag}"] = np.median(d[ok]) if ok.sum() > 50 else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(R / "summary.csv", index=False, float_format="%.3f")


# ------------------------------------------------------------------ #
def km_axes(ax):
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")


def read_gray(path, shape=None):
    with rasterio.open(path) as s:
        a = s.read(1, out_shape=shape, resampling=Resampling.average).astype(float)
        e = s.bounds
    a[a == 0] = np.nan
    lo, hi = np.nanpercentile(a, [2, 98]) if np.isfinite(a).any() else (0, 1)
    return a, (e.left / 1e3, e.right / 1e3, e.bottom / 1e3, e.top / 1e3), lo, hi


def figures():
    c = np.load(R / "classify.npz", allow_pickle=True)
    sm = pd.read_csv(R / "summary.csv", parse_dates=["date"])
    names, files, SC, T = list(c["names"]), list(c["files"]), c["scales_m"], c["transform"]
    ny, nx = c["speed"].shape
    EXT = (T[2] / 1e3, (T[2] + T[0] * nx) / 1e3, (T[5] + T[4] * ny) / 1e3, T[5] / 1e3)
    polys = load_polygons("results/marks.geojson", 3031)
    nb = len(SC)

    # --- reference maps ------------------------------------------------
    fig, axs = plt.subplots(3, 4, figsize=(22, 15), layout="constrained")
    for row, tag in enumerate(["il", "all"]):
        for b in range(nb):
            lo, hi = np.nanpercentile(c["ref_all"][b], [2, 98])
            m = axs[row, b].imshow(c["ref_" + tag][b], extent=EXT, cmap="magma", vmin=lo, vmax=hi)
            axs[row, b].set_title(f"{'ITS_LIVE-filtered' if tag == 'il' else 'unfiltered'} reference\n"
                                  f"log10 P, {SC[b]:.0f}-{2 * SC[b]:.0f} m")
            fig.colorbar(m, ax=axs[row, b], shrink=0.8)
    panels = [(np.sqrt(np.mean((c["ref_all"] - c["ref_il"]) ** 2, 0)), "RMS(unfiltered - filtered)", 0, 1),
              (c["nmem_il"].astype(float), "members, filtered reference", 0, 20),
              (c["nmem_all"].astype(float), "members, unfiltered reference", 0, 20),
              (np.log10(np.maximum(c["speed"], 1)), "log10 speed (m/yr)", 0, 4)]
    for ax, (v, title, lo, hi) in zip(axs[2], panels):
        m = ax.imshow(v, extent=EXT, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(title)
        fig.colorbar(m, ax=ax, shrink=0.8)
    for ax in axs.flat:
        km_axes(ax)
    fig.suptitle(f"Landsat 8, 2019-20: per-cell clear-sky reference spectra ({len(names)} overpasses)",
                 fontsize=17)
    fig.savefig(R / "reference_maps.png", dpi=DPI)
    plt.close(fig)

    # --- departure histograms -------------------------------------------
    il = c["il"]
    smooth = c["ref_all"][0] < np.nanmedian(c["ref_all"][0])
    bins = np.linspace(0, 2, 81)
    fig, axs = plt.subplots(2, 2, figsize=(15, 10), sharex=True, layout="constrained")
    for row, tag in enumerate(["il", "all"]):
        dep = c["dep_" + tag]
        for col, (lab, cells) in enumerate([("smooth ice", smooth), ("rough ice", ~smooth)]):
            ax = axs[row, col]
            for name, m, colr in [("ITS_LIVE clear", il >= 0.5, BLUE), ("ITS_LIVE not clear", il < 0.5, ORANGE),
                                  ("no ITS_LIVE verdict", np.isnan(il), AQUA)]:
                sel = m & np.isfinite(dep) & cells[None]
                if sel.sum() >= 100:
                    ax.hist(dep[sel], bins=bins, histtype="step", density=True, color=colr, lw=2,
                            label=f"{name} (n={sel.sum():,})")
            ax.axvline(THR, color=MUTED, lw=1)
            ax.set_title(f"{lab}: departure from {'ITS_LIVE-filtered' if tag == 'il' else 'unfiltered'} reference")
            ax.legend(frameon=False)
            ax.set_ylabel("density")
            if row == 1:
                ax.set_xlabel("RMS log10 departure")
    fig.suptitle("Landsat 8, 2019-20: spectral departure by ITS_LIVE verdict\n"
                 f"smooth = reference 120-240 m power below its median; grey line = {THR}", fontsize=15)
    fig.savefig(R / "departure_hist.png", dpi=DPI)
    plt.close(fig)

    # --- per-overpass summary -------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(24, 7.5), layout="constrained",
                            gridspec_kw=dict(width_ratios=[2, 1, 1]))
    ax = axs[0]
    ax.vlines(sm.date, 0, sm.clean_all, color=BLUE, lw=1, alpha=0.5)
    ax.scatter(sm.date, sm.clean_all, s=30 + 90 * sm.cells, color=BLUE, zorder=3)
    for nm in TRUTH:
        r = sm[sm.name == nm].iloc[0]
        ax.annotate(f"{r.date:%m-%d} {r.path}", (r.date, r.clean_all), xytext=(6, 8),
                    textcoords="offset points", color=INK, fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"clean share (departure < {THR}), unfiltered reference")
    ax.set_title("Spectrally clean share per overpass (marker size = share of ROI with spectra)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax = axs[1]
    ax.scatter(sm.il_clear, sm.clean_all, s=50, color=BLUE)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
    ax.set_xlabel("ITS_LIVE clear share of cells")
    ax.set_ylabel("spectrally clean share")
    ax.set_title("Spectral test vs ITS_LIVE")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax = axs[2]
    ax.scatter(sm.catalog_cc, sm.clean_all, s=50, color=BLUE)
    ax.set_xlabel("catalog cloud cover (%)")
    ax.set_ylabel("spectrally clean share")
    ax.set_title("Spectral test vs catalog cloud cover")
    ax.set_ylim(0, 1.05)
    fig.suptitle("Landsat 8, 2019-20 over PIG: FFT spectral test per overpass", fontsize=17)
    fig.savefig(R / "overpass_summary.png", dpi=DPI)
    plt.close(fig)

    # --- median spectra ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 7.5), layout="constrained")
    P, ref = c["P"], c["ref_all"]
    x = np.arange(nb)
    cmap = plt.get_cmap("Blues_r")
    order = np.argsort(sm.clean_all.fillna(0).values)
    for i in order:
        ok = np.isfinite(P[i]).all(0) & np.isfinite(ref).all(0)
        if ok.sum() < 50:
            continue
        ax.plot(x, np.median((P[i] - ref)[:, ok], 1), color=cmap(0.15 + 0.7 * sm.clean_all[i]), lw=1.6)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(x, [f"{s:.0f}-{2 * s:.0f} m" for s in SC])
    ax.set_xlabel("wavelength band")
    ax.set_ylabel("median log10 power minus reference")
    smap = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cmap(np.linspace(0.15, 0.85, 256))),
                                 norm=plt.Normalize(0, 1))
    fig.colorbar(smap, ax=ax, label="spectrally clean share (dark = low)")
    ax.set_title("Landsat 8, 2019-20: median spectrum of each overpass relative to the\n"
                 "unfiltered clear reference (over the cells it covers)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    fig.savefig(R / "overpass_spectra.png", dpi=DPI)
    plt.close(fig)

    # --- ground-truth scenes ----------------------------------------------
    fig, axs = plt.subplots(len(TRUTH), 4, figsize=(27, 6.4 * len(TRUTH)), layout="constrained")
    for r, nm in enumerate(TRUTH):
        i = names.index(nm)
        a, e, lo, hi = read_gray(files[i], (926, 990))
        axs[r, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=e)
        axs[r, 0].set_title(f"{nm}  (red band, 2-98% stretch)")
        for col, tag in [(1, "il"), (2, "all")]:
            d = c["dep_" + tag][i]
            ok = np.isfinite(d)
            m = axs[r, col].imshow(d, extent=EXT, cmap="inferno", vmin=0, vmax=1)
            axs[r, col].set_title(f"departure, {'ITS_LIVE-filtered' if tag == 'il' else 'unfiltered'} reference; "
                                  f"clean (<{THR}) = {np.mean(d[ok] < THR) if ok.any() else np.nan:.2f}")
            fig.colorbar(m, ax=axs[r, col], shrink=0.85)
        m = axs[r, 3].imshow(il[i], extent=EXT, cmap="cividis", vmin=0, vmax=1)
        axs[r, 3].set_title("ITS_LIVE clear fraction")
        fig.colorbar(m, ax=axs[r, 3], shrink=0.85)
        for ax in axs[r]:
            if "10-24" in nm:
                for pn, xy in polys.items():
                    ax.plot(xy[:, 0] / 1e3, xy[:, 1] / 1e3, color="#1baf7a", lw=1.8)
                    ax.annotate(pn.upper(), xy.mean(0) / 1e3, color="#1baf7a", fontsize=13, weight="bold")
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
            km_axes(ax)
    fig.suptitle("Ground-truth overpasses: 10-24 cloud (P1) and shadow (P2) marked; "
                 "11-09 clear; 12-27 thin cloud", fontsize=17)
    fig.savefig(R / "scenes_truth.png", dpi=DPI)
    plt.close(fig)

    # --- contact sheets: every overpass -----------------------------------
    per, ncol = 16, 4
    for sheet, i0 in enumerate(range(0, len(names), per), 1):
        sel = range(i0, min(len(names), i0 + per))
        nrow = int(np.ceil(len(sel) / ncol))
        fig, axs = plt.subplots(nrow, 2 * ncol, figsize=(5.2 * 2 * ncol, 5.3 * nrow),
                                layout="constrained", squeeze=False)
        for ax in axs.flat:
            ax.axis("off")
        for k, i in enumerate(sel):
            a, e, lo, hi = read_gray(files[i], (463, 495))
            ax = axs[k // ncol, 2 * (k % ncol)]
            ax.imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=e)
            ax.set_title(names[i], fontsize=14)
            ax = axs[k // ncol, 2 * (k % ncol) + 1]
            ax.set_facecolor("#e1e0d9")
            ax.imshow(c["dep_all"][i], extent=EXT, cmap="inferno", vmin=0, vmax=1)
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
            ax.set_title(f"departure; clean {sm.clean_all[i]:.2f}", fontsize=14)
        fig.suptitle(f"Landsat 8, 2019-20: image and spectral departure from the unfiltered reference "
                     f"(0 dark - 1 bright), sheet {sheet}", fontsize=17)
        fig.savefig(R / f"contact_{sheet}.png", dpi=80)
        plt.close(fig)
    print("figures written to", R)


if __name__ == "__main__":
    import sys
    R.mkdir(parents=True, exist_ok=True)
    if "figures" not in sys.argv[1:]:
        compute()
    figures()
