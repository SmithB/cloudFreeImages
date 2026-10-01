"""Can Sentinel-2 B01 (443 nm, native 60 m) stand in for red in the FFT cloud test?

B01 is 3.7 MB per tile against 124 MB for B04, so it downloads in about a
second.  This builds the same 60 m stack, spectra and per-season references
as fft_stack_{download,spectra,classify}.py from B01, then compares the
departures cell by cell with the red-band ones (results/spectral_fft/).

The B01 images and arrays are scratch (re-downloadable in minutes) and go
to the system temp directory; only figures and tables are kept.

Run from notebooks/:  python fft_b01_test.py build | compare
"""
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from osgeo import gdal

import fft_stack_classify as fc
import fft_stack_download as fd
from cloudFreeImages.fftspectra import band_power, output_transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
WORK = Path(tempfile.gettempdir()) / "fft_b01"
R = Path("results/spectral_fft_b01")
RED = Path("results/spectral_fft")
N_LW, THR = 16, 0.3
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#898781"


def fetch(row):
    out = WORK / f"{row.key.replace(' ', '_')}_B01_60m.tif"
    if out.exists():
        return str(out)
    work = Path(tempfile.mkdtemp(prefix="b01_", dir=WORK))
    srcs = [str(fd._get(h.replace("_B04.jp2", "_B01.jp2"), work / f"{k}.jp2"))
            for k, h in enumerate(row.hrefs.split(";"))]
    tmp = out.with_suffix(".part.tif")
    ds = gdal.Warp(str(tmp), srcs, options=gdal.WarpOptions(
        format="GTiff", outputBounds=fd.BBOX, dstSRS="EPSG:3031", xRes=fd.RES, yRes=fd.RES,
        srcNodata=0, dstNodata=0, resampleAlg="average", outputType=gdal.GDT_UInt16,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "PREDICTOR=2"]))
    ds = None
    tmp.rename(out)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    return str(out)


def spectrum(path):
    with rasterio.open(path) as src:
        img, T = src.read(1).astype("float32"), src.transform
    P, g = band_power(img, N_LW, take_log=True, nodata=0)
    return P, T, g


def build():
    import time
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    inv = fd.inventory()
    inv = inv[inv.roi_cover >= 0.3].reset_index(drop=True)
    print(f"inventory: {len(inv)} overpasses in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(fetch, inv.itertuples()))
    print(f"B01 download + mosaic: {time.time() - t0:.0f} s", flush=True)
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(spectrum, files))
    names = list(inv.key)
    dates = pd.to_datetime([n.split()[1] for n in names], format="%Y%m%dT%H")
    T = output_transform(res[0][1], res[0][2])
    P, speed, shifts = fc.advect(np.stack([r[0] for r in res]), dates, T)
    il, _ = fc.itslive_masks(names, dates, T, P.shape[2:], shifts)
    valid = np.isfinite(P).all(1)
    season = np.array([d.year if d.month >= 7 else d.year - 1 for d in dates])
    out = {}
    for tag, cand in [("il", valid & (il >= 0.5)), ("all", valid)]:
        dep = np.full((len(names),) + P.shape[2:], np.nan, "float32")
        for yr in np.unique(season):
            ii = np.flatnonzero(season == yr)
            ref, _, _ = fc.reference(P[ii], cand[ii])
            dep[ii] = fc.departure(P[ii], ref)
        out[f"dep_{tag}"] = dep
    np.savez_compressed(WORK / "classify.npz", names=np.array(names), dates=dates.values,
                        season=season, files=np.array(files), transform=np.array(tuple(T)[:6]), **out)
    print("wrote", WORK / "classify.npz")


def compare():
    R.mkdir(parents=True, exist_ok=True)
    b, r = np.load(WORK / "classify.npz", allow_pickle=True), np.load(RED / "classify.npz", allow_pickle=True)
    bn, rn = list(b["names"]), list(r["names"])
    common = [n for n in rn if n in bn]
    ib, ir = [bn.index(n) for n in common], [rn.index(n) for n in common]
    season = r["season"][ir]
    rows, lines = [], []
    fig, axs = plt.subplots(2, 3, figsize=(21, 13), layout="constrained")
    for row, tag in enumerate(["il", "all"]):
        db, dr = b["dep_" + tag][ib], r["dep_" + tag][ir]
        ok = np.isfinite(db) & np.isfinite(dr)
        cb, cr = db < THR, dr < THR
        agree = np.mean(cb[ok] == cr[ok])
        red_clean_b01_not = np.mean(~cb[ok] & cr[ok])
        b01_clean_red_not = np.mean(cb[ok] & ~cr[ok])
        rho = np.corrcoef(db[ok], dr[ok])[0, 1]
        lines.append(f"{tag}: {len(common)} overpasses, {ok.sum():,} cells; correlation {rho:.3f}; "
                     f"same verdict at {THR}: {agree:.3f}; red clean / B01 not: {red_clean_b01_not:.3f}; "
                     f"B01 clean / red not: {b01_clean_red_not:.3f}; clean share red {cr[ok].mean():.3f}, B01 {cb[ok].mean():.3f}")
        for yr in np.unique(season):
            m = ok & (season == yr)[:, None, None]
            if m.sum():
                lines.append(f"   {yr}-{yr + 1 - 2000}: same verdict {np.mean(cb[m] == cr[m]):.3f}, "
                             f"correlation {np.corrcoef(db[m], dr[m])[0, 1]:.3f}, cells {m.sum():,}")
        name = "ITS_LIVE-filtered" if tag == "il" else "unfiltered"
        ax = axs[row, 0]
        h = ax.hist2d(dr[ok], db[ok], bins=np.linspace(0, 1.5, 151), cmap="Blues",
                      norm=matplotlib.colors.LogNorm(vmin=1))
        fig.colorbar(h[3], ax=ax, label="cells")
        ax.plot([0, 1.5], [0, 1.5], color=MUTED, lw=1)
        ax.axvline(THR, color=ORANGE, lw=1); ax.axhline(THR, color=ORANGE, lw=1)
        ax.set_xlabel("departure, red (B04)"); ax.set_ylabel("departure, B01")
        ax.set_title(f"{name} reference: per-cell departure\ncorrelation {rho:.2f}; same verdict {agree:.1%}")
        share_r = np.array([np.mean(dr[k][ok[k]] < THR) if ok[k].sum() > 200 else np.nan for k in range(len(common))])
        share_b = np.array([np.mean(db[k][ok[k]] < THR) if ok[k].sum() > 200 else np.nan for k in range(len(common))])
        ax = axs[row, 1]
        ax.scatter(share_r, share_b, s=40, color=BLUE)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
        ax.set_xlabel("clean share per overpass, red"); ax.set_ylabel("clean share per overpass, B01")
        ax.set_title(f"{name} reference: clean share (departure < {THR}) per overpass")
        ax = axs[row, 2]
        bins = np.linspace(0, 1.5, 76)
        ax.hist(dr[ok], bins=bins, histtype="step", density=True, color=BLUE, lw=2, label="red (B04)")
        ax.hist(db[ok], bins=bins, histtype="step", density=True, color=ORANGE, lw=2, label="B01")
        ax.axvline(THR, color=MUTED, lw=1)
        ax.set_xlabel("RMS log10 departure"); ax.set_ylabel("density"); ax.legend(frameon=False)
        ax.set_title(f"{name} reference: departure distributions")
        if tag == "il":
            for n, a_, c_ in zip(common, share_r, share_b):
                rows.append(dict(name=n, clean_red=a_, clean_b01=c_))
    fig.suptitle("Sentinel-2 FFT cloud test: B01 (443 nm, native 60 m) against red (B04), 2018-21", fontsize=17)
    fig.savefig(R / "b01_vs_red.png", dpi=110)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(R / "clean_share_b01_vs_red.csv", index=False, float_format="%.3f")

    sel = [n for n in ["S2B 20191207T14", "S2B 20191227T14", "S2B 20200106T14", "S2B 20200126T14"] if n in common]
    T = r["transform"]; ny, nx = r["dep_il"].shape[1:]
    EXT = (T[2] / 1e3, (T[2] + T[0] * nx) / 1e3, (T[5] + T[4] * ny) / 1e3, T[5] / 1e3)
    fig, axs = plt.subplots(len(sel), 4, figsize=(27, 6.1 * len(sel)), layout="constrained", squeeze=False)
    for k, n in enumerate(sel):
        for col, (path, lab) in enumerate([(f"downloads/fft_stack/{n.replace(' ', '_')}_B04_60m.tif", "red (B04)"),
                                           (str(b["files"][bn.index(n)]), "B01")]):
            with rasterio.open(path) as s:
                a = s.read(1, out_shape=(833, 1000)).astype(float); e = s.bounds
            a[a == 0] = np.nan
            lo, hi = np.nanpercentile(a, [2, 98])
            axs[k, col].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=(e.left / 1e3, e.right / 1e3, e.bottom / 1e3, e.top / 1e3))
            axs[k, col].set_title(f"{n}  {lab}, 2-98% stretch")
        for col, (d, lab) in enumerate([(r["dep_il"][rn.index(n)], "red"), (b["dep_il"][bn.index(n)], "B01")], 2):
            m = axs[k, col].imshow(d, extent=EXT, cmap="inferno", vmin=0, vmax=1)
            axs[k, col].set_title(f"departure, {lab}; clean = {np.mean(d[np.isfinite(d)] < THR):.2f}")
            fig.colorbar(m, ax=axs[k, col], shrink=0.85)
        for ax in axs[k]:
            ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    fig.savefig(R / "b01_vs_red_scenes.png", dpi=90)
    plt.close(fig)
    (R / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"build": build, "compare": compare}[sys.argv[1]]()
