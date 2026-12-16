"""FFT cloud classifier over PIG: pooled reference, scene offsets, threshold from the hand labels.

Run from notebooks/ (after fft_stack_download.py and, for Landsat, stack_2019_20_download.py):
    python fft_cloud_classify.py

Uses cloudFreeImages.fftcloud with the configuration chosen in
fft_reference_options.py: seam-repaired 7.68 km spectra on the 480 m grid; one
reference from every Sentinel-2 image of all seasons, fixed in space; each
scene's offset removed (measured from its shape-clear cells when it has at
least N_TRUST of them, otherwise predicted from sun elevation).  Landsat 8
(2019-20) is classified against the same reference after its band curve, with
its own sun fit; it does not enter the reference.

The threshold maximises balanced accuracy (images weighted equally) on the hand
labels in results/spectral_fft/manual_vouch.npz: vetoed cells cloudy;
hand-vouched and un-vetoed ITS_LIVE-vouched cells clear.  Each labelled image is
scored against a reference rebuilt without it, on a sample of its cells.

Departures and masks are in each image's own frame (no advection).

Writes results/fft_cloud/: classify.npz (gitignored), summary.csv, threshold.csv,
threshold.png, maps.png, labels_used.npz.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from cloudFreeImages import fftcloud as fc

R = Path("results/fft_cloud")
R0 = Path("results/spectral_fft")
S2_SPECTRA = Path("results/fft_reference_options/spectra_nlw64_seamfree.npz")
LANDSAT_INV = Path("results/stack_2019_20_inventory.csv")
ROI_XY = (-1580e3, -260e3)
N_SAMPLE = 4000
TS = np.round(np.arange(0.10, 1.501, 0.01), 2)
N_LW = 64


# ------------------------------------------------------------------ inputs
def s2_inputs():
    c = np.load(R0 / "classify.npz", allow_pickle=True)
    names, dates = list(c["names"]), pd.DatetimeIndex(c["dates"])
    if not S2_SPECTRA.exists():
        import glob
        from concurrent.futures import ProcessPoolExecutor
        files = sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))
        with ProcessPoolExecutor(3) as pool:
            P = np.stack(list(pool.map(_s2_one, files)))
        S2_SPECTRA.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(S2_SPECTRA, P=P, names=np.array(names), transform=c["transform"])
    s = np.load(S2_SPECTRA, allow_pickle=True)
    assert list(s["names"]) == names
    inv = pd.read_csv(R0 / "s2_inventory.csv").set_index("key")
    sun = fc.solar_elevation(inv.loc[names, "date"].values, *ROI_XY)
    return dict(P=s["P"], names=names, dates=dates, season=c["season"], il=c["il"], sun=sun,
                transform=c["transform"])


def _s2_one(path):
    import rasterio
    with rasterio.open(path) as src:
        return fc.spectra(src.read(1), N_LW)[0]


def _landsat_one(path):
    """Landsat 8 red band -> TOA reflectance, averaged onto the S2 60 m grid, repaired spectra."""
    import glob

    import rasterio
    from rasterio.warp import Resampling, reproject
    with rasterio.open(sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))[0]) as g:
        dst_T, shape, crs = g.transform, g.shape, g.crs
    with rasterio.open(path) as src:
        dn = src.read(1).astype("float32")
        refl = np.where(dn > 0, 2e-5 * dn - 0.1, np.nan).astype("float32")
        out = np.full(shape, np.nan, "float32")
        reproject(refl, out, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=dst_T, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    out = np.where(np.isfinite(out) & (out > 0), out, 0)
    return fc.spectra(out, N_LW)[0]


def landsat_inputs():
    from concurrent.futures import ProcessPoolExecutor
    inv = pd.read_csv(LANDSAT_INV)
    inv = inv[inv.use & (inv.sensor == "LC08") & inv.file.map(lambda f: isinstance(f, str) and Path(f).exists())]
    inv = inv.sort_values("date").reset_index(drop=True)
    cache = R / "landsat_spectra.npz"
    if cache.exists() and list(np.load(cache, allow_pickle=True)["names"]) == list(inv.key):
        P = np.load(cache)["P"]
    else:
        with ProcessPoolExecutor(3) as pool:
            P = np.stack(list(pool.map(_landsat_one, inv.file)))
        np.savez_compressed(cache, P=P, names=np.array(inv.key))
    sun = fc.solar_elevation(inv.date.values, *ROI_XY)
    return dict(P=P, names=list(inv.key), dates=pd.DatetimeIndex(pd.to_datetime(inv.date, utc=True)), sun=sun)


# ------------------------------------------------------------------ labels
def labels_image_frame(d):
    """Hand labels (epoch grid) moved into each labelled image's frame: {i: (cloudy, clear)}."""
    from fft_reference_options import epoch_to_image
    from fft_stack_classify import EPOCH
    shutil.copy(R0 / "manual_vouch.npz", R / "labels_used.npz")
    lab = np.load(R / "labels_used.npz", allow_pickle=True)
    v = np.load(R0 / "velocity_epoch.npz")
    cell = float(d["transform"][0])
    out = {}
    for nm, hand, veto in zip(lab["names"], lab["vouched"], lab["veto"]):
        i = d["names"].index(nm)
        clear = hand | ((d["il"][i] >= 0.5) & ~veto)
        dt = (d["dates"][i] - EPOCH).total_seconds() / (365.25 * 86400)
        out[i] = tuple(epoch_to_image(m.astype(float), dt, v["vx"], v["vy"], cell) > 0.5 for m in (veto, clear & ~veto))
    return out


def held_out(P, cand, i, cells):
    """Departure of image i at *cells* from a reference rebuilt without image i."""
    r, c = np.nonzero(cells)
    Ps = P[:, :, r, c][:, :, None, :]
    cs = cand[:, r, c][:, None, :].copy()
    cs[i] = False
    ref, _, _ = fc.reference(Ps, cs)
    out = np.full(cells.shape, np.nan, "float32")
    out[r, c] = fc.departure(Ps[i:i + 1], ref)[0, 0]
    return out


def choose_threshold(d, Pc, cand):
    """Held-out departures of labelled cells; threshold with the best image-weighted balanced accuracy."""
    from fft_window_metric_test import auc
    rng = np.random.default_rng(0)
    rows = []
    for i, (cloudy, clear) in labels_image_frame(d).items():
        cloudy, clear = cloudy & cand[i], clear & cand[i]
        for m in (cloudy, clear):
            idx = np.flatnonzero(m)
            if len(idx) > N_SAMPLE:
                m.flat[rng.choice(idx, len(idx) - N_SAMPLE, replace=False)] = False
        h = held_out(Pc, cand, i, cloudy | clear)
        for lab, m in [("cloudy", cloudy), ("clear", clear)]:
            rows.append(pd.DataFrame(dict(name=d["names"][i], season=d["season"][i], label=lab, dep=h[m])))
    df = pd.concat(rows, ignore_index=True).dropna()

    def rates(sub):
        caught = np.array([[np.mean(x.dep.values >= t) for t in TS] for _, x in sub[sub.label == "cloudy"].groupby("name")])
        kept = np.array([[np.mean(x.dep.values < t) for t in TS] for _, x in sub[sub.label == "clear"].groupby("name")])
        return caught.mean(0), kept.mean(0)

    caught, kept = rates(df)
    ba = (caught + kept) / 2
    j = int(np.argmax(ba))
    thr = float(TS[j])
    summ = [dict(season="all", n_images=df.name.nunique(), auc=auc(df.dep[df.label == "cloudy"].values,
                                                                     df.dep[df.label == "clear"].values),
                 cloud_caught=caught[j], clear_kept=kept[j], balanced_acc=ba[j])]
    for yr, g in df.groupby("season"):
        c_, k_ = rates(g)
        summ.append(dict(season=int(yr), n_images=g.name.nunique(),
                         auc=auc(g.dep[g.label == "cloudy"].values, g.dep[g.label == "clear"].values),
                         cloud_caught=c_[j], clear_kept=k_[j], balanced_acc=(c_[j] + k_[j]) / 2))
    summ = pd.DataFrame(summ)
    summ.insert(0, "threshold", thr)
    summ.to_csv(R / "threshold.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string(index=False))
    return thr, caught, kept, df


# ------------------------------------------------------------------ main
def main():
    R.mkdir(parents=True, exist_ok=True)
    d = s2_inputs()
    P = d["P"]
    cand = np.isfinite(P).all(1)
    print(f"Sentinel-2: {P.shape}", flush=True)

    measured, n_clear, _ = fc.scene_offsets(P, cand, verbose=True)
    a, b = fc.fit_sun(measured, d["sun"])
    om = fc.OffsetModel(a, b)
    off, src = om.choose(measured, n_clear, d["sun"])
    print(f"S2 sun fit: offset = {a:+.3f} {b:+.3f} log10(cot elev); measured for {np.sum(src == 'measured')}, "
          f"predicted for {np.sum(src == 'sun')} images", flush=True)
    Pc = P - off[:, None, None, None]
    ref, nmem, spread = fc.reference(Pc, cand)
    dep = fc.departure(Pc, ref)
    print(f"reference: {np.isfinite(ref[0]).sum()} cells, median members {np.median(nmem[nmem > 0]):.0f}", flush=True)

    thr, caught, kept, lab = choose_threshold(d, Pc, cand)

    L = landsat_inputs()
    curve, mL, nL = fc.sensor_curve(L["P"], ref)
    aL, bL = fc.fit_sun(mL, L["sun"])
    omL = fc.OffsetModel(aL, bL)
    offL, srcL = omL.choose(mL, nL, L["sun"])
    depL = fc.departure(L["P"] - curve[None, :, None, None] - offL[:, None, None, None], ref)
    print(f"Landsat: band curve {np.round(curve, 3)}; sun fit {aL:+.3f} {bL:+.3f} log10(cot elev)", flush=True)

    np.savez_compressed(R / "classify.npz", dep_s2=dep.astype("float32"), dep_landsat=depL.astype("float32"),
                        ref=ref, nmem=nmem, threshold=thr, names_s2=np.array(d["names"]),
                        names_landsat=np.array(L["names"]), offset_s2=off, offset_landsat=offL,
                        landsat_curve=curve, sun_fit_s2=(a, b), sun_fit_landsat=(aL, bL),
                        transform=d["transform"], thresholds=TS, cloud_caught=caught, clear_kept=kept)
    rows = []
    for sensor, names, dates, sun, o, s_, nc, dp in [
            ("Sentinel-2", d["names"], d["dates"], d["sun"], off, src, n_clear, dep),
            ("Landsat 8", L["names"], L["dates"], L["sun"], offL, srcL, nL, depL)]:
        for i, nm in enumerate(names):
            ok = np.isfinite(dp[i])
            rows.append(dict(sensor=sensor, name=nm, date=pd.Timestamp(dates[i]).date(), sun_el=sun[i],
                             offset=o[i], offset_from=s_[i], n_shape_clear=int(nc[i]), cells=int(ok.sum()),
                             clear_share=np.mean(dp[i][ok] < thr) if ok.sum() > 50 else np.nan))
    pd.DataFrame(rows).to_csv(R / "summary.csv", index=False, float_format="%.4f")
    figures(d, L, dep, depL, thr, caught, kept, lab)
    print("wrote", R)


def figures(d, L, dep, depL, thr, caught, kept, lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fft_stack_figures import EXT, km_axes, tif
    from vouch_gui import read_gray

    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    ax.plot(TS, caught, color="#d10d8c", lw=2, label="cloudy labels caught (departure >= t)")
    ax.plot(TS, kept, color="#1baf7a", lw=2, label="clear labels kept (departure < t)")
    ax.axvline(thr, color="#0b0b0b", lw=1, label=f"chosen threshold {thr:.2f}")
    ax.set_xlabel("departure threshold t (RMS log10)")
    ax.set_ylabel("share of labelled cells (images weighted equally)")
    ax.set_ylim(0, 1.02)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Threshold from the hand labels ({lab.name.nunique()} images, each held out of the reference)")
    fig.savefig(R / "threshold.png", dpi=100)
    plt.close(fig)

    sel = [("Sentinel-2", nm) for nm in ["S2B 20191228T14", "S2B 20200106T14", "S2B 20200316T14", "S2B 20201022T14"]]
    sel += [("Landsat 8", nm) for nm in ["LC08 2019-10-24 p231", "LC08 2019-11-09 p231", "LC08 2019-12-27 p231"]]
    inv = pd.read_csv(LANDSAT_INV).set_index("key")
    fig, axs = plt.subplots(len(sel), 2, figsize=(13, 5.6 * len(sel)), layout="constrained")
    for r, (sensor, nm) in enumerate(sel):
        if sensor == "Sentinel-2":
            i = d["names"].index(nm)
            a, e, lo, hi = read_gray(tif(nm))
            dp = dep[i]
        else:
            i = L["names"].index(nm)
            a, e, lo, hi = read_gray(inv.loc[nm, "file"])
            dp = depL[i]
        e = tuple(x / 1e3 for x in e)
        axs[r, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=e)
        axs[r, 0].set_title(nm)
        axs[r, 1].set_facecolor("#e1e0d9")
        m = axs[r, 1].imshow(dp, extent=EXT, cmap="inferno", vmin=0, vmax=2 * thr, interpolation="nearest")
        axs[r, 1].contour(np.nan_to_num(dp, nan=0) >= thr, levels=[0.5], colors="#00e5ff", linewidths=0.8,
                          extent=EXT, origin="upper")
        ok = np.isfinite(dp)
        axs[r, 1].set_title(f"departure; cyan = cloud edge ({thr:.2f}); clear {np.mean(dp[ok] < thr):.2f}")
        for ax in axs[r]:
            ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
            km_axes(ax)
    fig.colorbar(m, ax=axs[:, 1], shrink=0.3, label="departure (RMS log10)")
    fig.suptitle("FFT cloud classifier: pooled reference, scene offsets, 7.68 km windows", fontsize=16)
    fig.savefig(R / "maps.png", dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    main()
