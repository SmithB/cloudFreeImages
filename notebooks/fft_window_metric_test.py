"""Does a larger FFT window, or a scale-insensitive comparison, separate cloud better?

Run from notebooks/ after fft_stack_classify.py:
    python fft_window_metric_test.py spectra     # band powers for N_LW = 16, 32, 64 (slow, ~once)
    python fft_window_metric_test.py evaluate    # references, departures, scores, figures

Windows: N_LW = 16 (current: 1.92 km window, bands 120 m .. 1.92 km), 32 (3.84 km,
adds 1.92-3.84 km) and 64 (7.68 km, adds 3.84-7.68 km).  All on the current 480 m
grid (output spacing 8 px), so every cell lines up with classify.npz.  "first 4"
uses only the 120 m .. 1.92 km bands of a larger window, to separate the effect of
the longer wavelengths from that of averaging over a larger window.

Metrics, applied to both the reference clustering and the departure:
- rms:   RMS over bands of (spectrum - reference), as now.
- shape: the same after removing each spectrum's mean over bands, i.e. a uniform
         vertical shift (a change in overall texture contrast) costs nothing.
- (offset, the mean over bands of spectrum - reference, is reported separately.)

References are the unfiltered per-season ones (every image is a candidate), so
the ITS_LIVE comparison is not circular.  Scores:
- AUC of departure, ITS_LIVE-clear (il >= 0.5) vs not (il < 0.5) cells, per season,
  on cells valid in every configuration.
- AUC on the hand labels (manual_vouch.npz): vetoed cells vs hand-vouched and
  un-vetoed ITS_LIVE-vouched cells of the labelled images, each image held out of
  its own reference.

Writes results/fft_window_test/ (spectra_*.npz and departures.npz are gitignored).
"""
import glob
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from cloudFreeImages.fftspectra import band_power, output_transform
from fft_stack_classify import EPOCH, departure, reference

R0 = Path("results/spectral_fft")
R = Path("results/fft_window_test")
DEC = 8                                  # output spacing, px (480 m), as for N_LW = 16
NLW = [16, 32, 64]
CONFIGS = [(16, None), (32, None), (32, 4), (64, None), (64, 4)]     # (N_LW, bands kept: None = all)
METRICS = ["rms", "shape"]


# ------------------------------------------------------------------ spectra
def one(args):
    path, n_lw = args
    with rasterio.open(path) as src:
        img = src.read(1).astype("float32")
        T = src.transform
    P, g = band_power(img, n_lw, take_log=True, nodata=0, dec=DEC,
                      rows_per_block=max(1, 32 * 16 ** 2 // n_lw ** 2))
    return P, T, g


def spectra(n_lw):
    files = sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))
    with ProcessPoolExecutor(3) as pool:
        res = list(pool.map(one, [(f, n_lw) for f in files]))
    names = [Path(p).name.replace("_B04_60m.tif", "").replace("_", " ") for p in files]
    T, g = res[0][1], res[0][2]
    P = np.stack([r[0] for r in res])
    np.savez_compressed(R / f"spectra_nlw{n_lw}.npz", P=P, names=np.array(names),
                        transform=np.array(tuple(output_transform(T, g))[:6]), scales_m=g.scales * T.a)
    print(f"N_LW {n_lw}: {P.shape} -> {R / f'spectra_nlw{n_lw}.npz'}", flush=True)


# ------------------------------------------------------------------ classification
def advect(P, dates, vx, vy, cell):
    """Move each image's band powers to the epoch, as fft_stack_classify.advect (cached velocity)."""
    n, nb, ny, nx = P.shape
    R_, C_ = np.mgrid[0:ny, 0:nx].astype("float32")
    out = np.full_like(P, np.nan)
    for i in range(n):
        dt = (dates[i] - EPOCH).total_seconds() / (365.25 * 86400)
        coords = [R_ - vy * dt / cell, C_ + vx * dt / cell]
        ok = np.isfinite(P[i]).all(0)
        okw = ndi.map_coordinates(ok.astype("float32"), coords, order=1, cval=0) > 0.99
        for b in range(nb):
            out[i, b] = ndi.map_coordinates(np.nan_to_num(P[i, b]), coords, order=1, cval=0)
        out[i][:, ~okw] = np.nan
    return out


def as_metric(P, metric):
    return P - np.nanmean(P, 1, keepdims=True) if metric == "shape" else P


def season_refs(P, sidx, cand):
    """Per-season reference and every image's departure."""
    nseas = sidx.max() + 1
    ref = np.full((nseas,) + P.shape[1:], np.nan, "float32")
    dep = np.full((P.shape[0],) + P.shape[2:], np.nan, "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s in range(nseas):
            ii = sidx == s
            ref[s], _, _ = reference(P[ii], cand[ii])
            dep[ii] = departure(P[ii], ref[s])
    return ref, dep


def held_out_dep(P, sidx, cand, i, cells):
    """Departure of image i at *cells* from its season's reference rebuilt without image i."""
    ii = np.flatnonzero(sidx == sidx[i])
    r, c = np.nonzero(cells)
    Ps = P[ii][:, :, r, c][:, :, None, :]
    cs = cand[ii][:, r, c][:, None, :].copy()
    cs[ii == i] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref, _, _ = reference(Ps, cs)
    out = np.full(cells.shape, np.nan, "float32")
    out[r, c] = departure(Ps[ii == i], ref)[0, 0]
    return out


def auc(pos, neg):
    """P(departure of a cloudy cell > departure of a clear one), by ranks."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 50 or len(neg) < 50:
        return np.nan
    from scipy.stats import rankdata
    rk = rankdata(np.r_[pos, neg])
    return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def evaluate():
    c = np.load(R0 / "classify.npz", allow_pickle=True)
    names, dates, il = list(c["names"]), pd.DatetimeIndex(c["dates"]), c["il"]
    season = c["season"]
    seasons = sorted(set(season))
    sidx = np.searchsorted(seasons, season)
    v = np.load(R0 / "velocity_epoch.npz")
    cell = float(c["transform"][0])
    lab = np.load(R0 / "manual_vouch.npz", allow_pickle=True) if (R0 / "manual_vouch.npz").exists() else None

    Ps = {}
    for n_lw in NLW:
        s = np.load(R / f"spectra_nlw{n_lw}.npz", allow_pickle=True)
        assert list(s["names"]) == names and np.allclose(s["transform"], c["transform"]), n_lw
        Ps[n_lw] = advect(s["P"], dates, v["vx"], v["vy"], cell)
        print(f"N_LW {n_lw}: advected, bands {s['scales_m']}", flush=True)
    common = np.logical_and.reduce([np.isfinite(P).all(1) for P in Ps.values()])
    print(f"cells valid in every window: {common.sum() / np.isfinite(Ps[16]).all(1).sum():.3f} of the N_LW 16 ones")

    rows, deps, offsets = [], {}, {}
    for n_lw, keep in CONFIGS:
        P0 = Ps[n_lw] if keep is None else Ps[n_lw][:, :keep]
        P0 = np.where(common[:, None], P0, np.nan)
        cand = np.isfinite(P0).all(1)
        for metric in METRICS:
            tag = f"{n_lw}{'' if keep is None else f'/{keep}b'} {metric}"
            P = as_metric(P0, metric)
            ref, dep = season_refs(P, sidx, cand)
            deps[tag] = dep
            if metric == "rms":                  # mean offset from the same (rms) reference
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    offsets[tag.split()[0]] = np.nanmean(P0 - ref[sidx], 1)
            row = dict(config=tag, window_km=2 * n_lw * 0.06, bands=P0.shape[1], metric=metric)
            for s, yr in enumerate(seasons):
                ii = sidx == s
                row[f"auc_il_{yr}"] = auc(dep[ii][il[ii] < 0.5], dep[ii][il[ii] >= 0.5])
            row["auc_il_all"] = auc(dep[il < 0.5], dep[il >= 0.5])
            # hand labels, each labelled image held out of its own reference
            if lab is not None:
                pos, neg = [], []
                for nm, hand, veto in zip(lab["names"], lab["vouched"], lab["veto"]):
                    i = names.index(nm)
                    clear = (hand | ((il[i] >= 0.5) & ~veto)) & cand[i]
                    d = held_out_dep(P, sidx, cand, i, (veto | clear) & cand[i])
                    pos.append(d[veto & cand[i]])
                    neg.append(d[clear])
                row["auc_hand"] = auc(np.concatenate(pos), np.concatenate(neg))
                row["n_veto"], row["n_clear"] = sum(map(len, pos)), sum(map(len, neg))
            rows.append(row)
            print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(R / "scores.csv", index=False, float_format="%.4f")
    np.savez_compressed(R / "departures.npz", common=common, **{k.replace(" ", "_").replace("/", "_"): d
                                                                  for k, d in deps.items()},
                        **{f"offset_{k.replace('/', '_')}": o for k, o in offsets.items()})
    print(res.round(3).to_string(index=False))


# ------------------------------------------------------------------ figures
SHOW = ["16 rms", "16 shape", "64 rms", "64 shape"]


def figures(sel=("S2A 20180111T14", "S2B 20200106T14", "S2B 20191228T14", "S2B 20201111T14")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fft_stack_figures import EXT, km_axes, tif
    from vouch_gui import THR, read_gray

    c = np.load(R0 / "classify.npz", allow_pickle=True)
    names = list(c["names"])
    D = np.load(R / "departures.npz")
    res = pd.read_csv(R / "scores.csv")

    # --- scores -----------------------------------------------------------
    cols = [k for k in res.columns if k.startswith("auc_")]
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    x = np.arange(len(cols))
    w = 0.8 / len(res)
    for k, r in res.iterrows():
        ax.bar(x + (k - len(res) / 2 + 0.5) * w, r[cols].astype(float), w * 0.92,
               color=plt.get_cmap("tab20")(k), label=r.config)
    ax.set_xticks(x, [c_.replace("auc_", "").replace("il_", "ITS_LIVE ").replace("hand", "hand labels")
                      for c_ in cols])
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("AUC (cloudy departs more than clear)")
    ax.legend(ncol=2, frameon=False, fontsize=10, title="N_LW [/bands kept] metric")
    ax.grid(axis="y", color="#e1e0d9")
    ax.set_title("Separation of cloudy from clear cells by window size and metric "
                 "(unfiltered per-season reference)")
    fig.savefig(R / "scores.png", dpi=90)
    plt.close(fig)

    # --- departure maps -----------------------------------------------------
    lab = np.load(R0 / "manual_vouch.npz", allow_pickle=True) if (R0 / "manual_vouch.npz").exists() else None
    fig, axs = plt.subplots(len(sel), 1 + len(SHOW), figsize=(5.4 * (1 + len(SHOW)), 5 * len(sel)),
                            layout="constrained", squeeze=False)
    for r, nm in enumerate(sel):
        i = names.index(nm)
        a, e, lo, hi = read_gray(tif(nm))
        axs[r, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=tuple(x_ / 1e3 for x_ in e))
        axs[r, 0].set_title(nm)
        for k, tag in enumerate(SHOW, 1):
            d = D[tag.replace(" ", "_")][i]
            ok = np.isfinite(d)
            m = axs[r, k].imshow(d, extent=EXT, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
            axs[r, k].set_facecolor("#e1e0d9")
            axs[r, k].set_title(f"N_LW {tag}: clean (<{THR}) {np.mean(d[ok] < THR):.2f}")
            if lab is not None and nm in list(lab["names"]):
                vt = lab["veto"][list(lab["names"]).index(nm)]
                axs[r, k].contour(vt, levels=[0.5], colors="#00e5ff", linewidths=0.8, extent=EXT, origin="upper")
        for ax in axs[r]:
            km_axes(ax)
    fig.colorbar(m, ax=axs[:, -1], shrink=0.5, label="departure")
    fig.suptitle("Departure maps (epoch grid; cyan = your vetoes).  rms = current metric; "
                 "shape = vertical shift removed", fontsize=16)
    fig.savefig(R / "maps.png", dpi=75)
    plt.close(fig)
    print("figures written to", R)


if __name__ == "__main__":
    R.mkdir(parents=True, exist_ok=True)
    if "spectra" in sys.argv[1:]:
        for n in NLW:
            spectra(n)
    if "evaluate" in sys.argv[1:]:
        evaluate()
    if "evaluate" in sys.argv[1:] or "figures" in sys.argv[1:]:
        figures()
