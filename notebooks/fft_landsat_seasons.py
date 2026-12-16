"""Plot each season's Landsat reference and its clearest overpass.

Run from notebooks/ after fft_landsat_history.py (which writes classify.npz and
the per-overpass cache):
    python fft_landsat_seasons.py

For each season (July-June, labelled e.g. 2015-16) the reference is rebuilt as
fft_landsat_history.seasonal() builds it for the overpasses it compares: from
the contributing overpasses of that season and SEASON_WINDOW seasons either
side, with nothing left out.  It is shown in the movie's spectral colours
(red = 3.84 km, green = ~680 m, blue = 120 m) on the movie's colour scale.
The clearest overpass is the descending one of that season with the most cells
passing its test; its spectra are shown the same way, with the same band curve
and scene offset the test removes, and its red-band reflectance unmasked with
a 1-99 % stretch of its own.

Writes results/landsat_history/seasons/: season_YYYY.png (reference, the
clearest overpass's spectra, its image) per season, references.png and
clearest.png (all seasons side by side).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fft_landsat_history as h
from cloudFreeImages import fftcloud as fc

OUT = h.R / "seasons"
BG = "#1a1a19"


def label(s):
    return f"{s - 1}-{s % 100:02d}"


def load():
    k = np.load(h.R / "classify.npz", allow_pickle=True)
    meta = pd.read_csv(h.R / "summary.csv")
    assert list(meta.key) == list(k["keys"])
    meta["date"] = pd.to_datetime(meta.date, utc=True, format="ISO8601")
    meta["path"] = meta.key.str[-3:].astype(int)
    meta["season"] = h.seasons(meta.date)
    meta["n_clear"] = k["clear"].sum((1, 2))
    meta["dep_med"] = [np.nanmedian(d) if np.isfinite(d).any() else np.inf
                       for d in k["dep_seasonal"]]
    return meta, k


def spectra(meta, k, i):
    """Overpass i's spectra with the band curve and scene offset its test removes."""
    P = np.load(h.CACHE / (meta.key[i].replace(" ", "_") + ".npz"))["P"]
    return (P - k["curve"][i][:, None, None] - k["offset"][i]).astype("float32")


def rgb(Q, lim):
    lo, hi = lim
    x = (np.stack([Q[h.RGB_BANDS[ch]].mean(0) for ch in "RGB"], -1) - lo) / (hi - lo)
    return np.where(np.isfinite(x), np.clip(x, 0, 1), 0)


def image(meta, i):
    disp = np.load(h.CACHE / (meta.key[i].replace(" ", "_") + ".npz"))["disp"].astype("float32")
    lo, hi = np.nanpercentile(disp, [1, 99])
    return disp, lo, hi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, k = load()
    build = k["contributed"]
    lim = tuple(k["rgb_lim"])
    T = k["transform"]
    nyc, nxc = k["dep"].shape[1:]
    ext_c = (T[2] / 1e3, (T[2] + T[0] * nxc) / 1e3, (T[5] + T[4] * nyc) / 1e3, T[5] / 1e3)
    dst_T, shape, _ = h.s2_grid()
    ext = (dst_T.c / 1e3, (dst_T.c + dst_T.a * shape[1]) / 1e3,
           (dst_T.f + dst_T.e * shape[0]) / 1e3, dst_T.f / 1e3)
    desc = ~meta.path.isin(h.ASCENDING).values
    Qb = {i: spectra(meta, k, i) for i in build}
    season = meta.season.values
    rows = []
    for s in np.unique(season[desc]):
        win = [i for i in build if abs(season[i] - s) <= h.SEASON_WINDOW]
        Q = np.stack([Qb[i] for i in win])
        ref, n_mem, _ = fc.reference(Q, np.isfinite(Q).all(1))
        this = meta[desc & (season == s)]
        best = this.sort_values(["n_clear", "dep_med"], ascending=[False, True]).index[0]
        Qi = Qb[best] if best in Qb else spectra(meta, k, best)
        rows.append(dict(season=s, n_ref=len(win), seasons=sorted(set(season[win])), ref=rgb(ref, lim),
                         n_cells=int(np.isfinite(ref).all(0).sum()), best=best, spec=rgb(Qi, lim),
                         img=image(meta, best), contributed=best in Qb,
                         share=meta.clear_share[best], sun=meta.sun_el[best]))
        print(f"{label(s)}: reference from {len(win)} overpasses ({rows[-1]['n_cells']} cells); "
              f"clearest {meta.key[best]} ({meta.clear_share[best]:.0%} clear, sun {meta.sun_el[best]:.1f})",
              flush=True)

    def ref_title(r):
        a, b = r["seasons"][0], r["seasons"][-1]
        return f"{label(r['season'])} reference: {r['n_ref']} overpasses, {label(a)} to {label(b)}"

    def img_title(r):
        return (f"{meta.key[r['best']]}  {r['share']:.0%} clear, sun {r['sun']:.0f}°"
                + ("  (in the reference)" if r["contributed"] else ""))

    def show_rgb(ax, x):
        ax.imshow(x, extent=ext_c, interpolation="nearest")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])

    def show_img(ax, img):
        disp, lo, hi = img
        ax.imshow(disp, extent=ext, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")

    colours = (f"log10 power {lim[0]:.1f} .. {lim[1]:.1f}:  R = 3.84 km   G = ~680 m   B = 120 m")
    for r in rows:
        fig, axs = plt.subplots(1, 3, figsize=(22, 7), layout="constrained")
        for ax in axs:
            ax.set_facecolor(BG); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
        show_rgb(axs[0], r["ref"]); axs[0].set_title(ref_title(r))
        show_rgb(axs[1], r["spec"]); axs[1].set_title("its clearest overpass's spectra, unmasked")
        show_img(axs[2], r["img"]); axs[2].set_title(f"{img_title(r)}\nred-band reflectance, unmasked, 1-99% stretch")
        fig.suptitle(f"{label(r['season'])} season.  Spectra after the band curve and scene offset; {colours}",
                     fontsize=13)
        fig.savefig(OUT / f"season_{r['season']}.png", dpi=90)
        plt.close(fig)

    nc = 4
    nr = -(-len(rows) // nc)
    for name, show, title, head in [
            ("references.png", lambda ax, r: show_rgb(ax, r["ref"]), ref_title,
             f"Seasonal references.  {colours}"),
            ("clearest.png", lambda ax, r: show_img(ax, r["img"]), img_title,
             "Clearest descending overpass of each season, red-band reflectance, unmasked, 1-99% stretch each")]:
        fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.6 * nr), layout="constrained")
        for ax in axs.ravel():
            ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
        for ax, r in zip(axs.ravel(), rows):
            show(ax, r); ax.set_title(title(r), fontsize=10)
        for ax in axs.ravel()[len(rows):]:
            ax.set_axis_off()
        fig.suptitle(head, fontsize=14)
        fig.savefig(OUT / name, dpi=80)
        plt.close(fig)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
