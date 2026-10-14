"""Landsat 8/9 image history of the PIG FFT grid, cloud-masked by the FFT classifier, as an .mp4.

Run from notebooks/ after landsat_history_download.py (which fills the cache)
and fft_cloud_classify.py:
    python fft_landsat_history.py [workers] [--per-path]

Each overpass's red band (TOA reflectance) is averaged onto the 60 m Sentinel-2
grid and turned into seam-repaired 7.68 km spectra, exactly as Landsat is in
fft_cloud_classify.py.  It is classified against the pooled Sentinel-2
reference in results/fft_cloud/classify.npz at that run's threshold, after a
band curve and a sun fit of the scene offset measured per sensor (Landsat 8 and
Landsat 9 separately).

That pooled reference describes the surface in 2018-21, and near the ice front
the surface changes enough over the years that it stops fitting: in very clear
overpasses the lower-left corner's departure is lowest in 2020 and rises in both
directions in time.  So each descending overpass is then compared with a
seasonal reference instead (seasonal): one built from the overpasses at least
REF_CLEAR clear under the pooled test, in its own season and SEASON_WINDOW
seasons either side, leaving the overpass itself out.  Its threshold is the one
that best reproduces the label-chosen pooled test on cells where that test is
stable (matched_threshold).  Ascending overpasses, and cells with too few
candidates, keep the pooled test.

Movies, one frame per overpass in time order: history.mp4 has the descending
paths (local morning, sun from the upper left of the map), history_ascending.mp4
the ascending ones (ASCENDING: local midnight in midsummer, sun from the right);
--per-path adds history_pNNN.mp4 for each descending path.  Each frame shows:
  left   the image history: each overpass's cloud-free cells are written on top
         of everything before them, after a binary opening with a 10 km disk
         (MIN_PATCH_KM) so that small islands of clear sky are not pasted in;
         overpasses with nothing left are not shown.  The date is stamped in the
         corner.  Each image is normalised on its own, not matched to the
         canvas (wallis): its local mean over a ~2 km Gaussian window of its
         cloud-free pixels is removed, and it is divided by half the local
         standard deviation plus half the image's median local standard
         deviation.  Brightness and contrast relative to older images
         vary within a frame by far more than between frames (sun azimuth
         changes the shading), so one gain and offset per frame cannot match
         them, and chaining frames to the canvas lets the contrast drift.
  right  the overpass's spectra as colour: red = 3.84 km band, green = the
         middle of the six octaves (mean log power of 480 m and 960 m, i.e.
         ~680 m), blue = 120 m.  The sensor band curve and the sun-predicted
         offset are removed, then one stretch is shared by all three bands and
         all frames.  Cells that failed the spectral test are veiled, cells
         that passed but lie in patches narrower than 10 km are half veiled, and
         the area written to the history is outlined in white.

Writes results/landsat_history/: cache/ (per-overpass spectra + 120 m image,
gitignored), classify.npz (gitignored), summary.csv, the movies.
"""
import glob
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cloudFreeImages import fftcloud as fc

R = Path("results/landsat_history")
CACHE = R / "cache"
FILES = "downloads/landsat_history/*_B4.tif"
INVENTORY = Path("results/landsat_history_inventory.csv")
CLASSIFY = Path("results/fft_cloud/classify.npz")
ROI_XY = (-1580e3, -260e3)
N_LW = 64
DISP = 2           # display pixels are DISP x 60 m
RGB_BANDS = {"R": [5], "G": [2, 3], "B": [0]}
FPS = 8
WALLIS_SIGMA = 16  # display pixels (120 m): ~2 km Gaussian for the local mean and sd
WALLIS_C = 0.5     # share of the local sd in the divisor; the rest is the image's median local sd
WALLIS_GAIN = 0.15  # display units per divisor sd: about +-3.3 sd spans black to white
MIN_PATCH_KM = 10  # cloud-free patches narrower than this are not written to the history (binary opening)
# Ascending (night-side) paths, imaged near local midnight in Dec-Jan: the sun is ~9 deg up and lights
# the ROI from ~110 deg away from the descending paths' direction, so they get their own movie.
ASCENDING = [154, 160]
# Per-season references: near the ice front the surface changes over the years, and the pooled Sentinel-2
# reference (2018-21) no longer fits it, so each descending overpass is also compared with a reference built
# from the history's own very clear descending overpasses of its season and the neighbouring ones.
SEASON_WINDOW = 1  # seasons either side that contribute to a season's reference
REF_CLEAR = 0.8    # share of cells passing the pooled-reference test an overpass needs to contribute
STABLE_FAIL = 0.05  # cells failing the pooled test in fewer of the very clear overpasses than this are "stable"
TS = np.round(np.arange(0.05, 1.501, 0.01), 2)


def s2_grid():
    import rasterio
    with rasterio.open(sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))[0]) as g:
        return g.transform, g.shape, g.crs


def key_of(path):
    """'LC08_233-113_233-114_20150301_B4.tif' -> 'LC08 2015-03-01 p233' (the inventory key)."""
    parts = Path(path).name.split("_")
    date = next(x for x in parts if len(x) == 8 and x.isdigit())
    return f"{parts[0]} {date[:4]}-{date[4:6]}-{date[6:]} p{int(parts[1].split('-')[0]):03d}"


def one(path):
    """Spectra on the 480 m cells and a DISP x 60 m display image, cached per overpass."""
    out_f = CACHE / (key_of(path).replace(" ", "_") + ".npz")
    if out_f.exists():
        return str(out_f)
    import rasterio
    from rasterio.warp import Resampling, reproject
    dst_T, shape, crs = s2_grid()
    with rasterio.open(path) as src:
        dn = src.read(1).astype("float32")
        refl = np.where(dn > 0, 2e-5 * dn - 0.1, np.nan).astype("float32")
        img = np.full(shape, np.nan, "float32")
        reproject(refl, img, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=dst_T, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    P = fc.spectra(np.where(np.isfinite(img) & (img > 0), img, 0), N_LW)[0]
    ny, nx = (shape[0] // DISP) * DISP, (shape[1] // DISP) * DISP
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        disp = np.nanmean(img[:ny, :nx].reshape(ny // DISP, DISP, nx // DISP, DISP), (1, 3))
    # Write under a temporary name: a write cut short (full disk, killed worker)
    # would otherwise leave a truncated .npz that later runs skip as done.
    tmp = out_f.with_suffix(".part.npz")
    np.savez_compressed(tmp, P=P.astype("float32"), disp=disp.astype("float16"))
    tmp.replace(out_f)
    return str(out_f)


def inputs(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(INVENTORY).set_index("key")
    # 30 m bands kept on disk from before the downloader built the cache itself.
    use = inv.index[inv.use]
    files = [f for f in glob.glob(FILES) if key_of(f) in use]
    if files:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(one, files, chunksize=4))
    cached = sorted(str(c) for c in CACHE.glob("*.npz") if c.stem.replace("_", " ") in use)
    keys = [Path(c).stem.replace("_", " ") for c in cached]
    print(f"{len(cached)} overpasses cached", flush=True)
    meta = inv.loc[keys].reset_index()
    meta["date"] = pd.to_datetime(meta.date, utc=True, format="ISO8601")
    order = np.argsort(meta.date.values, kind="stable")
    meta = meta.iloc[order].reset_index(drop=True)
    cached = [cached[i] for i in order]
    P = None
    for i, c in enumerate(cached):                             # filled in place: np.stack holds two copies
        p = np.load(c)["P"]
        if P is None:
            P = np.empty((len(cached),) + p.shape, p.dtype)
        P[i] = p
    return meta, cached, P


def classify(meta, P):
    k = np.load(CLASSIFY)
    ref, thr = k["ref"], float(k["threshold"])
    sun = fc.solar_elevation(meta.date.values, *ROI_XY)
    off = np.full(len(P), np.nan); src = np.empty(len(P), object); pred = np.full(len(P), np.nan)
    nclr = np.zeros(len(P), int); curves = {}; fits = {}
    for sensor in sorted(meta.sensor.unique()):
        s = np.flatnonzero(meta.sensor.values == sensor)
        curve, m, n = fc.sensor_curve(P[s], ref)
        a, b = fc.fit_sun(m, sun[s])
        om = fc.OffsetModel(a, b)
        off[s], src[s] = om.choose(m, n, sun[s])
        pred[s], nclr[s] = om.predict(sun[s]), n
        curves[sensor], fits[sensor] = curve, (a, b)
        print(f"{sensor}: {len(s)} overpasses; band curve {np.round(curve, 3)}; "
              f"sun fit {a:+.3f} {b:+.3f} log10(cot elev); measured offsets for {np.sum(src[s] == 'measured')}",
              flush=True)
    curve = np.stack([curves[s] for s in meta.sensor])
    dep = np.empty(P.shape[:1] + P.shape[2:], "float32")
    for i in range(len(P)):                                   # one at a time keeps memory flat
        dep[i] = fc.departure(P[i] - curve[i][:, None, None] - off[i], ref)
    C = dict(dep=dep, thr=thr, sun=sun, off=off, src=src, pred=pred, n_shape_clear=nclr, curve=curve,
             curves=curves, fits=fits, ref=ref, transform=k["transform"])
    dep_s, build = seasonal(meta, P, C)
    thr_s, agree = matched_threshold(dep, thr, dep_s, build)
    print(f"seasonal references: {len(build)} contributing overpasses; threshold {thr_s:.2f} reproduces the "
          f"pooled test on {agree['stable_cells']} stable cells for {agree['agree_cloudy']:.1%} of its cloudy "
          f"and {agree['agree_clear']:.1%} of its clear cells", flush=True)
    has = np.isfinite(dep)
    clear = has & np.where(np.isfinite(dep_s), dep_s < thr_s, dep < thr)
    C.update(dep_s=dep_s, thr_s=thr_s, build=build, clear=clear,
             share_pooled=(has & (dep < thr)).sum((1, 2)) / np.maximum(has.sum((1, 2)), 1))
    return C


def seasons(dates):
    """Southern summer of each date (July-June), labelled by the year of its January."""
    t = pd.DatetimeIndex(dates)
    return np.asarray(t.year + (t.month >= 7))


def seasonal(meta, P, C):
    """Departure of each descending overpass from a reference of its own and the neighbouring seasons.

    The reference for season s is built (fc.reference) from the offset- and
    curve-corrected spectra of the descending overpasses within SEASON_WINDOW
    seasons whose pooled-reference clear share is at least REF_CLEAR; every one
    of their cells is a candidate, and the tight-cluster rule keeps out the
    few cloudy ones.  An overpass that contributes is compared with a reference
    rebuilt without it.  NaN for ascending overpasses and for cells with fewer
    than fc.MIN_CAND candidates.
    """
    has = np.isfinite(C["dep"])
    share = (has & (C["dep"] < C["thr"])).sum((1, 2)) / np.maximum(has.sum((1, 2)), 1)
    season = seasons(meta.date)
    desc = ~np.isin(meta.path.astype(int), ASCENDING)
    build = np.flatnonzero(desc & (share >= REF_CLEAR))

    def q(i):
        return (P[i] - C["curve"][i][:, None, None] - C["off"][i]).astype("float32")

    Qb = {i: q(i) for i in build}
    dep = np.full(C["dep"].shape, np.nan, "float32")
    for s in np.unique(season[desc]):
        win = [i for i in build if abs(season[i] - s) <= SEASON_WINDOW]
        Q = np.stack([Qb[i] for i in win])
        cand = np.isfinite(Q).all(1)
        ref = fc.reference(Q, cand)[0]
        this = np.flatnonzero(desc & (season == s))
        for i in this:
            r = ref
            if i in Qb:
                c = cand.copy()
                c[win.index(i)] = False
                r = fc.reference(Q, c)[0]
            dep[i] = fc.departure(Qb[i] if i in Qb else q(i), r)
        print(f"  season {s}: reference from {len(win)} overpasses, {len(this)} compared", flush=True)
    return dep, build


def matched_threshold(dep0, thr0, dep, build):
    """Threshold on the seasonal departures that best reproduces the pooled test where that test is stable.

    Stable cells fail the pooled test in fewer than STABLE_FAIL of the very clear
    (contributing) overpasses, so there the label-chosen pooled test can be
    trusted; the threshold maximises balanced agreement with it there.
    """
    v = dep0[build]
    fail = np.sum(np.isfinite(v) & (v >= thr0), 0) / np.maximum(np.isfinite(v).sum(0), 1)
    stable = fail < STABLE_FAIL
    a, b = dep0[:, stable], dep[:, stable]
    ok = np.isfinite(a) & np.isfinite(b)
    edges = np.concatenate([[-np.inf], TS, [np.inf]])
    hc = np.histogram(b[ok & (a >= thr0)], edges)[0]
    hk = np.histogram(b[ok & (a < thr0)], edges)[0]
    caught = 1 - np.cumsum(hc)[:-1] / hc.sum()           # pooled-cloudy cells at or above each threshold
    kept = np.cumsum(hk)[:-1] / hk.sum()                 # pooled-clear cells below it
    j = int(np.argmax(caught + kept))
    return float(TS[j]), dict(stable_cells=int(stable.sum()), agree_cloudy=float(caught[j]),
                              agree_clear=float(kept[j]))


def cell_index(disp_shape, T_cells):
    """Row/col of the 480 m cell under each display pixel (-1 outside)."""
    dst_T, _, _ = s2_grid()
    ny, nx = disp_shape
    xs = dst_T.c + (np.arange(nx) + 0.5) * dst_T.a * DISP
    ys = dst_T.f + (np.arange(ny) + 0.5) * dst_T.e * DISP
    c = np.floor((xs - T_cells[2]) / T_cells[0]).astype(int)
    r = np.floor((ys - T_cells[5]) / T_cells[4]).astype(int)
    return r, c


def opened(clear_i, cell_m):
    """Cloud-free cells left by a binary opening with a MIN_PATCH_KM-wide disk."""
    from scipy.ndimage import binary_opening
    rad = MIN_PATCH_KM * 1e3 / cell_m / 2
    k = int(rad)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return binary_opening(clear_i, structure=yy ** 2 + xx ** 2 <= rad ** 2)


def wallis(disp, m):
    """Display values (0.5 = local mean) for one image from its cloud-free pixels *m*."""
    from scipy.ndimage import gaussian_filter
    w = m.astype("float32")
    x = np.where(m, disp, 0).astype("float32")
    W = np.maximum(gaussian_filter(w, WALLIS_SIGMA, mode="constant"), 1e-6)
    mu = gaussian_filter(x, WALLIS_SIGMA, mode="constant") / W
    sd = np.sqrt(np.maximum(gaussian_filter(x * x, WALLIS_SIGMA, mode="constant") / W - mu ** 2, 1e-10))
    div = WALLIS_C * sd + (1 - WALLIS_C) * np.median(sd[m])
    return 0.5 + WALLIS_GAIN * (disp - mu) / div


def rgb_of(P_i, curve_i, pred_i):
    Q = P_i - curve_i[:, None, None] - pred_i
    return np.stack([Q[RGB_BANDS[ch]].mean(0) for ch in "RGB"], -1)


def stretches(meta, cached, C):
    """Per-image centre (median of clear pixels) and width (constant x 10**(pred/2)); shared RGB limits."""
    T = C["transform"]
    clear = C["clear"]
    r = c = None
    centre = np.full(len(meta), np.nan); spread = np.full(len(meta), np.nan); share = np.zeros(len(meta))
    kept = np.stack([opened(cl, T[0]) for cl in clear])
    rng = np.random.default_rng(0)
    rgb_sample = []
    for i, f in enumerate(cached):
        z = np.load(f)
        disp = z["disp"].astype("float32")
        if r is None:
            r, c = cell_index(disp.shape, T)
            okr, okc = (r >= 0) & (r < clear.shape[1]), (c >= 0) & (c < clear.shape[2])
        m = np.zeros(disp.shape, bool)
        m[np.ix_(okr, okc)] = clear[i][np.ix_(r[okr], c[okc])]
        m &= np.isfinite(disp)
        has = np.isfinite(C["dep"][i])
        share[i] = clear[i].sum() / max(has.sum(), 1)
        if m.sum() > 2000:
            v = disp[m]
            centre[i] = np.median(v)
            spread[i] = np.diff(np.percentile(v, [2, 98]))[0]
        q = rgb_of(z["P"], C["curve"][i], C["pred"][i]).reshape(-1, 3)
        q = q[np.isfinite(q).all(1)]
        if len(q):
            rgb_sample.append(q[rng.choice(len(q), min(len(q), 2000), replace=False)])
    amp = 10 ** (C["pred"] / 2)
    ok = np.isfinite(spread) & (share >= 0.2)
    w0 = float(np.median(spread[ok] / amp[ok]))
    lo, hi = np.percentile(np.concatenate(rgb_sample), [1, 99])
    print(f"display stretch: width = {w0:.4f} x 10**(offset/2) (from {ok.sum()} images >= 20% clear); "
          f"RGB log10 power {lo:.2f} .. {hi:.2f}", flush=True)
    kept_share = kept.sum((1, 2)) / np.maximum(np.isfinite(C["dep"]).sum((1, 2)), 1)
    return dict(centre=centre, width=w0 * amp, w0=w0, share=share, kept=kept, kept_share=kept_share,
                rgb_lim=(lo, hi), r=r, c=c, okr=okr, okc=okc)


def movie(meta, cached, C, S, sel, out, label):
    """Render the overpasses *sel* (indices, time order) to *out*, skipping those with nothing kept."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    import subprocess
    ff = shutil.which("ffmpeg")
    # The hub image's ffmpeg is on PATH but cannot load libx264; check it runs.
    if ff is None or subprocess.run([ff, "-version"], capture_output=True).returncode != 0:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    matplotlib.rcParams["animation.ffmpeg_path"] = ff

    dst_T, shape, _ = s2_grid()
    ext = (dst_T.c / 1e3, (dst_T.c + dst_T.a * shape[1]) / 1e3, (dst_T.f + dst_T.e * shape[0]) / 1e3, dst_T.f / 1e3)
    T = C["transform"]
    nyc, nxc = C["dep"].shape[1:]
    ext_c = (T[2] / 1e3, (T[2] + T[0] * nxc) / 1e3, (T[5] + T[4] * nyc) / 1e3, T[5] / 1e3)
    clear = C["clear"]
    r, c, okr, okc = S["r"], S["c"], S["okr"], S["okc"]
    lo, hi = S["rgb_lim"]
    kept = S["kept"]
    sel = [i for i in sel if kept[i].any()]
    if not sel:
        print(f"  {out.name}: no overpass has a patch >= {MIN_PATCH_KM} km", flush=True)
        return

    first = np.load(cached[sel[0]])["disp"]
    canvas = np.full(first.shape, np.nan, "float32")
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.6), dpi=100, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for ax in axs:
        ax.set_facecolor("#1a1a19")
        ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    im_l = axs[0].imshow(canvas, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    im_r = axs[1].imshow(np.zeros((nyc, nxc, 3)), extent=ext_c, interpolation="nearest")
    veil = axs[1].imshow(np.zeros((nyc, nxc, 4)), extent=ext_c, interpolation="nearest")
    xc = T[2] + (np.arange(nxc) + 0.5) * T[0]
    yc = T[5] + (np.arange(nyc) + 0.5) * T[4]
    outline = None
    axs[1].set_xlim(ext[0], ext[1]); axs[1].set_ylim(ext[2], ext[3]); axs[1].set_autoscale_on(False)
    axs[0].set_title(f"{label}: cloud-free patches \u2265 {MIN_PATCH_KM} km written over earlier images")
    stamp = axs[0].text(0.015, 0.985, "", transform=axs[0].transAxes, fontsize=26, weight="bold",
                        color="white", va="top", ha="left", family="monospace",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.7))
    axs[1].set_title(f"this overpass's spectra (sun-corrected log10 power {lo:.1f} .. {hi:.1f})\n"
                     "R = 3.84 km   G = ~680 m (480 + 960 m)   B = 120 m")
    sup = fig.suptitle("", fontsize=15)

    writer = FFMpegWriter(fps=FPS, bitrate=6000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), dpi=100):
        for n, i in enumerate(sel):
            z = np.load(cached[i])
            disp = z["disp"].astype("float32")
            m = np.zeros(disp.shape, bool)
            m[np.ix_(okr, okc)] = kept[i][np.ix_(r[okr], c[okc])]
            m &= np.isfinite(disp)
            canvas[m] = np.clip(wallis(disp, m)[m], 0, 1)
            im_l.set_data(canvas)
            rgb = (rgb_of(z["P"], C["curve"][i], C["pred"][i]) - lo) / (hi - lo)
            rgb = np.where(np.isfinite(rgb), np.clip(rgb, 0, 1), 0)
            im_r.set_data(rgb)
            v = np.zeros((nyc, nxc, 4))
            v[np.isfinite(C["dep"][i]) & ~clear[i], 3] = 0.6       # failed the spectral test
            v[clear[i] & ~kept[i], 3] = 0.3                        # passed, but in a patch < MIN_PATCH_KM
            veil.set_data(v)
            if outline is not None:
                outline.remove()
            outline = axs[1].contour(xc / 1e3, yc / 1e3, kept[i].astype(float), levels=[0.5],
                                     colors="white", linewidths=0.9)
            row = meta.iloc[i]
            stamp.set_text(f"{row.date:%Y-%m-%d}")
            sup.set_text(f"{row.date:%Y-%m-%d %H:%M}  {row.sensor}  path {int(str(row.path)):03d}  "
                         f"sun {C['sun'][i]:.1f}°  cloud-free {S['share'][i]:.0%}, "
                         f"{S['kept_share'][i]:.0%} in patches \u2265 {MIN_PATCH_KM} km")
            writer.grab_frame()
            if n % 100 == 0:
                print(f"  {out.name} frame {n}/{len(sel)}", flush=True)
    plt.close(fig)


def movie_sets(meta, per_path):
    """(file, frame indices, label) for each movie: descending and ascending passes apart, optionally per path."""
    path = meta.path.astype(int).values
    asc = np.isin(path, ASCENDING)
    sets = [("history.mp4", np.flatnonzero(~asc), "descending paths"),
            ("history_ascending.mp4", np.flatnonzero(asc), "ascending paths")]
    if per_path:
        sets += [(f"history_p{p:03d}.mp4", np.flatnonzero(path == p), f"path {p:03d}")
                 for p in sorted(set(path[~asc]))]
    return sets


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(args[0]) if args else 6
    R.mkdir(parents=True, exist_ok=True)
    meta, cached, P = inputs(workers)
    C = classify(meta, P)
    del P
    S = stretches(meta, cached, C)
    np.savez_compressed(R / "classify.npz", dep=C["dep"], threshold=C["thr"], keys=np.array(meta.key),
                        dep_seasonal=C["dep_s"], threshold_seasonal=C["thr_s"], contributed=C["build"],
                        clear=C["clear"],
                        offset=C["off"], offset_from=C["src"].astype(str), pred=C["pred"], curve=C["curve"],
                        transform=C["transform"], centre=S["centre"], width=S["width"], w0=S["w0"],
                        rgb_lim=S["rgb_lim"])
    pd.DataFrame(dict(key=meta.key, sensor=meta.sensor, date=meta.date, sun_el=C["sun"], offset=C["off"],
                      offset_from=C["src"], sun_offset=C["pred"], n_shape_clear=C["n_shape_clear"],
                      clear_share_pooled=C["share_pooled"], clear_share=S["share"], kept_share=S["kept_share"],
                      centre=S["centre"], width=S["width"])
                 ).to_csv(R / "summary.csv", index=False, float_format="%.4f")
    for name, sel, label in movie_sets(meta, "--per-path" in sys.argv):
        movie(meta, cached, C, S, sel, R / name, label)
        print("wrote", R / name, flush=True)


if __name__ == "__main__":
    main()
