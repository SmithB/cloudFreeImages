"""Landsat 8/9 image history of the PIG FFT grid, cloud-masked by the FFT classifier, as an .mp4.

Run from notebooks/ after landsat_history_download.py (which fills the cache)
and fft_cloud_classify.py:
    python fft_landsat_history.py [workers]

Each overpass's red band (TOA reflectance) is averaged onto the 60 m Sentinel-2
grid and turned into seam-repaired 7.68 km spectra, exactly as Landsat is in
fft_cloud_classify.py.  It is classified against the pooled Sentinel-2
reference in results/fft_cloud/classify.npz at that run's threshold, after a
band curve and a sun fit of the scene offset measured per sensor (Landsat 8 and
Landsat 9 separately).

Movie, one frame per overpass in time order:
  left   the image history: each overpass's cloud-free cells are written on top
         of everything before them.  Each image has its own stretch: centred on
         the median of its cloud-free pixels, with a width that follows the sun
         fit (texture power 10**offset, so amplitude 10**(offset / 2)) times one
         constant for the whole movie.
  right  the overpass's spectra as colour: red = 3.84 km band, green = the
         middle of the six octaves (mean log power of 480 m and 960 m, i.e.
         ~680 m), blue = 120 m.  The sensor band curve and the sun-predicted
         offset are removed, then one stretch is shared by all three bands and
         all frames.

Writes results/landsat_history/: cache/ (per-overpass spectra + 120 m image,
gitignored), classify.npz (gitignored), summary.csv, history.mp4.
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
    np.savez_compressed(out_f, P=P.astype("float32"), disp=disp.astype("float16"))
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
    P = np.stack([np.load(c)["P"] for c in cached])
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
    return dict(dep=dep, thr=thr, sun=sun, off=off, src=src, pred=pred, n_shape_clear=nclr, curve=curve,
                curves=curves, fits=fits, ref=ref, transform=k["transform"])


def cell_index(disp_shape, T_cells):
    """Row/col of the 480 m cell under each display pixel (-1 outside)."""
    dst_T, _, _ = s2_grid()
    ny, nx = disp_shape
    xs = dst_T.c + (np.arange(nx) + 0.5) * dst_T.a * DISP
    ys = dst_T.f + (np.arange(ny) + 0.5) * dst_T.e * DISP
    c = np.floor((xs - T_cells[2]) / T_cells[0]).astype(int)
    r = np.floor((ys - T_cells[5]) / T_cells[4]).astype(int)
    return r, c


def rgb_of(P_i, curve_i, pred_i):
    Q = P_i - curve_i[:, None, None] - pred_i
    return np.stack([Q[RGB_BANDS[ch]].mean(0) for ch in "RGB"], -1)


def stretches(meta, cached, C):
    """Per-image centre (median of clear pixels) and width (constant x 10**(pred/2)); shared RGB limits."""
    T = C["transform"]
    clear = np.isfinite(C["dep"]) & (C["dep"] < C["thr"])
    r = c = None
    centre = np.full(len(meta), np.nan); spread = np.full(len(meta), np.nan); share = np.zeros(len(meta))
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
    return dict(centre=centre, width=w0 * amp, w0=w0, share=share, rgb_lim=(lo, hi), r=r, c=c, okr=okr, okc=okc)


def movie(meta, cached, C, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    ff = shutil.which("ffmpeg")
    if ff is None:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    matplotlib.rcParams["animation.ffmpeg_path"] = ff

    dst_T, shape, _ = s2_grid()
    ext = (dst_T.c / 1e3, (dst_T.c + dst_T.a * shape[1]) / 1e3, (dst_T.f + dst_T.e * shape[0]) / 1e3, dst_T.f / 1e3)
    T = C["transform"]
    nyc, nxc = C["dep"].shape[1:]
    ext_c = (T[2] / 1e3, (T[2] + T[0] * nxc) / 1e3, (T[5] + T[4] * nyc) / 1e3, T[5] / 1e3)
    clear = np.isfinite(C["dep"]) & (C["dep"] < C["thr"])
    r, c, okr, okc = S["r"], S["c"], S["okr"], S["okc"]
    lo, hi = S["rgb_lim"]

    first = np.load(cached[0])["disp"]
    canvas = np.full(first.shape, np.nan, "float32")
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.6), dpi=100, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for ax in axs:
        ax.set_facecolor("#1a1a19")
        ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    im_l = axs[0].imshow(canvas, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    im_r = axs[1].imshow(np.zeros((nyc, nxc, 3)), extent=ext_c, interpolation="nearest")
    axs[1].set_xlim(ext[0], ext[1]); axs[1].set_ylim(ext[2], ext[3])
    axs[0].set_title("image history: cloud-free cells written over earlier images")
    axs[1].set_title(f"this overpass's spectra (sun-corrected log10 power {lo:.1f} .. {hi:.1f})\n"
                     "R = 3.84 km   G = ~680 m (480 + 960 m)   B = 120 m")
    sup = fig.suptitle("", fontsize=15)

    writer = FFMpegWriter(fps=FPS, bitrate=6000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(R / "history.mp4"), dpi=100):
        for i, f in enumerate(cached):
            z = np.load(f)
            if np.isfinite(S["centre"][i]):
                disp = z["disp"].astype("float32")
                m = np.zeros(disp.shape, bool)
                m[np.ix_(okr, okc)] = clear[i][np.ix_(r[okr], c[okc])]
                m &= np.isfinite(disp)
                canvas[m] = np.clip(0.5 + (disp[m] - S["centre"][i]) / S["width"][i], 0, 1)
                im_l.set_data(canvas)
            rgb = (rgb_of(z["P"], C["curve"][i], C["pred"][i]) - lo) / (hi - lo)
            rgb = np.where(np.isfinite(rgb), np.clip(rgb, 0, 1), 0)
            im_r.set_data(rgb)
            row = meta.iloc[i]
            sup.set_text(f"{row.date:%Y-%m-%d %H:%M}  {row.sensor}  path {int(str(row.path)):03d}  "
                         f"sun {C['sun'][i]:.1f}°  cloud-free {S['share'][i]:.0%}")
            writer.grab_frame()
            if i % 100 == 0:
                print(f"  frame {i}/{len(cached)}", flush=True)
    plt.close(fig)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    R.mkdir(parents=True, exist_ok=True)
    meta, cached, P = inputs(workers)
    C = classify(meta, P)
    del P
    S = stretches(meta, cached, C)
    np.savez_compressed(R / "classify.npz", dep=C["dep"], threshold=C["thr"], keys=np.array(meta.key),
                        offset=C["off"], offset_from=C["src"].astype(str), pred=C["pred"], curve=C["curve"],
                        transform=C["transform"], centre=S["centre"], width=S["width"], w0=S["w0"],
                        rgb_lim=S["rgb_lim"])
    pd.DataFrame(dict(key=meta.key, sensor=meta.sensor, date=meta.date, sun_el=C["sun"], offset=C["off"],
                      offset_from=C["src"], sun_offset=C["pred"], n_shape_clear=C["n_shape_clear"],
                      clear_share=S["share"], centre=S["centre"], width=S["width"])
                 ).to_csv(R / "summary.csv", index=False, float_format="%.4f")
    movie(meta, cached, C, S)
    print("wrote", R / "history.mp4")


if __name__ == "__main__":
    main()
