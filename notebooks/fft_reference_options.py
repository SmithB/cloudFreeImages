"""Three ways to improve the FFT clear-sky reference (Sentinel-2, 7.68 km windows).

Run from notebooks/ after fft_window_metric_test.py spectra:
    python fft_reference_options.py offsets     # 1. scene-wide offset and sun elevation
    python fft_reference_options.py landsat     # 2. Landsat 8 2019-20 spectra on the S2 grid
    python fft_reference_options.py pooled      # 3. references shared between seasons
    python fft_reference_options.py score       # all variants scored as in fft_window_metric_test

1. Scene offset.  A spectrum's mean departure over bands (its "offset") moves the
   whole spectrum up or down.  Per image, the scene offset is the median offset of
   its clearest cells (shape departure < SHAPE_CLEAR); subtracting it from every
   cell before building the reference and scoring removes any scene-wide change in
   texture contrast (sun elevation, haze over the whole scene) while keeping a
   local one (cloud over part of it).  Iterated, since the reference moves too.
2. Landsat.  The 30 m red-band mosaics are averaged to the S2 60 m grid and run
   through the same 7.68 km FFT, so the two sensors differ only in response.  The
   per-band Landsat - S2 difference over clear cells (a curve in wavelength) is
   removed before pooling the 2019-20 images.
3. Pooled reference.  One reference from all four seasons, either advected to the
   epoch (features moving with the ice) or fixed in space (no advection; shear
   margins and grounding-line features stay put).

Sentinel-2 seams: the 60 m images carry one-pixel dark lines (values down to ~0,
or ~1/4 of their neighbours) where decoding the JPEG2000 at reduced resolution blurs
a no-data boundary: along every image's data edge (~800 px) and, in every 2020-21
image, along an interior diagonal near x = -1530 km (~1000 px).  A one-pixel line
dominates a window's power (+3.5 log10), and because it recurs at the same place
the pooled reference adopted it there.  ``seam_free`` replaces pixels darker than
SEAM_RATIO x their 5 x 5 median with that median before the FFT
(spectra_nlw64_seamfree.npz); s2_stack uses those spectra.  Results written before
this (scores*.csv, landsat_*.csv, scene_offsets.csv) used the raw spectra.

Writes results/fft_reference_options/.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

R0 = Path("results/spectral_fft")
RW = Path("results/fft_window_test")
R = Path("results/fft_reference_options")
N_LW = 64
SHAPE_CLEAR = 0.1
LABELS = R / "manual_vouch_used.npz"      # snapshot of results/spectral_fft/manual_vouch.npz
N_SAMPLE = 4000                          # labelled cells per class and image scored held-out
ROI_XY = (-1580e3, -260e3)              # EPSG:3031 centre of the S2 grid
SEAM_RATIO = 0.35


# ------------------------------------------------------------------ sun
def solar_elevation(t_utc, x=ROI_XY[0], y=ROI_XY[1]):
    """Solar elevation (deg) at EPSG:3031 (x, y), NOAA approximation (~0.1 deg)."""
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(3031, 4326, always_xy=True).transform(x, y)
    t = pd.DatetimeIndex(pd.to_datetime(t_utc, utc=True))
    doy = t.dayofyear.values
    hr = (t.hour + t.minute / 60 + t.second / 3600).values
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hr * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(cz, -1, 1)))


# ------------------------------------------------------------------ data
def seam_free(a):
    """Replace one-pixel dark seams (< SEAM_RATIO x the 5 x 5 median) with that median; 0 = no data."""
    from scipy import ndimage as ndi
    a = np.asarray(a, "float32")
    v = a > 0
    med = ndi.median_filter(np.where(v, a, np.nan), 5, mode="nearest")
    with np.errstate(invalid="ignore"):
        m = v & (a < SEAM_RATIO * med)
    out = a.copy()
    out[m] = med[m]
    return out, int(m.sum())


def _s2_seamfree_one(path):
    import rasterio

    from cloudFreeImages.fftspectra import band_power
    with rasterio.open(path) as src:
        a, n = seam_free(src.read(1))
    P, _ = band_power(a, N_LW, take_log=True, nodata=0, dec=8, rows_per_block=2)
    return P, n


def s2_spectra_seamfree():
    import glob
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))
    s = np.load(RW / f"spectra_nlw{N_LW}.npz", allow_pickle=True)
    names = [Path(p).name.replace("_B04_60m.tif", "").replace("_", " ") for p in files]
    assert names == list(s["names"])
    with ProcessPoolExecutor(3) as pool:
        res = list(pool.map(_s2_seamfree_one, files))
    np.savez_compressed(R / f"spectra_nlw{N_LW}_seamfree.npz", P=np.stack([r[0] for r in res]),
                        n_seam=np.array([r[1] for r in res]), names=s["names"], transform=s["transform"],
                        scales_m=s["scales_m"])
    print("seam-free spectra written", flush=True)


def s2_stack():
    """S2 N_LW 64 spectra (raw and advected), ITS_LIVE, seasons, sun elevation."""
    from fft_window_metric_test import advect
    c = np.load(R0 / "classify.npz", allow_pickle=True)
    names, dates = list(c["names"]), pd.DatetimeIndex(c["dates"])
    s = np.load(R / f"spectra_nlw{N_LW}_seamfree.npz", allow_pickle=True)
    assert list(s["names"]) == names
    v = np.load(R0 / "velocity_epoch.npz")
    raw = s["P"]
    adv = advect(raw, dates, v["vx"], v["vy"], float(c["transform"][0]))
    inv = pd.read_csv(R0 / "s2_inventory.csv").set_index("key")
    sun = solar_elevation(inv.loc[names, "date"].values)
    seasons = sorted(set(c["season"]))
    return dict(names=names, dates=dates, raw=raw, adv=adv, il=c["il"], season=c["season"],
                sidx=np.searchsorted(seasons, c["season"]), seasons=seasons, sun=sun,
                transform=c["transform"], scales=s["scales_m"])


def refs(P, groups, cand):
    """Reference per group (array of group ids per image) and every image's departure."""
    from fft_stack_classify import departure, reference
    ng = groups.max() + 1
    ref = np.full((ng,) + P.shape[1:], np.nan, "float32")
    dep = np.full((P.shape[0],) + P.shape[2:], np.nan, "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g in range(ng):
            ii = groups == g
            ref[g], _, _ = reference(P[ii], cand[ii])
            dep[ii] = departure(P[ii], ref[g])
    return ref, dep


def offset_shape(P, ref):
    """Per image and cell: mean departure over bands (offset) and the rest (shape)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = P - ref
        off = np.nanmean(d, 1)
        shape = np.sqrt(np.nanmean((d - off[:, None]) ** 2, 1))
    return off, shape


def scene_offsets(P, groups, n_iter=3):
    """Iterated scene offsets: median offset of each image's shape-clear cells."""
    cand = np.isfinite(P).all(1)
    so = np.zeros(len(P))
    hist = []
    for it in range(n_iter):
        Pc = P - so[:, None, None, None]
        ref, dep = refs(Pc, groups, cand)
        off, shape = offset_shape(Pc, ref[groups])
        clear = shape < SHAPE_CLEAR
        d_so = np.array([np.median(off[i][clear[i]]) if clear[i].sum() >= 200 else 0.0 for i in range(len(P))])
        so = so + d_so
        hist.append(np.abs(d_so).max())
        print(f"  iteration {it + 1}: max change {hist[-1]:.3f}", flush=True)
    n_clear = clear.sum((1, 2))
    within = np.array([np.subtract(*np.percentile(off[i][clear[i]], [75, 25])) if n_clear[i] >= 200 else np.nan
                       for i in range(len(P))])
    return so, n_clear, within, ref, dep


def offsets():
    from fft_window_metric_test import auc
    d = s2_stack()
    P, sidx, il = d["adv"], d["sidx"], d["il"]
    print("scene offsets, per-season references:")
    so, n_clear, within, ref, dep = scene_offsets(P, sidx)
    df = pd.DataFrame(dict(name=d["names"], date=d["dates"], season=d["season"], sun_el=d["sun"],
                           scene_offset=so, n_shape_clear=n_clear, within_iqr=within,
                           il_clear=[np.nanmean(il[i] >= 0.5) if np.isfinite(il[i]).any() else np.nan
                                     for i in range(len(P))]))
    df.to_csv(R / "scene_offsets.csv", index=False, float_format="%.4f")
    ok = df.n_shape_clear >= 200
    x = np.log10(1 / np.tan(np.radians(df.sun_el[ok])))
    A = np.c_[x, np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, df.scene_offset[ok], rcond=None)
    r = np.corrcoef(x, df.scene_offset[ok])[0, 1]
    print(f"images with >= 200 shape-clear cells: {ok.sum()} of {len(df)}")
    print(f"scene offset: sd between images {df.scene_offset[ok].std():.3f}; median within-image IQR "
          f"of clear-cell offsets {np.nanmedian(df.within_iqr[ok]):.3f}")
    print(f"vs log10(cot sun_el): slope {coef[0]:.2f} (shading alone predicts 2), r = {r:.2f}, "
          f"sun_el {df.sun_el.min():.1f}-{df.sun_el.max():.1f} deg")
    for yr, g in df[ok].groupby("season"):
        print(f"  {yr}: n {len(g)}, offset mean {g.scene_offset.mean():+.3f} sd {g.scene_offset.std():.3f}, "
              f"sun {g.sun_el.mean():.1f} deg, r(offset, log cot) "
              f"{np.corrcoef(np.log10(1 / np.tan(np.radians(g.sun_el))), g.scene_offset)[0, 1]:.2f}")
    np.savez_compressed(R / "scene_offsets.npz", so=so)
    return df


# ------------------------------------------------------------------ scoring
def epoch_to_image(a, dt, vx, vy, cell, order=0):
    """Move an epoch-grid array into the frame of an image taken dt years after the epoch."""
    from scipy import ndimage as ndi
    ny, nx = a.shape
    r, c = np.mgrid[0:ny, 0:nx].astype("float32")
    coords = [r + vy * dt / cell, c - vx * dt / cell]
    a = np.asarray(a, "float32")
    ok = np.isfinite(a)
    out = ndi.map_coordinates(np.where(ok, a, 0), coords, order=order, cval=0)
    okw = ndi.map_coordinates(ok.astype("float32"), coords, order=0, cval=0) > 0.5
    return np.where(okw, out, np.nan)


def labels(d, frame):
    """ITS_LIVE fraction and hand labels (veto, clear) in the variant's frame."""
    from fft_stack_classify import EPOCH
    lab = np.load(LABELS, allow_pickle=True)
    il = d["il"]
    hand = {}
    for nm, h, vt in zip(lab["names"], lab["vouched"], lab["veto"]):
        hand[d["names"].index(nm)] = (vt, h | ((il[d["names"].index(nm)] >= 0.5) & ~vt))
    if frame == "epoch":
        return il, hand
    v = np.load(R0 / "velocity_epoch.npz")
    cell = float(d["transform"][0])
    dts = np.array([(t - EPOCH).total_seconds() / (365.25 * 86400) for t in d["dates"]])
    il_f = np.stack([epoch_to_image(il[i], dts[i], v["vx"], v["vy"], cell) for i in range(len(il))])
    hand_f = {i: tuple(epoch_to_image(m.astype(float), dts[i], v["vx"], v["vy"], cell) > 0.5 for m in ms)
              for i, ms in hand.items()}
    return il_f, hand_f


def score(tag, P, groups, d, frame, extra=None):
    from fft_window_metric_test import auc, held_out_dep
    il, hand = labels(d, frame)
    cand = np.isfinite(P).all(1)
    ref, dep = refs(P, groups, cand)
    row = dict(variant=tag, **(extra or {}))
    for s, yr in enumerate(d["seasons"]):
        ii = d["sidx"] == s
        row[f"auc_il_{yr}"] = auc(dep[ii][il[ii] < 0.5], dep[ii][il[ii] >= 0.5])
        row[f"ref_cells_{yr}"] = int(np.isfinite(ref[groups[ii][0]][0]).sum())
    row["auc_il_all"] = auc(dep[il < 0.5], dep[il >= 0.5])
    pos, neg = [], []
    rng = np.random.default_rng(0)
    for i, (veto, clear) in hand.items():
        veto, clear = veto & cand[i], clear & cand[i] & ~veto
        for m in (veto, clear):                     # a fixed random sample of each class
            idx = np.flatnonzero(m)
            if len(idx) > N_SAMPLE:
                m.flat[rng.choice(idx, len(idx) - N_SAMPLE, replace=False)] = False
        h = held_out_dep(P, groups, cand, i, veto | clear)
        pos.append(h[veto & cand[i]])
        neg.append(h[clear & cand[i]])
    for yr in sorted({d["season"][i] for i in hand}):
        ks = [k for k, i in enumerate(hand) if d["season"][i] == yr]
        row[f"auc_hand_{yr}"] = auc(np.concatenate([pos[k] for k in ks]), np.concatenate([neg[k] for k in ks]))
    row["auc_hand"] = auc(np.concatenate(pos), np.concatenate(neg))
    print({k: (round(float(x), 3) if isinstance(x, (float, np.floating)) else x) for k, x in row.items()}, flush=True)
    return row, dep


GROUPINGS = ["season", "pooled, advected", "pooled, fixed"]
N_HYBRID = 1000                         # shape-clear cells needed to trust a measured scene offset


def sun_offsets(so, n_clear, sun_el, min_clear=200):
    """Scene offsets predicted from sun elevation: a + b log10(cot elev), fit where measured."""
    x = np.log10(1 / np.tan(np.radians(sun_el)))
    ok = n_clear >= min_clear
    b, a = np.polyfit(x[ok], so[ok], 1)
    print(f"  sun fit: {b:.2f} log10(cot elev) {a:+.2f}, r {np.corrcoef(x[ok], so[ok])[0, 1]:.2f} "
          f"({ok.sum()} images)", flush=True)
    return a + b * x


def pooled_and_offsets(which=GROUPINGS):
    """Score per-season / pooled-advected / pooled-fixed references with rms, scene-offset and shape metrics.

    One grouping per call can run in parallel (``pooled <k>``); ``merge`` combines them.
    """
    from fft_window_metric_test import as_metric
    d = s2_stack()
    n = len(d["names"])
    rows, deps = [], {}
    setups = {"season": (d["adv"], d["sidx"], "epoch"), "pooled, advected": (d["adv"], np.zeros(n, int), "epoch"),
              "pooled, fixed": (d["raw"], np.zeros(n, int), "image")}
    for grouping in which:
        P0, groups, frame = setups[grouping]
        so, n_clear, *_ = scene_offsets(P0, groups)
        sun = sun_offsets(so, n_clear, d["sun"])
        hybrid = np.where(n_clear >= N_HYBRID, so, sun)
        for metric, off in [("rms", None), ("rms - scene offset", so), ("rms - sun offset", sun),
                            ("rms - hybrid offset", hybrid), ("shape", "shape")]:
            P = (as_metric(P0, "shape") if isinstance(off, str) else P0 if off is None
                 else P0 - off[:, None, None, None])
            tag = f"{grouping} | {metric}"
            row, dep = score(tag, P, groups, d, frame, dict(grouping=grouping, metric=metric))
            rows.append(row)
            deps[tag] = dep
    res = pd.DataFrame(rows)
    k = GROUPINGS.index(which[0]) if len(which) == 1 else "all"
    res.to_csv(R / f"scores_{k}.csv", index=False, float_format="%.4f")
    np.savez_compressed(R / f"departures_{k}.npz", **{t.replace(" ", "_").replace("|", "").replace(",", ""): v
                                                       for t, v in deps.items()})
    print(res.drop(columns=["grouping", "metric"]).round(3).to_string(index=False))


def merge():
    res = pd.concat([pd.read_csv(R / f"scores_{k}.csv") for k in range(len(GROUPINGS))], ignore_index=True)
    res.to_csv(R / "scores.csv", index=False, float_format="%.4f")
    cols = ["variant"] + [c for c in res.columns if c.startswith("auc_")]
    print(res[cols].round(3).to_string(index=False))


# ------------------------------------------------------------------ Landsat
LINV = Path("results/stack_2019_20_inventory.csv")


def landsat_one(path):
    """Landsat 8 red band -> TOA reflectance, averaged onto the S2 60 m grid, 7.68 km FFT."""
    import glob

    import rasterio
    from rasterio.warp import Resampling, reproject

    from cloudFreeImages.fftspectra import band_power
    with rasterio.open(sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))[0]) as g:
        dst_T, shape, crs = g.transform, g.shape, g.crs
    with rasterio.open(path) as src:
        dn = src.read(1).astype("float32")
        refl = np.where(dn > 0, 2e-5 * dn - 0.1, np.nan).astype("float32")
        out = np.full(shape, np.nan, "float32")
        reproject(refl, out, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=dst_T, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    P, _ = band_power(out, N_LW, take_log=True, nodata=0, dec=8, rows_per_block=2)
    return P


def landsat_spectra():
    from concurrent.futures import ProcessPoolExecutor
    inv = pd.read_csv(LINV)
    inv = inv[inv.use & (inv.sensor == "LC08")].sort_values("date").reset_index(drop=True)
    with ProcessPoolExecutor(3) as pool:
        P = np.stack(list(pool.map(landsat_one, inv.file)))
    np.savez_compressed(R / "landsat_spectra.npz", P=P, names=np.array(inv.key), dates=inv.date.values,
                        sun_el=inv.sun_el.values)
    print("Landsat spectra", P.shape, flush=True)


def landsat_stack(d):
    """Landsat spectra advected to the epoch, ITS_LIVE masks, on the S2 grid."""
    from affine import Affine
    from scipy import ndimage as ndi

    from fft_stack_classify import EPOCH, itslive_masks
    s = np.load(R / "landsat_spectra.npz", allow_pickle=True)
    names = list(s["names"])
    dates = pd.DatetimeIndex(pd.to_datetime(s["dates"], utc=True).tz_localize(None))
    v = np.load(R0 / "velocity_epoch.npz")
    cell = float(d["transform"][0])
    from fft_window_metric_test import advect
    adv = advect(s["P"], dates, v["vx"], v["vy"], cell)
    ny, nx = adv.shape[2:]
    R_, C_ = np.mgrid[0:ny, 0:nx].astype("float32")
    shifts = []
    for t in dates:
        dt = (t - EPOCH).total_seconds() / (365.25 * 86400)
        shifts.append([R_ - v["vy"] * dt / cell, C_ + v["vx"] * dt / cell])
    il, _ = itslive_masks(names, dates, Affine(*d["transform"]), (ny, nx), shifts)
    return dict(names=names, dates=dates, adv=adv, raw=s["P"], il=il, sun=s["sun_el"])


def landsat():
    """Landsat - S2 band curve, then S2-only / Landsat-only / combined 2019-20 references."""
    from fft_window_metric_test import auc
    d = s2_stack()
    L = landsat_stack(d)
    s19 = d["sidx"] == d["seasons"].index(2019)
    PS, PL = d["adv"][s19], L["adv"]
    cS, cL = np.isfinite(PS).all(1), np.isfinite(PL).all(1)
    soS, *_ = scene_offsets(PS, np.zeros(len(PS), int))
    refS, _ = refs(PS - soS[:, None, None, None], np.zeros(len(PS), int), cS)
    # Landsat - S2 per band: Landsat scene offsets and the curve, iterated on shape-clear cells
    curve = np.zeros(PL.shape[1])
    for it in range(4):
        off, shape = offset_shape(PL - curve[None, :, None, None], refS[0][None])
        clear = shape < SHAPE_CLEAR
        soL = np.array([np.median(off[i][clear[i]]) if clear[i].sum() >= 200 else np.nan for i in range(len(PL))])
        r = PL - soL[:, None, None, None] - refS[0][None]
        per_img = np.array([np.nanmedian(r[i][:, clear[i]], 1) if clear[i].sum() >= 200 else np.full(len(curve), np.nan)
                            for i in range(len(PL))])
        curve = np.nanmedian(per_img, 0)
        curve -= curve.mean()                               # the uniform part belongs to the scene offsets
        print(f"  iteration {it + 1}: curve {np.round(curve, 3)}", flush=True)
    good = np.isfinite(per_img).all(1)
    print(f"Landsat - S2 by band ({', '.join(f'{x:.0f}' for x in d['scales'])} m): {np.round(curve, 3)}; "
          f"spread between images (IQR) {np.round(np.subtract(*np.nanpercentile(per_img[good], [75, 25], 0)), 3)}; "
          f"{good.sum()} of {len(PL)} images with >= 200 shape-clear cells")
    soL = np.nan_to_num(soL)
    PLc = PL - curve[None, :, None, None]
    foot = cL.any(0)                                        # Landsat footprint
    rows = []
    for metric in ["rms", "rms - scene offset"]:
        for name, P, iS, iL in [("S2 only", PS, slice(0, len(PS)), None), ("Landsat only", PLc, None, slice(0, len(PL))),
                                ("S2 + Landsat", np.concatenate([PS, PLc]), slice(0, len(PS)), slice(len(PS), None))]:
            so = np.concatenate([soS if iS is not None else [], soL if iL is not None else []])
            Pm = P - so[:, None, None, None] if metric == "rms - scene offset" else P
            cand = np.isfinite(Pm).all(1)
            ref, dep = refs(Pm, np.zeros(len(Pm), int), cand)
            row = dict(reference=name, metric=metric, ref_cells_in_footprint=int((np.isfinite(ref[0][0]) & foot).sum()),
                       median_members=None)
            for lab, sl, il in [("S2", iS, d["il"][s19]), ("Landsat", iL, L["il"])]:
                if sl is None:
                    continue
                dd, ii = np.where(foot[None], dep[sl], np.nan), il
                row[f"auc_il_{lab}"] = auc(dd[ii < 0.5], dd[ii >= 0.5])
                row[f"clean_{lab}"] = float(np.mean(dd[np.isfinite(dd)] < 0.3))
            rows.append(row)
            print(row, flush=True)
            np.savez_compressed(R / f"landsat_dep_{name.replace(' ', '').replace('+', '_')}_{metric.split()[-1]}.npz", dep=dep)
    res = pd.DataFrame(rows).drop(columns="median_members")
    res.to_csv(R / "landsat_scores.csv", index=False, float_format="%.4f")
    np.savez_compressed(R / "landsat_curve.npz", curve=curve, per_img=per_img, soL=soL, soS=soS,
                        scales=d["scales"], names=np.array(L["names"]))
    print(res.round(3).to_string(index=False))


def landsat_thin(n_s2=9, draws=4, seed=0):
    """A season short of S2 images: 2019-20 thinned to n_s2 S2 images, with and without Landsat.

    The reference is built from the subset (plus Landsat less the band curve); every
    2019-20 S2 image is scored, inside the Landsat footprint.
    """
    from fft_window_metric_test import auc
    d = s2_stack()
    L = landsat_stack(d)
    s19 = np.flatnonzero(d["sidx"] == d["seasons"].index(2019))
    PS, PL, ilS = d["adv"][s19], L["adv"], d["il"][s19]
    curve = np.load(R / "landsat_curve.npz")["curve"]
    PLc = PL - curve[None, :, None, None]
    foot = np.isfinite(PL).all(1).any(0)
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(draws):
        sub = np.sort(rng.choice(len(PS), n_s2, replace=False))
        for name, Pref in [(f"{n_s2} S2", PS[sub]), (f"{n_s2} S2 + 61 Landsat", np.concatenate([PS[sub], PLc]))]:
            cand = np.isfinite(Pref).all(1)
            ref, _ = refs(Pref, np.zeros(len(Pref), int), cand)
            from fft_stack_classify import departure
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dep = np.where(foot[None], departure(PS, ref[0]), np.nan)
            out = np.ones(len(PS), bool)
            out[sub] = False                             # score the S2 images not in the subset
            row = dict(draw=k, reference=name, ref_cells=int((np.isfinite(ref[0][0]) & foot).sum()),
                       auc_il_heldout=auc(dep[out][ilS[out] < 0.5], dep[out][ilS[out] >= 0.5]))
            rows.append(row)
            print(row, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(R / "landsat_thin.csv", index=False, float_format="%.4f")
    print(res.groupby("reference")[["ref_cells", "auc_il_heldout"]].agg(["mean", "min", "max"]).round(3).to_string())
    print(f"cells in the Landsat footprint: {foot.sum()}")


# ------------------------------------------------------------------ figures
def offset_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(R / "scene_offsets.csv")
    ok = df.n_shape_clear >= 200
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.5), layout="constrained")
    cols = {2017: "#2a78d6", 2018: "#eb6834", 2019: "#1baf7a", 2020: "#8b5cf6"}
    x = np.log10(1 / np.tan(np.radians(df.sun_el)))
    for yr, col in cols.items():
        m = ok & (df.season == yr)
        axs[0].scatter(df.sun_el[m], df.scene_offset[m], s=20 + 60 * df.n_shape_clear[m] / df.n_shape_clear.max(),
                       color=col, label=f"{yr}-{(yr + 1) % 100:02d} ({m.sum()})", alpha=0.85, edgecolor="white", lw=0.5)
    coef = np.polyfit(x[ok], df.scene_offset[ok], 1)
    e = np.linspace(df.sun_el.min(), df.sun_el.max(), 100)
    axs[0].plot(e, np.polyval(coef, np.log10(1 / np.tan(np.radians(e)))), color="#0b0b0b", lw=1.5,
                label=f"fit: {coef[0]:.2f} log10(cot elev) {coef[1]:+.2f}")
    axs[0].axhline(0, color="#898781", lw=0.8)
    axs[0].set_xlabel("solar elevation (deg)")
    axs[0].set_ylabel("scene offset (log10 power, clearest cells)")
    axs[0].set_title("Scene offset vs sun elevation (marker size = shape-clear cells)")
    axs[0].legend(frameon=False)
    axs[0].grid(color="#e1e0d9", lw=0.8)
    res = df.scene_offset[ok] - np.polyval(coef, x[ok])
    bins = np.linspace(0, 0.8, 33)
    axs[1].hist(np.abs(df.scene_offset[ok] - df.scene_offset[ok].median()), bins, histtype="step", lw=2,
                color="#2a78d6", label=f"|offset - median| between images (sd {df.scene_offset[ok].std():.2f})")
    axs[1].hist(np.abs(res), bins, histtype="step", lw=2, color="#eb6834",
                label=f"|residual| after the sun fit (sd {res.std():.2f})")
    axs[1].hist(df.within_iqr[ok], bins, histtype="step", lw=2, color="#1baf7a",
                label=f"IQR of clear-cell offsets within an image (median {df.within_iqr[ok].median():.2f})")
    axs[1].set_xlabel("log10 power")
    axs[1].set_ylabel("images")
    axs[1].legend(frameon=False, fontsize=10)
    axs[1].set_title("The offset is scene-wide: small within images, large between them")
    fig.suptitle("Sentinel-2, 7.68 km window: scene-wide texture offset of the clearest cells", fontsize=16)
    fig.savefig(R / "scene_offsets.png", dpi=90)
    plt.close(fig)
    print(f"residual sd after sun fit {res.std():.3f} vs {df.scene_offset[ok].std():.3f}")


def offsets_both():
    """Scene offsets of S2 and Landsat against one pooled (all-season, advected) S2 reference.

    S2 offsets are iterated with the reference (scene_offsets); Landsat ones are the median
    offset of its shape-clear cells against the final reference, after the band curve.
    Sun elevation from solar_elevation() for both, at the ROI centre.
    """
    d = s2_stack()
    L = landsat_stack(d)
    n = len(d["names"])
    soS, nS, _, ref, _ = scene_offsets(d["adv"], np.zeros(n, int))
    curve = np.load(R / "landsat_curve.npz")["curve"]
    off, shape = offset_shape(L["adv"] - curve[None, :, None, None], ref[0][None])
    clear = shape < SHAPE_CLEAR
    nL = clear.sum((1, 2))
    soL = np.array([np.median(off[i][clear[i]]) if nL[i] >= 200 else np.nan for i in range(len(nL))])
    inv = pd.read_csv(LINV).set_index("key")
    sunL = solar_elevation(inv.loc[L["names"], "date"].values)
    df = pd.concat([pd.DataFrame(dict(sensor="Sentinel-2", name=d["names"], season=d["season"], sun_el=d["sun"],
                                      scene_offset=np.where(nS >= 200, soS, np.nan), n_shape_clear=nS)),
                    pd.DataFrame(dict(sensor="Landsat 8", name=L["names"], season=2019, sun_el=sunL,
                                      scene_offset=soL, n_shape_clear=nL))], ignore_index=True)
    df.to_csv(R / "scene_offsets_both.csv", index=False, float_format="%.4f")
    for sen, g in df.dropna().groupby("sensor"):
        x = np.log10(1 / np.tan(np.radians(g.sun_el)))
        b, a = np.polyfit(x, g.scene_offset, 1)
        print(f"{sen}: {len(g)} images, slope {b:.2f} per log10(cot elev), r {np.corrcoef(x, g.scene_offset)[0, 1]:.2f}")
    return df


def offsets_both_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(R / "scene_offsets_both.csv").dropna(subset=["scene_offset"])
    cols = {2017: "#2a78d6", 2018: "#eb6834", 2019: "#1baf7a", 2020: "#8b5cf6"}
    marks = {"Sentinel-2": "o", "Landsat 8": "^"}
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    for sen, mk in marks.items():
        for yr, col in cols.items():
            g = df[(df.sensor == sen) & (df.season == yr)]
            if len(g):
                ax.scatter(g.sun_el, g.scene_offset, marker=mk, s=60 if mk == "^" else 45, color=col,
                           edgecolor="#0b0b0b" if mk == "^" else "white", lw=0.7, alpha=0.9,
                           label=f"{sen}, {yr}-{(yr + 1) % 100:02d} ({len(g)})")
    e = np.linspace(df.sun_el.min(), df.sun_el.max(), 100)
    xe = np.log10(1 / np.tan(np.radians(e)))
    for sen, ls in [("Sentinel-2", "-"), ("Landsat 8", "--")]:
        g = df[df.sensor == sen]
        b, a = np.polyfit(np.log10(1 / np.tan(np.radians(g.sun_el))), g.scene_offset, 1)
        ax.plot(e, a + b * xe, ls, color="#0b0b0b", lw=1.5, label=f"{sen} fit: {b:.2f} log10(cot elev) {a:+.2f}")
    ax.axhline(0, color="#898781", lw=0.8)
    ax.set_xlabel("solar elevation at the ROI centre (deg)")
    ax.set_ylabel("scene offset (log10 band power, median of the clearest cells)")
    ax.set_title("Scene-wide texture offset vs sun elevation, against one pooled Sentinel-2 reference\n"
                 "(7.68 km FFT windows; images with at least 200 shape-clear cells; Landsat after the band curve)")
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.legend(frameon=False, fontsize=10, ncol=2)
    fig.savefig(R / "scene_offsets_both.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    R.mkdir(parents=True, exist_ok=True)
    if "offsets" in sys.argv[1:]:
        offsets()
        offset_figure()
    if "landsat_thin" in sys.argv[1:]:
        landsat_thin()
    if "figures" in sys.argv[1:]:
        offset_figure()
    if "pooled" in sys.argv[1:]:
        k = sys.argv[sys.argv.index("pooled") + 1:]
        pooled_and_offsets([GROUPINGS[int(k[0])]] if k and k[0].isdigit() else GROUPINGS)
    if "merge" in sys.argv[1:]:
        merge()
    if "seamfree" in sys.argv[1:]:
        s2_spectra_seamfree()
    if "offsets_both" in sys.argv[1:]:
        offsets_both()
        offsets_both_figure()
    if "landsat" in sys.argv[1:]:
        if not (R / "landsat_spectra.npz").exists():
            landsat_spectra()
        landsat()
