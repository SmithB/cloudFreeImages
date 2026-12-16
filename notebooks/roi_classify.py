"""Cloud-mask every cached overpass of an ROI polygon, against references the ROI builds itself.

``fft_cloud_classify.py`` judges Pine Island against one pooled Sentinel-2
reference fixed in space, because there the surface persists well enough over
2018-21 for that to work.  Crosson is a harder case in two ways, and both are
measured rather than assumed (see ``roi_partners.py``):

- **The surface does not persist.**  Between two cloud-free overpasses the
  spectra differ by 0.26 RMS within a season, 0.35 one to two years apart, and
  0.63 after eight -- as much as cloud itself moves them.  A reference pooled
  over the record would therefore call the ice cloudy in the years furthest
  from its middle, so every reference here is built within a season, widening
  to the neighbouring ones only when a season cannot fill one.
- **Clear sky is rare.**  Only about one descending overpass in eight is
  cloud-free, so a season's ~30 overpasses hold 2-6 clear ones -- too few for
  the tight-cluster rule to find on its own, which is what it needs to do when
  nothing outside the ROI can say which they are.

So the clear overpasses are found first, with no reference at all, by asking
which overpasses *agree with another overpass* (:func:`partner_distance`):
two cloud-free images of the same ice agree to 0.1-0.3 RMS, while cloud in
either pushes them apart, because it is never in the same place twice.  The
rest follows ``fft_cloud_classify.py``:

1. **Scene offsets.**  A uniform shift of the whole spectrum is scene-wide --
   mostly sun elevation, through surface shading -- and is measured against the
   season's reference as the median offset of the cells whose spectral *shape*
   matches it.  Where an image has too few such cells, the offset is predicted
   from ``log10(cot sun elevation)``, with one slope per family and one
   intercept per season (each season's reference has its own zero point).
2. **A band curve per sensor**, the median per-band residual of that sensor's
   clear cells, zero-meaned over bands, so Landsat 9 is judged like Landsat 8.
3. **Season references** from the clear overpasses, by the same tight-cluster
   rule (:func:`fftcloud.reference`); a contributor is compared with a
   reference rebuilt without it, so no image vouches for itself.
4. **Departure** = RMS over bands of (corrected spectrum - reference); a cell
   is cloudy at or above THRESHOLD.

The two illumination families are kept apart throughout: the descending paths
(6, 7, 8) are imaged in local morning with the sun in the north-east, the
night-side ascending ones (163, 164, 165) near local midnight with the sun low
in the south -- a different image of the same ice, which cannot corroborate it.

Run from notebooks/, after roi_fft.py has filled the cache:

    MALLOC_ARENA_MAX=2 python roi_classify.py Crosson

Writes results/<roi>/classify.npz (departures and masks, gitignored) and
summary.csv, one row per overpass.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import roi_fft as rf
from cloudFreeImages import fftcloud as fc

THRESHOLD = 0.50    # departure at which a cell is cloudy
PARTNER_D = 0.40    # agreement with a second partner that makes an overpass a reference candidate
PARTNER_K = 2       # partners that have to agree (the k-th smallest distance is the score)
PARTNER_SEASONS = 1  # seasons either side a partner may come from
MIN_DATA = 0.97     # share of the polygon's cells an overpass needs for the partner test
REF_MAX = 12        # clearest overpasses a season's reference is built from
REF_MIN = 4         # ... and the fewest; below this the reference window widens
REF_K_NN = 2        # neighbours that define a candidate's spread (fewer candidates than at PIG)
REF_MIN_CAND = 3
MIN_PATCH_KM = 10   # a clear patch narrower than this is not a usable image of anything
CELL_M = rf.RES * rf.DEC


# ------------------------------------------------------------------ helpers
def families(meta):
    return np.where(meta.ascending.values, "ascending", "descending")


def groups(meta):
    """(family, season) of each overpass -- the unit a reference is built for."""
    return np.array([f"{f} {s}" for f, s in zip(families(meta), meta.season)])


def flat(P, inside):
    """Spectra at the cells inside the polygon, shaped (n, nb, 1, n_cells) for fftcloud."""
    return np.ascontiguousarray(P[:, :, inside])[:, :, None, :]


def on_grid(v, inside, fill=np.nan):
    """Scatter a per-cell vector (or stack of them) back onto the 480 m grid."""
    out = np.full(v.shape[:-1] + inside.shape, fill, v.dtype)
    out[..., inside] = v
    return out


# ------------------------------------------------------------------ 1. who agrees with whom
def partner_distance(Q, meta, k=PARTNER_K, seasons=PARTNER_SEASONS):
    """RMS difference between each overpass and the k-th closest other overpass of its family.

    The distance between two overpasses is the RMS over bands and cells of the
    difference of their spectra after removing the one scalar offset that fits
    them best; with the spectra mean-centred that is a plain Euclidean
    distance, so the whole matrix is one matrix product.  Only cells that every
    overpass of the family covers are used, and only partners within *seasons*
    seasons: the surface drifts, and a partner from five years ago is a worse
    witness than a cloudy one from last week is.

    Returns ``(dk, nearest, d1, core)``.
    """
    fam = families(meta)
    data = np.isfinite(Q).all(1)[:, 0]
    dk = np.full(len(Q), np.nan)
    d1 = np.full(len(Q), np.nan)
    nearest = np.full(len(Q), "", object)
    core = np.zeros(Q.shape[-1], bool)
    for f in np.unique(fam):
        sel = np.flatnonzero((fam == f) & (data.mean(1) >= MIN_DATA))
        c = data[sel].all(0)
        core |= c
        X = Q[sel][:, :, 0, c].reshape(len(sel), -1).astype("float32")
        X -= X.mean(1, keepdims=True)
        G = X @ X.T
        g = np.diag(G).copy()
        D = np.sqrt(np.maximum((g[:, None] + g[None, :] - 2 * G) / X.shape[1], 0))
        np.fill_diagonal(D, np.inf)
        far = np.abs(meta.season.values[sel][:, None] - meta.season.values[sel][None, :]) > seasons
        D[far] = np.inf
        srt = np.sort(D, 1)
        dk[sel] = np.where(np.isfinite(srt[:, k - 1]), srt[:, k - 1], np.nan)
        d1[sel] = np.where(np.isfinite(srt[:, 0]), srt[:, 0], np.nan)
        nearest[sel] = [meta.key[sel[j]] for j in np.argmin(D, 1)]
    return dk, nearest, d1, core


def contributors(meta, dk, verbose=True):
    """The overpasses each (family, season) builds its reference from, and the window it needed."""
    out = {}
    for g in pd.unique(groups(meta)):
        fam, season = g.split()
        same = families(meta) == fam
        for width in range(0, 4):
            pool = np.flatnonzero(same & (np.abs(meta.season.values - int(season)) <= width))
            ok = pool[np.isfinite(dk[pool]) & (dk[pool] <= PARTNER_D)]
            if len(ok) >= REF_MIN:
                break
        if len(ok) < REF_MIN:                       # nothing agrees: take the least bad
            ok = pool[np.argsort(np.where(np.isfinite(dk[pool]), dk[pool], np.inf))[:REF_MIN]]
        c = np.sort(ok[np.argsort(dk[ok])[:REF_MAX]])
        out[g] = dict(idx=c, width=width, dk=float(np.max(dk[c])))
        if verbose:
            print(f"  {g}: {len(c)} contributors (+-{width} seasons, worst agreement {out[g]['dk']:.2f})",
                  flush=True)
    return out


# ------------------------------------------------------------------ 2. offsets
def fit_offsets(off, sun_el, group, family, trust):
    """One slope per family against log10(cot elevation), one intercept per group.

    Fitted on the *trusted* measurements only -- an offset measured on a few
    hundred cells of a cloudy image is mostly noise, and including those
    flattens the slope.  Groups with no trusted measurement of their own take
    their family's mean intercept.
    """
    x = fc.log_cot(sun_el)
    pred = np.full(len(off), np.nan)
    rep = {}
    for fam in np.unique(family):
        f = family == fam
        ok = f & np.isfinite(off) & trust
        gs, gi = np.unique(group[ok], return_inverse=True)
        X = np.zeros((int(ok.sum()), len(gs) + 1))
        X[np.arange(len(gi)), gi] = 1
        X[:, -1] = x[ok]
        coef, *_ = np.linalg.lstsq(X, off[ok], rcond=None)
        a = dict(zip(gs, coef[:-1]))
        resid = off[ok] - X @ coef
        pred[f] = np.array([a.get(g, np.mean(coef[:-1])) for g in group[f]]) + coef[-1] * x[f]
        rep[fam] = dict(slope=float(coef[-1]), n=int(ok.sum()), rms=float(np.sqrt(np.mean(resid ** 2))),
                        intercepts={k: round(float(v), 3) for k, v in a.items()})
    return pred, rep


def reference_of(Q, idx, drop=None):
    """Tight-cluster reference of the contributors *idx*, optionally leaving one out."""
    Qc = Q[idx]
    cand = np.isfinite(Qc).all(1)
    if drop is not None:
        cand[list(idx).index(drop)] = False
    return fc.reference(Qc, cand, k_nn=REF_K_NN, min_cand=REF_MIN_CAND)[0]


def measure(Q, meta, contrib, verbose=True):
    """Season references from the contributors, and the offset every overpass shows against them."""
    off = np.full(len(Q), np.nan)
    n_clear = np.zeros(len(Q), int)
    refs = {}
    gr = groups(meta)
    for g, c in contrib.items():
        idx = c["idx"]
        o, nc, _ = fc.scene_offsets(Q[idx], np.isfinite(Q[idx]).all(1))
        Qo = Q[idx] - np.nan_to_num(o)[:, None, None, None]
        refs[g] = fc.reference(Qo, np.isfinite(Qo).all(1), k_nn=REF_K_NN, min_cand=REF_MIN_CAND)[0]
        this = np.flatnonzero(gr == g)
        o_all, nc_all = fc.measure_offsets(Q[this], refs[g])
        off[this], n_clear[this] = o_all, nc_all
        if verbose:
            print(f"  {g}: reference on {np.isfinite(refs[g][0, 0]).sum()} cells, "
                  f"offsets measured for {np.isfinite(o_all).sum()}/{len(this)}", flush=True)
    return off, n_clear, refs


def band_curves(Q, meta, refs, off):
    """Per-sensor, zero-mean band residual over each sensor's shape-clear cells."""
    gr = groups(meta)
    curves = {}
    for sensor in sorted(meta.sensor.unique()):
        rows = []
        for i in np.flatnonzero(meta.sensor.values == sensor):
            d = Q[i] - off[i] - refs[gr[i]]
            with np.errstate(invalid="ignore"):
                shape = np.sqrt(np.nanmean((d - np.nanmean(d, 0)) ** 2, 0))
            clear = shape < fc.SHAPE_CLEAR
            if clear.sum() >= fc.MIN_CLEAR:
                rows.append(np.nanmedian(d[:, clear], 1))
        c = np.nanmedian(np.stack(rows), 0) if rows else np.zeros(Q.shape[1])
        curves[sensor] = c - c.mean()
    return curves


# ------------------------------------------------------------------ 3. departures
def departures(Q, meta, contrib, verbose=True):
    """Departure of every overpass from its season's reference; contributors leave themselves out."""
    dep = np.full((len(Q), Q.shape[-1]), np.nan, "float32")
    loo = np.zeros(len(Q), bool)
    gr = groups(meta)
    for g, c in contrib.items():
        idx = c["idx"]
        ref = reference_of(Q, idx)
        for i in np.flatnonzero(gr == g):
            r = reference_of(Q, idx, drop=i) if i in idx else ref
            loo[i] = i in idx
            dep[i] = fc.departure(Q[i], r)[0]
        if verbose:
            print(f"  {g}: {np.sum(gr == g)} compared, {loo[gr == g].sum()} left themselves out", flush=True)
    return dep, loo


# ------------------------------------------------------------------ 4. scores
def opened(mask, min_patch_km=MIN_PATCH_KM):
    """Clear cells left by a binary opening with a disk min_patch_km across."""
    from scipy.ndimage import binary_opening
    rad = min_patch_km * 1e3 / CELL_M / 2
    k = int(rad)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return binary_opening(mask, structure=yy ** 2 + xx ** 2 <= rad ** 2)


def score(out, zones, thr=THRESHOLD):
    """Per-overpass clear shares over the polygon, over each named zone, and after the opening."""
    dep, meta, inside = out["dep"], out["meta"], out["inside"]
    has = np.isfinite(dep)
    clear = has & (dep < thr)
    tab = pd.DataFrame(dict(
        key=meta.key, sensor=meta.sensor, date=meta.date.dt.strftime("%Y-%m-%d"), path=meta.path,
        season=meta.season, family=families(meta), sun_el=meta.sun_el.round(1),
        sun_az=meta.sun_az.round(1), catalog_cc=meta.catalog_cc,
        partner_d=np.round(out["dk"], 3), nearest=out["nearest"], offset=np.round(out["off"], 3),
        offset_src=out["src"], in_reference=out["loo"],
        data_frac=(has[:, inside].sum(1) / inside.sum()).round(3),
        clear_frac=np.where(has[:, inside].sum(1) > 0,
                            clear[:, inside].sum(1) / np.maximum(has[:, inside].sum(1), 1), np.nan).round(3)))
    for name, z in zones.items():
        tab[f"clear_{name}"] = (clear[:, z].sum(1) / z.sum()).round(3)
    op = np.array([opened(clear[i] & inside) for i in range(len(clear))])
    tab["patch_km2"] = (op.sum((1, 2)) * (CELL_M / 1e3) ** 2).round(0)
    return tab, clear, op


def zones_of(name, inside, extra=None):
    """Named sub-areas to score separately: other polygons of the ROI file that fall inside, plus *extra*."""
    import json

    from shapely import contains_xy
    from shapely.geometry import shape
    Tc, (ny, nx), _ = rf.cells(name)
    X, Y = np.meshgrid(Tc.c + (np.arange(nx) + 0.5) * Tc.a, Tc.f + (np.arange(ny) + 0.5) * Tc.e)
    zones = {}
    feats = json.loads(rf.ROI_FILE.read_text())["features"]
    if extra and Path(extra).exists():
        feats += json.loads(Path(extra).read_text())["features"]
    for f in feats:
        n = f["properties"]["name"]
        if n == name:
            continue
        z = contains_xy(shape(f["geometry"]), X, Y) & inside
        if z.sum() > 20:
            zones[n.lower()] = z
    return zones


# ------------------------------------------------------------------ main
def run(name, thr=THRESHOLD, verbose=True, keys=None):
    t0 = time.time()
    meta, P = rf.load_cache(name, keys)
    Tc, cshape, inside = rf.cells(name)
    print(f"{len(meta)} overpasses cached, {inside.sum()} cells inside {name}", flush=True)
    Q = flat(P, inside)
    del P

    dk, nearest, d1, core = partner_distance(Q, meta)
    print(f"partner test on {core.sum()} cells: {np.sum(dk <= PARTNER_D)} overpasses agree with "
          f"{PARTNER_K} others to {PARTNER_D}", flush=True)
    contrib = contributors(meta, dk, verbose)

    print("season references and scene offsets:", flush=True)
    measured, n_clear, refs = measure(Q, meta, contrib, verbose)
    gr, fam = groups(meta), families(meta)
    trust = np.isfinite(measured) & (n_clear >= fc.N_TRUST)
    pred, fit = fit_offsets(measured, meta.sun_el_roi.values, gr, fam, trust)
    off = np.where(trust, measured, pred)
    src = np.where(trust, "measured", "sun")
    for f, r in fit.items():
        print(f"  {f}: offset = intercept(season) {r['slope']:+.2f} log10(cot elev), from {r['n']} "
              f"trusted measurements, residual RMS {r['rms']:.3f}", flush=True)
    print(f"  offsets measured for {(src == 'measured').sum()} of {len(meta)}", flush=True)

    curves = band_curves(Q, meta, refs, off)
    for s, c in curves.items():
        print(f"  band curve {s}: {np.round(c, 3)}", flush=True)
    curve = np.stack([curves[s] for s in meta.sensor])
    Q -= (off[:, None, None, None] + curve[:, :, None, None]).astype("float32")

    print("departures:", flush=True)
    dep, loo = departures(Q, meta, contrib, verbose)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return dict(meta=meta, dep=on_grid(dep, inside), dk=dk, d1=d1, nearest=nearest, off=off, src=src,
                measured=measured, pred=pred, n_shape_clear=n_clear, fit=fit, curves=curves,
                contrib=contrib, loo=loo, inside=inside, transform=Tc, threshold=thr)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Crosson"
    thr = float(args[1]) if len(args) > 1 else THRESHOLD
    d = Path(f"results/{name.lower()}")
    out = run(name, thr)
    zones = zones_of(name, out["inside"], extra=d / "zones.geojson")
    print(f"zones: { {k: int(v.sum()) for k, v in zones.items()} }", flush=True)
    tab, clear, op = score(out, zones, thr)
    tab.to_csv(d / "summary.csv", index=False)
    np.savez_compressed(d / "classify.npz", dep=out["dep"].astype("float32"), clear=clear, opened=op,
                        inside=out["inside"], keys=np.array(out["meta"].key), threshold=thr,
                        off=out["off"], src=out["src"], dk=out["dk"],
                        transform=np.array(out["transform"].to_gdal()),
                        **{f"zone_{k}": v for k, v in zones.items()})
    print(f"wrote {d}/summary.csv and classify.npz; "
          f"{(tab.clear_frac >= 0.95).sum()} overpasses at least 95% clear", flush=True)
