"""Per-pixel clear-sky reference spectra from ITS_LIVE candidates, and departures.

Inputs (run fft_stack_itslive.py, fft_stack_download.py, fft_stack_spectra.py
first): results/spectral_fft/spectra.npz and itslive_clearance.pkl.

For every 480 m cell:

1. Each image's octave-band log power is moved to the epoch with the 2019
   ITS_LIVE composite velocity (spectra are statistics over 1.9 km, but the
   trunk moves ~4 km/yr and the record spans three years).
2. Candidates are the images ITS_LIVE vouches for at that cell (the overpass
   clear mask from acquisition_clearance); the control run uses every image.
3. Seed = the candidate whose 3 nearest candidates (RMS log-power distance
   over bands) are closest; members = candidates within max(TAU0, 1.5 x the
   seed's spread) of the seed; reference = their per-band median.
4. Every image's departure = RMS over bands of (its spectrum - reference).

References are built per austral summer (Oct-Mar): on smooth ice the clear
surface itself changes between seasons (sastrugi, glaze patches) by as much
as cloud changes the spectrum, so a multi-year reference mixes surface states.

Writes results/spectral_fft/classify.npz.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import CRS
from scipy import ndimage as ndi

from cloudFreeImages.cloudmask import Image, composite_velocity

R = Path("results/spectral_fft")
EPOCH = pd.Timestamp("2019-12-15")
K_NN = 3
TAU0 = 0.15
MIN_CAND = 4


def load():
    s = np.load(R / "spectra.npz", allow_pickle=True)
    P, names, dates = s["P"], list(s["names"]), pd.DatetimeIndex(s["dates"])
    T = Affine(*s["transform"])
    return P, names, dates, T, s["scales_m"]


def advect(P, dates, T):
    n, nb, ny, nx = P.shape
    grid = Image(np.zeros((ny, nx), "float32"), T, CRS.from_epsg(3031), EPOCH, "grid")
    vx, vy = composite_velocity(grid, year=2019)
    R_, C_ = np.mgrid[0:ny, 0:nx].astype("float32")
    out = np.full_like(P, np.nan)
    shifts = []
    for i in range(n):
        dt = (dates[i] - EPOCH).total_seconds() / (365.25 * 86400)
        coords = [R_ - vy * dt / T.a, C_ + vx * dt / T.a]   # T.e = -T.a
        ok = np.isfinite(P[i]).all(0)
        okw = ndi.map_coordinates(ok.astype("float32"), coords, order=1, cval=0) > 0.99
        for b in range(nb):
            out[i, b] = ndi.map_coordinates(np.nan_to_num(P[i, b]), coords, order=1, cval=0)
        out[i][:, ~okw] = np.nan
        shifts.append(coords)
    return out, np.hypot(vx, vy), shifts


def itslive_masks(names, dates, T, shape, shifts):
    """ITS_LIVE overpass clear masks on the spectra grid, advected like the spectra."""
    d = pickle.load(open(R / "itslive_clearance.pkl", "rb"))
    acq, masks, ext = d["acq"], d["masks"], d["extent"]          # ext = (x0, x1, y0, y1)
    ny, nx = shape
    xs = T.c + (np.arange(nx) + 0.5) * T.a
    ys = T.f + (np.arange(ny) + 0.5) * T.e
    mny, mnx = masks.shape[1:]
    dx = (ext[1] - ext[0]) / mnx
    dy = (ext[3] - ext[2]) / mny
    out = np.full((len(names),) + shape, np.nan, "float32")       # NaN = no ITS_LIVE verdict
    keymap = {}
    for k, key in enumerate(acq.index):
        # S2 images are named by satellite + datatake hour; Landsat by the key itself
        keymap[key[:3] + " " + key[4:15] if key.startswith("S2") else key] = k
    for i, nm in enumerate(names):
        k = keymap.get(nm)
        if k is None:
            continue
        m = masks[k].astype("float32")
        # mean of the ITS_LIVE mask cells inside each 480 m cell
        fr = ndi.uniform_filter(m, size=int(round(T.a / dx)))
        r = np.clip(((ext[3] - ys) / dy).astype(int), 0, mny - 1)
        c = np.clip(((xs - ext[0]) / dx).astype(int), 0, mnx - 1)
        cell = fr[np.ix_(r, c)]
        out[i] = ndi.map_coordinates(cell, shifts[i], order=0, cval=np.nan)
    return out, set(keymap)


def reference(P, cand):
    """Per-cell tight-cluster reference among candidates.  P (n, nb, ny, nx)."""
    n, nb, ny, nx = P.shape
    ref = np.full((nb, ny, nx), np.nan, "float32")
    n_mem = np.zeros((ny, nx), "int16")
    spread = np.full((ny, nx), np.nan, "float32")
    Pf = P.reshape(n, nb, -1)
    cf = cand.reshape(n, -1)
    for p0 in range(0, ny * nx, 400):
        sl = slice(p0, min(ny * nx, p0 + 400))
        X = np.moveaxis(Pf[:, :, sl], -1, 0)                       # (m, n, nb)
        ok = cf[:, sl].T & np.isfinite(X).all(-1)                  # (m, n)
        D = np.sqrt(np.nanmean((X[:, :, None, :] - X[:, None, :, :]) ** 2, -1))  # (m, n, n)
        D[~ok[:, :, None] | ~ok[:, None, :]] = np.inf
        idx = np.arange(n)
        D[:, idx, idx] = np.inf
        Ds = np.sort(D, -1)[:, :, :K_NN]
        a = Ds.mean(-1)                                            # (m, n)
        a[ok.sum(1) < MIN_CAND] = np.inf
        seed = np.argmin(a, 1)
        m_idx = np.arange(X.shape[0])
        good = np.isfinite(a[m_idx, seed])
        tau = np.maximum(TAU0, 1.5 * a[m_idx, seed])
        mem = (D[m_idx, seed] <= tau[:, None]) | (idx[None] == seed[:, None])
        mem &= ok & good[:, None]
        Xm = np.where(mem[:, :, None], X, np.nan)
        with np.errstate(all="ignore"):
            r = np.nanmedian(Xm, 1)                                # (m, nb)
        flat = ref.reshape(nb, -1)
        flat[:, sl] = r.T
        n_mem.reshape(-1)[sl] = mem.sum(1)
        spread.reshape(-1)[sl] = np.where(good, a[m_idx, seed], np.nan)
    return ref, n_mem, spread


def departure(P, ref):
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.mean((P - ref[None]) ** 2, 1))           # (n, ny, nx)


if __name__ == "__main__":
    P0, names, dates, T, scales = load()
    P, speed, shifts = advect(P0, dates, T)
    il, have_il = itslive_masks(names, dates, T, P.shape[2:], shifts)
    valid = np.isfinite(P).all(1)
    cand_il = valid & (il >= 0.5)
    cand_all = valid
    season = np.array([d.year if d.month >= 7 else d.year - 1 for d in dates])   # austral summer start year
    out = {}
    for tag, cand in [("il", cand_il), ("all", cand_all)]:
        refs, nmem, spreads = {}, {}, {}
        dep = np.full((len(names),) + P.shape[2:], np.nan, "float32")
        for yr in np.unique(season):
            ii = np.flatnonzero(season == yr)
            ref, n_mem, spread = reference(P[ii], cand[ii])
            dep[ii] = departure(P[ii], ref)
            refs[yr], nmem[yr], spreads[yr] = ref, n_mem, spread
            print(tag, yr, f"{len(ii)} images; cells with a reference: {np.isfinite(ref[0]).mean():.3f}; "
                  f"median members {np.median(n_mem[n_mem > 0]) if (n_mem > 0).any() else 0}", flush=True)
        yrs = sorted(refs)
        out.update({f"ref_{tag}": np.stack([refs[y] for y in yrs]),
                    f"nmem_{tag}": np.stack([nmem[y] for y in yrs]),
                    f"spread_{tag}": np.stack([spreads[y] for y in yrs]), f"dep_{tag}": dep})
    out["seasons"] = np.array(yrs)
    out["season"] = season
    np.savez_compressed(R / "classify.npz", P=P.astype("float32"), il=il, speed=speed,
                        names=np.array(names), dates=dates.values,
                        transform=np.array(tuple(T)[:6]), scales_m=scales, **out)
    print("wrote", R / "classify.npz")
