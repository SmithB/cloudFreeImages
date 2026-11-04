"""Turn a rough hand-drawn rift centreline into precise rift-edge geometry.

The goal is a rift-edge map at better than 100 m, which rules out both of the
things already to hand: ``roi_scalemap.py`` resolves 480 m cells, and the
published damage masks are 30 m but outline *patches of fractured ground* whose
boundaries are confidence contours, not fracture edges.

So the labels are drawn by eye instead -- but only the part that needs an eye.
Deciding "this is a rift, and it runs about here" is judgement; putting the edge
on the exact pixel is arithmetic, and doing that by eye would be both slower and
worse.  This module splits the job: a coarse centreline goes in (vertices read
off a gridded figure, tens of metres of slop is fine), and the two rims come out
located to a fraction of a pixel by cross-profile.

How a rift looks here
---------------------
These are low-sun images (elevation 6-31 deg, azimuth 57-70), so a rift trough
is a *sequence* across its width: background, a sharp drop into the shadowed
near wall, a dark floor, a bright sunlit far wall, then back to background.
Three brightness transitions, of which only two are rift edges -- the shadow's
terminus part way up the far wall moves with sun elevation and is not a feature.
Picking the rims as the outermost crossings of a fraction of the peak anomaly
takes the two real ones and steps over the illumination artefact, because the
shadow terminus lies *inside* the anomalous interval rather than bounding it.

Width is then a measurement, not a guess: ``width_m`` is the rim-to-rim distance
and is the quantity that separates a rift from a crevasse.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import roi_rift_label as rl

STEP = 30.0         # m between samples along the centreline
HALF = 400.0        # m of cross-profile either side of it
DS = 7.5            # m between samples along the profile -- half a pan pixel
BG = 250.0          # m; beyond this the profile is taken to be undisturbed background
CORE = 200.0        # m; the peak anomaly is sought within this of the centreline
FRAC = 0.25         # rim = where the anomaly falls to this fraction of its peak


def label_file(name: str) -> Path:
    return rl.dr.out_dir(name).parent / "rift_edges" / "traces.geojson"


def load_traces(name: str) -> dict[str, np.ndarray]:
    """Hand-drawn centrelines, metres in EPSG:3031, keyed by ``<image key>|<rift name>``."""
    f = label_file(name)
    if not f.exists():
        return {}
    return {ft["properties"]["id"]: np.array(ft["geometry"]["coordinates"], float)
            for ft in json.loads(f.read_text())["features"]}


def save_traces(name: str, traces: dict[str, np.ndarray]):
    f = label_file(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    feats = [dict(type="Feature",
                  properties=dict(id=k, key=k.split("|")[0], rift=k.split("|")[-1]),
                  geometry=dict(type="LineString", coordinates=np.asarray(v, float).tolist()))
             for k, v in sorted(traces.items())]
    f.write_text(json.dumps(dict(
        type="FeatureCollection",
        crs=dict(type="name", properties={"name": "urn:ogc:def:crs:EPSG::3031"}),
        features=feats), indent=1))
    return f


def resample(verts, step=STEP):
    """Densify a polyline to even spacing, with the unit tangent at each sample."""
    v = np.asarray(verts, float)
    seg = np.hypot(*np.diff(v, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1] + step / 2, step)
    xy = np.column_stack([np.interp(t, s, v[:, 0]), np.interp(t, s, v[:, 1])])
    d = np.gradient(xy, axis=0)
    d /= np.hypot(*d.T)[:, None]
    return xy, d, t


def profiles(dn, T, xy, tan, half=HALF, ds=DS):
    """Reflectance across the centreline: ``(offsets, values, normal)``."""
    from scipy.ndimage import map_coordinates
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])          # 90 deg left of travel
    off = np.arange(-half, half + ds / 2, ds)
    X = xy[:, 0][:, None] + nrm[:, 0][:, None] * off[None, :]
    Y = xy[:, 1][:, None] + nrm[:, 1][:, None] * off[None, :]
    cols = (X - T.c) / T.a - 0.5
    rows = (T.f - Y) / -T.e - 0.5
    v = map_coordinates(dn.astype("float32"), [rows.ravel(), cols.ravel()],
                        order=1, mode="constant", cval=0).reshape(X.shape)
    v[v <= 0] = np.nan
    return off, np.where(np.isfinite(v), 2e-5 * v - 0.1, np.nan), nrm


def _walk(off, a, i0, direction, thr):
    """From peak sample *i0*, walk outward until |a| falls below *thr*; linear sub-sample.

    Walking *outward from each lobe* rather than outward from a single extremum
    is the whole trick.  A rift's cross-section is bipolar -- a dark shadowed
    wall beside a bright sunlit one -- so |a| passes through zero between the
    two lobes.  A rule that stops at the first sub-threshold sample therefore
    stops in the middle of the rift and measures one wall.
    """
    n = len(a)
    i = i0
    while 0 <= i + direction < n and abs(a[i + direction]) >= thr:
        i += direction
    j = i + direction
    if j < 0 or j >= n:
        return off[i]
    y1, y2 = abs(a[i]), abs(a[j])
    if y1 == y2:
        return off[i]
    return off[i] + (off[j] - off[i]) * (y1 - thr) / (y1 - y2)


def _rims(off, a, core, noise, frac, k=3.0):
    """``(rim_lo, rim_hi, off_dark, off_bright)`` from one cross-profile.

    Takes the darkest and brightest samples near the centreline as the two
    walls, then walks away from each.  If only one lobe clears *k* sigma -- a
    rift whose far wall is not lit, or one seen almost down-sun -- it falls back
    to walking both ways from that single lobe.
    """
    ci = np.flatnonzero(core & np.isfinite(a))
    if not len(ci):
        return (np.nan,) * 4
    i_neg = ci[np.argmin(a[ci])]
    i_pos = ci[np.argmax(a[ci])]
    neg_ok = -a[i_neg] > k * noise
    pos_ok = a[i_pos] > k * noise
    if neg_ok and pos_ok and i_neg != i_pos:
        lo_i, hi_i = (i_neg, i_pos) if off[i_neg] < off[i_pos] else (i_pos, i_neg)
        lo = _walk(off, a, lo_i, -1, frac * abs(a[lo_i]))
        hi = _walk(off, a, hi_i, +1, frac * abs(a[hi_i]))
    elif neg_ok or pos_ok:
        i = i_neg if neg_ok else i_pos
        thr = frac * abs(a[i])
        lo, hi = _walk(off, a, i, -1, thr), _walk(off, a, i, +1, thr)
    else:
        return (np.nan,) * 4
    return lo, hi, off[i_neg], off[i_pos]


def edges(name: str, key: str, verts, step=STEP, frac=FRAC):
    """Locate both rims along a hand-drawn centreline.

    Returns a frame with, per sample: the centreline point, the two rim points,
    the rim-to-rim ``width_m``, the peak anomaly and the background level.  Rows
    where no coherent cross-section was found come back as NaN rather than being
    dropped, so a gap in the trace stays visible.
    """
    dn, T = rl.load_pan(name, key)
    xy, tan, s = resample(verts, step)
    off, v, nrm = profiles(dn, T, xy, tan)
    out = []
    for i in range(len(xy)):
        p = v[i]
        far = np.abs(off) > BG
        bg = np.nanmedian(p[far])
        a = p - bg
        core = np.abs(off) <= CORE
        noise = np.nanstd(a[far])
        if not np.isfinite(a[core]).any() or not np.isfinite(bg) or not noise > 0:
            out.append((np.nan,) * 6)
            continue
        lo, hi, o_dark, o_bright = _rims(off, np.where(np.isfinite(a), a, np.nan),
                                         core, noise, frac)
        if not np.isfinite(lo):
            out.append((np.nan,) * 6)
            continue
        amp = np.nanmax(np.abs(a[core]))
        out.append((lo, hi, amp, bg, noise, o_bright - o_dark))
    arr = np.array(out, float)
    lo, hi = arr[:, 0], arr[:, 1]
    df = pd.DataFrame(dict(
        s=s, x=xy[:, 0], y=xy[:, 1], nx=nrm[:, 0], ny=nrm[:, 1],
        x_lo=xy[:, 0] + nrm[:, 0] * lo, y_lo=xy[:, 1] + nrm[:, 1] * lo,
        x_hi=xy[:, 0] + nrm[:, 0] * hi, y_hi=xy[:, 1] + nrm[:, 1] * hi,
        off_lo=lo, off_hi=hi, width_m=hi - lo,
        amp=arr[:, 2], background=arr[:, 3], noise=arr[:, 4], lobe_sep=arr[:, 5]))
    df["contrast"] = df.amp / df.noise
    return df


def polygon(df):
    """Rim samples closed into one boundary polygon, skipping the gaps."""
    good = df.dropna(subset=["x_lo", "x_hi"])
    if len(good) < 3:
        return None
    lo = good[["x_lo", "y_lo"]].to_numpy()
    hi = good[["x_hi", "y_hi"]].to_numpy()
    return np.vstack([lo, hi[::-1], lo[:1]])


def review(name, key, verts, df, out, pad=700.0, ncol=4, n_prof=8):
    """The trace, the located rims, and a sample of cross-profiles, for checking by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dn, T = rl.load_pan(name, key)
    v = np.asarray(verts, float)
    x0, x1 = v[:, 0].min() - pad, v[:, 0].max() + pad
    y0, y1 = v[:, 1].min() - pad, v[:, 1].max() + pad
    c0, c1 = int((x0 - T.c) / T.a), int((x1 - T.c) / T.a)
    r0, r1 = int((T.f - y1) / -T.e), int((T.f - y0) / -T.e)
    a = dn[r0:r1, c0:c1].astype("float32")
    a[a <= 0] = np.nan
    lo_, hi_ = np.nanpercentile(a, [1, 99])

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.25, 1.25, 1.5])
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(np.clip((a - lo_) / (hi_ - lo_), 0, 1), cmap="gray", interpolation="nearest",
              extent=(x0 / 1e3, x1 / 1e3, y0 / 1e3, y1 / 1e3))
    ax.plot(v[:, 0] / 1e3, v[:, 1] / 1e3, "--", c="#f5d90a", lw=0.9, label="hand trace")
    ax.plot(df.x_lo / 1e3, df.y_lo / 1e3, ".", c="#2d8fe0", ms=2.2, label="rim A")
    ax.plot(df.x_hi / 1e3, df.y_hi / 1e3, ".", c="#e8482c", ms=2.2, label="rim B")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"{key}\n{len(df)} samples, {df.width_m.notna().sum()} located", fontsize=9)
    ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(df.s / 1e3, df.width_m, ".-", lw=0.7, ms=2.5, c="#b36ae2")
    ax.set_ylabel("rim-to-rim width, m", fontsize=8)
    ax.set_xlabel("distance along rift, km", fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(df.s / 1e3, df.contrast, ".-", lw=0.7, ms=2.5, c="#2aa198")
    ax2.axhline(4, ls=":", c="k", lw=1)
    ax2.set_ylabel("peak / background noise", fontsize=8)
    ax2.set_xlabel("distance along rift, km", fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.tick_params(labelsize=7)
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.plot(df.s / 1e3, df.off_lo, lw=0.8, c="#2d8fe0")
    ax3.plot(df.s / 1e3, df.off_hi, lw=0.8, c="#e8482c")
    ax3.axhline(0, ls=":", c="k", lw=0.8)
    ax3.set_ylabel("rim offset from trace, m", fontsize=8)
    ax3.set_xlabel("distance along rift, km", fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.tick_params(labelsize=7)

    xy, tan, s = resample(verts, STEP)
    off, pv, _ = profiles(dn, T, xy, tan)
    idx = np.linspace(0, len(df) - 1, n_prof).astype(int)
    for n, i in enumerate(idx):
        axp = fig.add_subplot(gs[n // ncol % 3, 2]) if n_prof <= 3 else None
    axp = fig.add_subplot(gs[:, 2])
    for n, i in enumerate(idx):
        shift = n * 0.08
        axp.plot(off, pv[i] - np.nanmedian(pv[i][np.abs(off) > BG]) + shift, lw=0.9)
        if np.isfinite(df.off_lo[i]):
            axp.plot([df.off_lo[i], df.off_hi[i]], [shift, shift], "|", c="k", ms=9, mew=1.4)
        axp.text(-HALF, shift + 0.012, f"s={df.s[i] / 1e3:.1f} km  w={df.width_m[i]:.0f} m",
                 fontsize=7)
    axp.set_xlabel("offset across rift, m", fontsize=8)
    axp.set_ylabel("reflectance anomaly (offset for clarity)", fontsize=8)
    axp.grid(alpha=0.3)
    axp.tick_params(labelsize=7)
    axp.set_title("cross-profiles; ticks are the located rims", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=105)
    return out
