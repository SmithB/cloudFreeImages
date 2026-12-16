"""Tag each reference damage region as rift, crevasse field, or neither.

``roi_damage_ref.py`` puts Tang et al.'s 30 m damage maps onto our images, but
its one class lumps "crevasses, rifts and heavily fractured areas" together --
exactly the distinction the edge-detection work is supposed to make.  What it
*does* give is the hard part already solved: the fractured ground is found.  So
the truth we still need is a label per region, not a digitised outline, and
there are not many regions that matter.  On ``LC08 2020-12-12 p007`` the damage
breaks into 1549 connected pieces inside the polygon, but the 129 above
0.5 km2 hold 79% of the damaged area, and 57 above 1 km2 hold 69%.

So: step through the big regions of a control image, look at the 15 m
panchromatic under each, and press a key.  The seven control picks are the ones
Tang built from our very own scenes (``pairing.csv``, ``exact``), so the outline
on screen is where the segmentation actually put it -- no advection error
between you and what you are judging.

Classes
-------
``rift``      a through-cutting fracture, kilometres long, with two resolvable
              walls -- the thing we want to detect.
``crevasse``  a field or train of crevasses: many short parallel breaks.
``mixed``     both inside one region, not separable at this outline.  Honest and
              common, because the segmentation merges whatever touches.
``other``     rock, deep shadow, cloud, scene seam, or a plain false positive.

Run from notebooks/ to fetch the imagery the tool needs (~20 s an image, cached
as uint16 DN so the view can be stretched locally):

    python roi_rift_label.py Crosson --cache

then drive ``RiftLabeller`` from a notebook (see label_rift_regions.ipynb).
Labels go to results/<roi>/damage_ref/region_labels.npz after every keypress.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import roi_damage_ref as dr
import roi_fft as rf

MIN_KM2 = 0.5           # regions below this hold 21% of the damaged area between 1400 of them
CLASSES = ("rift", "crevasse", "mixed", "other")
KEYS = {"r": "rift", "c": "crevasse", "m": "mixed", "o": "other", "u": ""}
COLOURS = {"rift": "#e8482c", "crevasse": "#2d8fe0", "mixed": "#b36ae2",
           "other": "#8a8a8a", "": "#f5d90a"}


def pan_file(name: str, key: str) -> Path:
    return dr.out_dir(name) / "pan" / (key.replace(" ", "_") + ".npz")


def cache_pan(name: str, key: str) -> Path:
    """The whole ROI's 15 m panchromatic band, as raw DN, for the labeller to crop."""
    import logging

    import rasterio
    logging.basicConfig(level=logging.WARNING)
    import roi_scalemap as rs
    from cloudFreeImages.downloader import download_scenes_mosaic

    f = pan_file(name, key)
    if f.exists():
        return f
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    bbox, T, shp = rs.pan_grid(name)
    tmp = Path(tempfile.mkdtemp(prefix="roi_rift_label_"))
    try:
        got = download_scenes_mosaic(inv.ids[key].split(";"), bbox=bbox, bbox_crs=3031,
                                     dst_crs=3031, bands=["pan"], resolution=rs.PAN_RES,
                                     out_dir=tmp)
        with rasterio.open(got["pan"]) as s:
            dn = s.read(1)
            tr = s.transform
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix(".part.npz")
    np.savez_compressed(part, dn=dn.astype("uint16"),
                        transform=np.array([tr.a, tr.b, tr.c, tr.d, tr.e, tr.f]))
    part.replace(f)
    return f


def load_pan(name: str, key: str):
    """``(dn, transform)`` of the cached panchromatic band."""
    from affine import Affine
    k = np.load(pan_file(name, key))
    return k["dn"], Affine(*k["transform"])


def regions(name: str, key: str, min_km2: float = MIN_KM2):
    """``(labels, table)`` of the damage regions of one pick that are worth judging.

    *labels* is the 30 m region-id raster (0 elsewhere); *table* has one row a
    region with the geometry a rule-based classifier would use anyway: area, the
    maximum Feret diameter as *length*, area/length as a mean *width*, and the
    long axis's orientation.
    """
    from scipy import ndimage as ndi
    from scipy.spatial import ConvexHull
    from shapely import contains_xy

    xs, ys, T = dr.target_grid(name)
    X, Y = np.meshgrid(xs, ys)
    inside = contains_xy(rf.polygon(name), X, Y)
    dmg = np.load(dr.out_dir(name) / "npz" / (key.replace(" ", "_") + ".npz"))["damage"] & inside
    lab, n = ndi.label(dmg, structure=np.ones((3, 3)))
    px = dr.OUT_RES ** 2 / 1e6
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:] * px
    keep = np.flatnonzero(area >= min_km2) + 1
    rows = []
    for rid, sl in zip(range(1, n + 1), ndi.find_objects(lab)):
        if rid not in keep:
            continue
        m = lab[sl] == rid
        r0, c0 = sl[0].start, sl[1].start
        rr, cc = np.nonzero(m)
        x = xs[c0 + cc]
        y = ys[r0 + rr]
        pts = np.column_stack([x, y])
        if len(pts) >= 3:
            try:
                h = pts[ConvexHull(pts).vertices]
                d = np.hypot(*(h[:, None, :] - h[None, :, :]).T)
                length = float(d.max())
            except Exception:
                length = float(np.hypot(x.ptp(), y.ptp()))
        else:
            length = dr.OUT_RES
        a = area[rid - 1]
        # long axis from the second moments, reported as a compass-free strike in [0, 180)
        xc, yc = x.mean(), y.mean()
        cov = np.cov(np.vstack([x - xc, y - yc]))
        w, v = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180
        rows.append(dict(rid=rid, area_km2=a, length_km=length / 1e3,
                         width_m=a * 1e6 / max(length, dr.OUT_RES), orient_deg=ang,
                         elong=float(np.sqrt(max(w[-1], 1e-9) / max(w[0], 1e-9))),
                         cx=xc, cy=yc,
                         r0=r0, r1=sl[0].stop, c0=c0, c1=sl[1].stop))
    tab = pd.DataFrame(rows).sort_values("area_km2", ascending=False).reset_index(drop=True)
    return lab, tab


class Labels:
    """Region labels for one ROI, keyed by ``(overpass, region id)``, saved on every change."""

    def __init__(self, name: str):
        self.name = name
        self.file = dr.out_dir(name) / "region_labels.npz"
        self.d: dict[tuple[str, int], str] = {}
        if self.file.exists():
            k = np.load(self.file, allow_pickle=True)
            self.d = {(str(a), int(b)): str(c) for a, b, c in
                      zip(k["key"], k["rid"], k["label"]) if str(c)}

    def get(self, key: str, rid: int) -> str:
        return self.d.get((key, int(rid)), "")

    def set(self, key: str, rid: int, label: str):
        if label:
            self.d[(key, int(rid))] = label
        else:
            self.d.pop((key, int(rid)), None)
        self.save()

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        items = sorted(self.d.items())
        np.savez_compressed(
            self.file,
            key=np.array([k for (k, _), _ in items] or [], dtype=object),
            rid=np.array([r for (_, r), _ in items] or [], dtype="int32"),
            label=np.array([v for _, v in items] or [], dtype=object))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([dict(key=k, rid=r, label=v) for (k, r), v in sorted(self.d.items())])


class RiftLabeller:
    """ipympl browser: one damage region at a time, pan underneath, a key to classify it.

    ``r`` rift, ``c`` crevasse, ``m`` mixed, ``o`` other, ``u`` un-label;
    ``n``/``p`` or the buttons to move, ``j`` jumps to the next unlabelled one.
    Build it in a notebook after ``%matplotlib widget``::

        import roi_rift_label as rl
        t = rl.RiftLabeller("Crosson", "LC08 2020-12-12 p007")
        t.show()
    """

    PAD = 1_500.0       # m of context around the region in the zoom panel

    def __init__(self, name: str, key: str, min_km2: float = MIN_KM2):
        import ipywidgets as W
        import matplotlib.pyplot as plt

        self.name, self.key = name, key
        self.lab, self.tab = regions(name, key, min_km2)
        if not len(self.tab):
            raise SystemExit(f"no damage region of {key} reaches {min_km2} km2")
        self.dn, self.T = load_pan(name, key)
        self.labels = Labels(name)
        self.i = 0

        self.fig, self.axs = plt.subplots(1, 2, figsize=(12.5, 6.2),
                                          gridspec_kw=dict(width_ratios=[1.6, 1]))
        self.fig.canvas.header_visible = False
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        self.w_status = W.HTML()
        self.w_prev = W.Button(description="◀ prev", layout=W.Layout(width="90px"))
        self.w_next = W.Button(description="next ▶", layout=W.Layout(width="90px"))
        self.w_jump = W.Button(description="next unlabelled (j)", layout=W.Layout(width="160px"))
        self.w_cls = W.ToggleButtons(options=[("rift (r)", "rift"), ("crevasse (c)", "crevasse"),
                                              ("mixed (m)", "mixed"), ("other (o)", "other"),
                                              ("— (u)", "")],
                                     value="", style=dict(button_width="110px"))
        self.w_prev.on_click(lambda _: self.step(-1))
        self.w_next.on_click(lambda _: self.step(+1))
        self.w_jump.on_click(lambda _: self.jump())
        self.w_cls.observe(self._on_toggle, "value")
        self.box = W.VBox([W.HBox([self.w_prev, self.w_next, self.w_jump]),
                           self.w_cls, self.w_status])

    # ---------------------------------------------------------------- drawing
    def _crop(self, r):
        """Pan crop and extent (km) around one region's bounding box."""
        x0, x1 = r.cx - self.PAD, r.cx + self.PAD
        y0, y1 = r.cy - self.PAD, r.cy + self.PAD
        xs, ys, _ = dr.target_grid(self.name)
        # .iloc on a mixed-dtype frame hands back a float Series, so the bbox needs recasting
        br0, br1, bc0, bc1 = (int(r.r0), int(r.r1), int(r.c0), int(r.c1))
        x0 = min(x0, xs[bc0]) - self.PAD / 3
        x1 = max(x1, xs[min(bc1, len(xs) - 1)]) + self.PAD / 3
        y1 = max(y1, ys[br0]) + self.PAD / 3
        y0 = min(y0, ys[min(br1, len(ys) - 1)]) - self.PAD / 3
        c0 = int(max(0, (x0 - self.T.c) / self.T.a))
        c1 = int(min(self.dn.shape[1], (x1 - self.T.c) / self.T.a))
        r1_ = int(min(self.dn.shape[0], (self.T.f - y0) / -self.T.e))
        r0_ = int(max(0, (self.T.f - y1) / -self.T.e))
        a = self.dn[r0_:r1_, c0:c1].astype("float32")
        a[a <= 0] = np.nan
        ext = (self.T.c + c0 * self.T.a, self.T.c + c1 * self.T.a,
               self.T.f + r1_ * self.T.e, self.T.f + r0_ * self.T.e)
        return a, [v / 1e3 for v in ext]

    def draw(self):
        r = self.tab.iloc[self.i]
        cur = self.labels.get(self.key, r.rid)
        a, ext = self._crop(r)
        xs, ys, _ = dr.target_grid(self.name)

        ax = self.axs[0]
        ax.clear()
        if np.isfinite(a).any():
            lo, hi = np.nanpercentile(a, [2, 98])
            ax.imshow(np.clip((a - lo) / max(hi - lo, 1), 0, 1), extent=ext, cmap="gray",
                      interpolation="nearest", origin="upper")
        ax.contour(xs / 1e3, ys / 1e3, (self.lab == r.rid).astype(float), levels=[0.5],
                   colors=COLOURS.get(cur, "#f5d90a"), linewidths=1.3)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_title(f"region {int(r.rid)}  |  {r.area_km2:.2f} km²  "
                     f"length {r.length_km:.2f} km  width {r.width_m:.0f} m  "
                     f"elong {r.elong:.1f}", fontsize=10)
        ax.tick_params(labelsize=7)

        ax = self.axs[1]
        ax.clear()
        step = max(1, self.dn.shape[0] // 700)
        sm = self.dn[::step, ::step].astype("float32")
        sm[sm <= 0] = np.nan
        b = rf.grid(self.name)[0]
        oe = (b[0] / 1e3, b[2] / 1e3, b[1] / 1e3, b[3] / 1e3)
        lo, hi = np.nanpercentile(sm, [2, 98])
        ax.imshow(np.clip((sm - lo) / max(hi - lo, 1), 0, 1), extent=oe, cmap="gray",
                  interpolation="nearest")
        ax.imshow(np.where(self.lab > 0, 1.0, np.nan), extent=oe, cmap="autumn",
                  alpha=0.45, interpolation="nearest")
        ax.plot([r.cx / 1e3], [r.cy / 1e3], "o", mfc="none", mec="#00e5ff", mew=2, ms=14)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("where in the ROI", fontsize=9)

        n = len(self.tab)
        done = sum(1 for j in self.tab.rid if self.labels.get(self.key, j))
        tally = {c: sum(1 for j in self.tab.rid if self.labels.get(self.key, j) == c)
                 for c in CLASSES}
        self.w_status.value = (
            f"<b>{self.key}</b> &nbsp; region {self.i + 1}/{n} &nbsp; "
            f"labelled {done}/{n} &nbsp;|&nbsp; "
            + " &nbsp; ".join(f"<span style='color:{COLOURS[c]}'>{c} {tally[c]}</span>"
                             for c in CLASSES))
        self.w_cls.unobserve(self._on_toggle, "value")
        self.w_cls.value = cur
        self.w_cls.observe(self._on_toggle, "value")
        self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- interaction
    def _on_toggle(self, ch):
        self.labels.set(self.key, self.tab.iloc[self.i].rid, ch["new"])
        self.draw()

    def _on_key(self, ev):
        if ev.key in KEYS:
            self.labels.set(self.key, self.tab.iloc[self.i].rid, KEYS[ev.key])
            self.step(+1) if KEYS[ev.key] else self.draw()
        elif ev.key in ("n", "right"):
            self.step(+1)
        elif ev.key in ("p", "left"):
            self.step(-1)
        elif ev.key == "j":
            self.jump()

    def step(self, d):
        self.i = int(np.clip(self.i + d, 0, len(self.tab) - 1))
        self.draw()

    def jump(self):
        for j in list(range(self.i + 1, len(self.tab))) + list(range(self.i + 1)):
            if not self.labels.get(self.key, self.tab.iloc[j].rid):
                self.i = j
                break
        self.draw()

    def show(self):
        from IPython.display import display
        self.draw()
        display(self.box)
        return self.fig


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Crosson"
    pairs = pd.read_csv(dr.out_dir(name) / "pairing.csv")
    ctrl = pairs[pairs.exact].sort_values("date")
    print(f"{name}: {len(ctrl)} control picks (same scene as their damage map)", flush=True)
    for r in ctrl.itertuples():
        if "--cache" in sys.argv:
            cache_pan(name, r.key)
        _, tab = regions(name, r.key)
        print(f"  {r.key}  damage {r.dmg_year}  {len(tab):4d} regions >= {MIN_KM2} km2, "
              f"{tab.area_km2.sum():6.1f} km2, longest {tab.length_km.max():5.1f} km", flush=True)
