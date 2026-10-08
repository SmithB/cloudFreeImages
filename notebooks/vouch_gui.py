"""Hand-vouch the cells that ITS_LIVE never vouches for, so they get a clear reference.

The FFT cloud test (fft_stack_classify.reference) builds each 480 m cell's
clear-sky reference spectrum, per austral summer, from the images ITS_LIVE
vouches for at that cell (il >= 0.5).  A cell with fewer than MIN_CAND such
images in a season gets no reference, so no image of that season is ever judged
there.  ``VouchTool`` steps through low-cloud overpasses, shades those cells on
each image, and lets you mark them clear by hand.  ``Vouches.rebuild`` then
rebuilds the per-season references with the hand vouches added to the ITS_LIVE
candidates.

Two stacks are set up (``STACKS``): "landsat" (fft_landsat_stack.py, LC08 2019-20,
one season) and "s2" (fft_stack_*.py, Sentinel-2 L1C 2018-21, four seasons).

Everything is on the epoch grid of the stack's classify.npz (spectra advected to
2019-12-15 with the ITS_LIVE composite velocity).  The tool draws each image in
its own frame and moves the overlay there: epoch cell centre (x, y) sits at
(x + vx dt, y + vy dt) in an image taken dt years after the epoch, the same
shift advect() uses.

Vetoes are the opposite: cells you judge cloudy in an image, wherever they are
(including cells ITS_LIVE vouches for).  A vetoed image is never a reference
candidate at that cell.  If vetoes leave a cell with too few vouchers, the cell
joins the editable region.

Hand vouches and vetoes are saved to <stack results>/manual_vouch.npz after every
change and reloaded by name.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from scipy import ndimage as ndi

from fft_stack_classify import EPOCH, MIN_CAND, departure, reference

TIERS = Path("results/stack_2019_20/tiers.csv")
THR = 0.3                                   # "clean" departure threshold of the FFT scripts
STACKS = {
    "landsat": dict(results=Path("results/spectral_fft_landsat"), label="Landsat 8, 2019-20"),
    "s2": dict(results=Path("results/spectral_fft"), label="Sentinel-2 L1C, 2018-21",
               image=lambda nm: f"downloads/fft_stack/{nm.replace(' ', '_')}_B04_60m.tif"),
}

# overlay colours (RGBA): ITS_LIVE vouches here in this image / nobody does / you did / you vetoed
C_IL = (0.16, 0.47, 0.84, 0.30)
C_OPEN = (0.92, 0.41, 0.20, 0.55)
C_HAND = (0.11, 0.69, 0.48, 0.55)
C_VETO = (0.85, 0.05, 0.55, 0.55)
IL_HERE, OPEN, HAND, VETO = 1, 2, 3, 4


def season_of(d):
    """Austral summer, named by its start year (Oct 2019 - Mar 2020 -> 2019)."""
    return d.year if d.month >= 7 else d.year - 1


def epoch_velocity(T, shape, cache):
    """ITS_LIVE 2019 composite vx, vy (m/yr) on the epoch grid, cached to *cache*."""
    if cache.exists():
        v = np.load(cache)
        if v["vx"].shape == shape:
            return v["vx"], v["vy"]
    from pyproj import CRS

    from cloudFreeImages.cloudmask import Image, composite_velocity
    grid = Image(np.zeros(shape, "float32"), T, CRS.from_epsg(3031), EPOCH, "grid")
    vx, vy = composite_velocity(grid, year=2019)
    np.savez_compressed(cache, vx=vx, vy=vy)
    return vx, vy


class Vouches:
    """An FFT stack, its never-vouched region per season, the hand vouches and the vetoes."""

    def __init__(self, stack="landsat", min_vouchers=MIN_CAND, path=None):
        cfg = STACKS[stack]
        self.stack, self.label, R = stack, cfg["label"], cfg["results"]
        c = np.load(R / "classify.npz", allow_pickle=True)
        self.names = list(c["names"])
        self.dates = pd.DatetimeIndex(c["dates"])
        self.files = list(c["files"]) if "files" in c.files else [cfg["image"](nm) for nm in self.names]
        self.T = Affine(*c["transform"])
        self.P = c["P"]
        self.il = c["il"]
        self.dep = c["dep_all"]                 # departure from the unfiltered reference
        self.season = np.array([season_of(d) for d in self.dates])
        self.seasons = sorted(set(self.season))
        self.sidx = np.searchsorted(self.seasons, self.season)
        ref_il = c["ref_il"]
        self.ref_il = ref_il if ref_il.ndim == 4 else ref_il[None]      # (season, band, ny, nx)
        self.scales_m = c["scales_m"]
        self.valid = np.isfinite(self.P).all(1)
        self.il_vouched = self.valid & (self.il >= 0.5)
        self.min_vouchers = min_vouchers
        self.n, self.ny, self.nx = self.il.shape
        self.vx, self.vy = epoch_velocity(self.T, (self.ny, self.nx), R / "velocity_epoch.npz")
        self.dt = np.array([(d - EPOCH).total_seconds() / (365.25 * 86400) for d in self.dates])
        self.xc = self.T.c + (np.arange(self.nx) + 0.5) * self.T.a
        self.yc = self.T.f + (np.arange(self.ny) + 0.5) * self.T.e
        self.path = Path(path) if path is not None else R / "manual_vouch.npz"
        self.hand = np.zeros((self.n, self.ny, self.nx), bool)
        self.veto = np.zeros_like(self.hand)
        self.load()
        self.update_region()

    def _in(self, s, a):
        return a[self.sidx == s]

    def update_region(self):
        """Per season: cells with data where ITS_LIVE (minus vetoes) is too thin for a reference."""
        il = self.il_vouched & ~self.veto
        self.region = np.stack([(self._in(s, il).sum(0) < self.min_vouchers) & self._in(s, self.valid).any(0)
                                for s in range(len(self.seasons))])

    # ---- persistence ------------------------------------------------------
    def load(self):
        if not self.path.exists():
            return
        d = np.load(self.path, allow_pickle=True)
        idx = {nm: i for i, nm in enumerate(self.names)}
        veto = d["veto"] if "veto" in d.files else np.zeros_like(d["vouched"])
        for nm, m, x in zip(d["names"], d["vouched"], veto):
            if nm in idx and m.shape == self.hand.shape[1:]:
                self.hand[idx[nm]] = m
                self.veto[idx[nm]] = x

    def save(self):
        keep = self.hand.any((1, 2)) | self.veto.any((1, 2))
        np.savez_compressed(self.path, names=np.array(self.names)[keep], vouched=self.hand[keep],
                            veto=self.veto[keep], min_vouchers=self.min_vouchers,
                            saved=str(pd.Timestamp.now("UTC")))

    # ---- per-image geometry -------------------------------------------------
    def region_of(self, i):
        return self.region[self.sidx[i]]

    def togglable(self, i):
        """Cells of image i that can be hand-vouched: in the region, with data, not IL-vouched, not vetoed."""
        return self.region_of(i) & self.valid[i] & ~self.il_vouched[i] & ~self.veto[i]

    def vetoable(self, i):
        return self.valid[i].copy()

    def set_veto(self, i, cells, on):
        self.veto[i][cells] = on
        if on:
            self.hand[i][cells] = False
        self.update_region()

    def state(self, i):
        s = np.zeros((self.ny, self.nx), "uint8")
        reg = self.region_of(i) & self.valid[i]
        s[reg & self.il_vouched[i]] = IL_HERE
        s[reg & ~self.il_vouched[i]] = OPEN
        s[reg & self.hand[i]] = HAND
        s[self.valid[i] & self.veto[i]] = VETO
        return s

    def image_xy(self, i):
        """Image-frame map coordinates (m) of every epoch cell centre for image i."""
        X, Y = np.meshgrid(self.xc, self.yc)
        return X + self.vx * self.dt[i], Y + self.vy * self.dt[i]

    def to_image_frame(self, i, a, order=0):
        """Resample an epoch-grid array into image i's frame (on the same 480 m grid)."""
        r, c = np.mgrid[0:self.ny, 0:self.nx].astype("float32")
        coords = [r + self.vy * self.dt[i] / self.T.a, c - self.vx * self.dt[i] / self.T.a]
        a = np.asarray(a, "float32")
        ok = np.isfinite(a)
        out = ndi.map_coordinates(np.where(ok, a, 0), coords, order=order, cval=0)
        okw = ndi.map_coordinates(ok.astype("float32"), coords, order=0, cval=0) > 0.5
        return np.where(okw, out, np.nan)

    @property
    def extent(self):
        T = self.T
        return (T.c, T.c + T.a * self.nx, T.f + T.e * self.ny, T.f)

    # ---- bookkeeping -------------------------------------------------------
    def clean_share(self, i):
        d = self.dep[i][np.isfinite(self.dep[i])]
        return np.mean(d < THR) if d.size > 50 else np.nan

    def il_share(self, i):
        m = self.valid[i] & np.isfinite(self.il[i])
        return np.mean(self.il[i][m] >= 0.5) if m.sum() > 50 else np.nan

    def counts(self):
        """Per season and cell: ITS_LIVE + hand vouchers, less vetoes."""
        v = (self.il_vouched | (self.hand & self.valid)) & ~self.veto
        return np.stack([self._in(s, v).sum(0) for s in range(len(self.seasons))])

    def coverage(self, season=None):
        """Region size, cells that could reach min_vouchers, and cells still short.

        Counted in (season, cell) pairs; pass a season (start year) for one season.
        """
        n = self.counts()
        nvalid = np.stack([self._in(s, self.valid).sum(0) for s in range(len(self.seasons))])
        sel = slice(None) if season is None else [self.seasons.index(season)]
        reg = self.region[sel]
        return dict(region=int(reg.sum()), reachable=int((reg & (nvalid[sel] >= self.min_vouchers)).sum()),
                    still_open=int((reg & (n[sel] < self.min_vouchers)).sum()))

    def cell_spectra(self, i, r, c):
        """Spectra at epoch cell (r, c) for image i's season.

        The reference is the current one (ITS_LIVE + hand vouches, less vetoes); where
        that has too few candidates, the unfiltered (all-image) reference stands in.
        "Compatible" = within THR (RMS log10) of that reference.
        """
        ii = np.flatnonzero(self.sidx == self.sidx[i])
        P = self.P[ii][:, :, r:r + 1, c:c + 1]
        ok = self.valid[ii][:, r, c]
        kind = "ITS_LIVE + hand"
        cand = (ok & ((self.il[ii][:, r, c] >= 0.5) | self.hand[ii][:, r, c]) & ~self.veto[ii][:, r, c])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref, nmem, _ = reference(P, cand[:, None, None])
            if not np.isfinite(ref).all():
                kind = "unfiltered (too few vouched)"
                ref, nmem, _ = reference(P, ok[:, None, None])
        ref, spec = ref[:, 0, 0], P[:, :, 0, 0]
        with np.errstate(invalid="ignore"):
            dist = np.sqrt(np.mean((spec - ref) ** 2, 1))
        return dict(ref=ref, kind=kind, n_members=int(nmem[0, 0]), n_cand=int(cand.sum()),
                    spectra=spec, valid=ok, dist=dist, compatible=ok & (dist <= THR),
                    names=[self.names[j] for j in ii], k=int(np.flatnonzero(ii == i)[0]))

    def rebuild(self):
        """Per-season references and departures: ITS_LIVE + hand-vouched candidates, less vetoes."""
        cand = self.valid & ((self.il >= 0.5) | self.hand) & ~self.veto
        nb = self.P.shape[1]
        ref = np.full((len(self.seasons), nb, self.ny, self.nx), np.nan, "float32")
        nmem = np.zeros((len(self.seasons), self.ny, self.nx), "int16")
        spread = np.full_like(nmem, np.nan, dtype="float32")
        dep = np.full_like(self.dep, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # cells with no candidates
            for s in range(len(self.seasons)):
                ii = self.sidx == s
                ref[s], nmem[s], spread[s] = reference(self.P[ii], cand[ii])
                dep[ii] = departure(self.P[ii], ref[s])
        return dict(ref=ref, nmem=nmem, spread=spread, dep=dep)


def low_cloud_names(tiers=TIERS, max_tier=2, sensor="LC08"):
    """Landsat: names at tier <= max_tier in the 2019-20 tiering, and their labels."""
    t = pd.read_csv(tiers, parse_dates=["date"])
    t = t[(t.sensor == sensor) & (t.tier <= max_tier)].sort_values("date")
    return list(t.name), {r.name: f"tier {r.tier}, clean {r.clean_share:.2f}" for r in t.itertuples()}


def low_cloud_by_departure(v: Vouches, min_clean=0.5, seasons=None):
    """Stacks without a tiering (S2): images whose share of cells with departure < THR
    from the unfiltered per-season reference is at least *min_clean*, and their labels.

    *seasons* (start years) limits the list.  The label's "open" count is the cells still
    short of vouchers where this image has data, looks clear (departure < THR) and isn't
    already counted, i.e. where a vouch would help.
    """
    n = v.counts()
    names, info = [], {}
    for i in np.argsort(v.dates):
        if seasons is not None and v.season[i] not in seasons:
            continue
        cl, il = v.clean_share(i), v.il_share(i)
        if cl >= min_clean:
            s = v.sidx[i]
            still = v.region[s] & (n[s] < v.min_vouchers)
            help_ = still & v.valid[i] & (v.dep[i] < THR) & ~v.hand[i] & ~v.veto[i] & ~v.il_vouched[i]
            nm = v.names[i]
            names.append(nm)
            info[nm] = (f"{v.season[i]}-{(v.season[i] + 1) % 100:02d}, clean {cl:.2f}, "
                        f"ITS_LIVE {'-' if np.isnan(il) else f'{il:.2f}'}, open {int(help_.sum()):,}")
    return names, info


def read_gray(path, max_px=1000):
    with rasterio.open(path) as s:
        f = max(1, int(np.ceil(max(s.shape) / max_px)))
        a = s.read(1, out_shape=(s.height // f, s.width // f), resampling=Resampling.average).astype("float32")
        b = s.bounds
    a[a == 0] = np.nan
    lo, hi = np.nanpercentile(a, [2, 98]) if np.isfinite(a).any() else (0, 1)
    return a, (b.left, b.right, b.bottom, b.top), lo, hi


class VouchTool:
    """ipympl + ipywidgets browser for hand-vouching never-vouched cells.

    Left: the red band (2-98% stretch) with the region shaded (orange = nobody
    vouches here, green = you did, blue = ITS_LIVE vouches here in this image)
    and your vetoes in magenta.
    Right: departure from the unfiltered reference, with the region outlined in
    green and the vetoes in magenta.

    Vouch modes act inside the region: click a patch (toggles the connected
    orange/green patch under the cursor), click a cell, or draw a polygon.  Veto
    modes act anywhere the image has data: click a cell, click a patch (the
    connected cells departing > THR from the unfiltered reference), or draw a
    polygon.  Patches stop at the edge of the current view, so zoom in to keep
    them small.  Polygon modes: each click adds a corner; double-click or "apply
    polygon" closes it and acts on every cell whose centre is inside; "undo
    corner" and "cancel polygon" fix mistakes.  Clicks work on either panel.  "plot spectrum" arms the next click to show
    that cell's spectra in an inset (it follows the cell when you change image);
    "clear spectra" removes it.  The matplotlib toolbar's zoom and pan work as
    usual (deactivate them to draw).
    """

    def __init__(self, v: Vouches, names=None, info=None):
        import ipywidgets as W
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter

        self.v = v
        if names is None:
            names, info = low_cloud_names() if v.stack == "landsat" else low_cloud_by_departure(v)
        self.order = [v.names.index(nm) for nm in names if nm in v.names]
        self.info = info or {}
        self.k = 0
        self._img = {}
        self._relabel = False
        self._spec_cell = None                  # epoch (r, c) whose spectra are shown
        self._spec_artists = []
        self._inset = None
        self._poly = []                         # polygon corners clicked so far (image-frame m)
        self._poly_artists = []
        self._note = ""                         # what the last polygon did, shown in the status line

        with plt.ioff():
            self.fig, (self.ax, self.ax2) = plt.subplots(1, 2, figsize=(13, 6.3), sharex=True, sharey=True,
                                                         layout="constrained")
        self.fig.canvas.header_visible = False
        self.fig.canvas.toolbar_position = "top"
        e = v.extent
        self.h_img = self.ax.imshow(np.zeros((2, 2)), cmap="gray", extent=e, interpolation="nearest")
        self.h_ovl = self.ax.imshow(np.zeros((v.ny, v.nx, 4)), extent=e, interpolation="nearest")
        self.h_dep = self.ax2.imshow(np.full((v.ny, v.nx), np.nan), cmap="inferno", vmin=0, vmax=1, extent=e,
                                     interpolation="nearest")
        self.ax2.set_facecolor("#e1e0d9")
        self.fig.colorbar(self.h_dep, ax=self.ax2, shrink=0.8, label="RMS log10 departure")
        self._contours = []
        km = FuncFormatter(lambda x, _: f"{x / 1e3:.0f}")
        for ax in (self.ax, self.ax2):
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
            ax.set_aspect("equal")
            ax.xaxis.set_major_formatter(km)
            ax.yaxis.set_major_formatter(km)
            ax.set_xlabel("x (km, EPSG:3031)")
        self.ax.set_ylabel("y (km)")
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        self.w_pick = W.Dropdown(options=[(self._label(i), j) for j, i in enumerate(self.order)],
                                 layout=W.Layout(width="330px"))
        self.w_prev = W.Button(description="◀ prev", layout=W.Layout(width="80px"))
        self.w_next = W.Button(description="next ▶", layout=W.Layout(width="80px"))
        self.w_mode = W.ToggleButtons(options=["vouch patch", "vouch cell", "polygon vouch", "polygon un-vouch",
                                               "veto patch", "veto cell", "polygon veto", "polygon un-veto"],
                                      style=dict(button_width="105px"))
        self.w_all = W.Button(description="vouch all here", button_style="success")
        self.w_none = W.Button(description="clear vouches", button_style="warning")
        self.w_unveto = W.Button(description="clear vetoes", button_style="warning")
        self.w_spec = W.ToggleButton(description="plot spectrum", icon="line-chart",
                                     tooltip="the next click on either panel plots that cell's spectra")
        self.w_unspec = W.Button(description="clear spectra")
        self.w_status = W.HTML()
        self.w_prev.on_click(lambda _: self._step(-1))
        self.w_next.on_click(lambda _: self._step(1))
        self.w_pick.observe(lambda ch: self._goto(ch["new"]), names="value")
        self.w_mode.observe(lambda ch: self._cancel_polygon(), names="value")
        self.w_apply = W.Button(description="apply polygon", button_style="info")
        self.w_undo = W.Button(description="undo corner")
        self.w_cancel = W.Button(description="cancel polygon")
        self.w_apply.on_click(lambda _: self._apply_polygon())
        self.w_undo.on_click(lambda _: self._undo_corner())
        self.w_cancel.on_click(lambda _: self._cancel_polygon())
        self.w_all.on_click(lambda _: self._set_all(True))
        self.w_none.on_click(lambda _: self._set_all(False))
        self.w_unveto.on_click(lambda _: self._clear_vetoes())
        self.w_unspec.on_click(lambda _: self._clear_spectra())
        self.ui = W.VBox([W.HBox([self.w_prev, self.w_pick, self.w_next, self.w_all, self.w_none, self.w_unveto]),
                          W.HBox([self.w_mode, self.w_spec, self.w_unspec]),
                          W.HBox([self.w_apply, self.w_undo, self.w_cancel]), self.w_status, self.fig.canvas])
        self._draw_image()

    # ---- display -----------------------------------------------------------
    def _ipython_display_(self):
        from IPython.display import display
        display(self.ui)

    @property
    def i(self):
        return self.order[self.k]

    def _label(self, i):
        nm = self.v.names[i]
        n_open = int(self.v.togglable(i).sum())
        n_veto = int((self.v.veto[i] & self.v.valid[i]).sum())
        return f"{nm}  {self.info.get(nm, '')}  ({n_open} open{f', {n_veto} vetoed' if n_veto else ''})"

    def _draw_image(self):
        i, v = self.i, self.v
        self._cancel_polygon(draw=False)        # corners are in the old image's frame
        self._note = ""
        if i not in self._img:
            self._img[i] = read_gray(v.files[i])
        a, e, lo, hi = self._img[i]
        self.h_img.set_data(a)
        self.h_img.set_extent(e)
        self.h_img.set_clim(lo, hi)
        self.h_dep.set_data(v.to_image_frame(i, v.dep[i], order=1))
        self.ax.set_title(f"{v.label}: {v.names[i]}")
        self.ax2.set_title("departure (green = region, magenta = vetoed)")
        self._draw_overlay()
        if self._spec_cell is not None:         # same place, new image
            self._plot_spectrum(*self._spec_cell)

    def _draw_overlay(self):
        i, v = self.i, self.v
        s = v.to_image_frame(i, v.state(i).astype("float32"))
        rgba = np.zeros(s.shape + (4,))
        for code, col in [(IL_HERE, C_IL), (OPEN, C_OPEN), (HAND, C_HAND), (VETO, C_VETO)]:
            rgba[s == code] = col
        self.h_ovl.set_data(rgba)
        for c in self._contours:
            c.remove()
        self._contours = []
        for m, col in [(v.region_of(i) & v.valid[i], "#1baf7a"), (v.veto[i] & v.valid[i], "#d90d8c")]:
            if m.any():
                f = np.nan_to_num(v.to_image_frame(i, m.astype("float32")))
                self._contours.append(self.ax2.contour(f, levels=[0.5], colors=[col], linewidths=1.2,
                                                       extent=v.extent, origin="upper"))
        self._status()
        self.fig.canvas.draw_idle()

    def _status(self):
        i, v = self.i, self.v
        nm = v.names[i]
        st = v.state(i)
        yr = int(v.season[i])
        cov = v.coverage(yr)
        info = f" &middot; {self.info[nm]}" if nm in self.info else ""
        vt = v.veto[i] & v.valid[i]
        n_veto, n_veto_il = int(vt.sum()), int((vt & v.il_vouched[i]).sum())
        self.w_status.value = (
            f"<b>{nm}</b> ({self.k + 1}/{len(self.order)}){info}<br>"
            f"region cells in this image: <span style='color:#2a78d6'>ITS_LIVE-vouched {np.sum(st == IL_HERE)}</span>"
            f" &middot; <span style='color:#eb6834'>open {np.sum(st == OPEN)}</span>"
            f" &middot; <span style='color:#1baf7a'>hand-vouched {np.sum(st == HAND)}</span>"
            f" &middot; <span style='color:#d90d8c'>vetoed {n_veto} ({n_veto_il} of them ITS_LIVE-vouched)</span><br>"
            f"season {yr}-{(yr + 1) % 100:02d} ({np.sum(v.season == yr)} overpasses): {cov['region']} cells had "
            f"fewer than {v.min_vouchers} vouchers ({cov['reachable']} with data in at least {v.min_vouchers} "
            f"images); <b>{cov['still_open']}</b> still have too few &middot; saved to {v.path}"
            + (f"<br><i>{self._note}</i>" if self._note else ""))

    # ---- navigation --------------------------------------------------------
    def _step(self, d):
        self.w_pick.value = (self.k + d) % len(self.order)

    def _goto(self, k):
        if self._relabel or k is None:
            return
        self.k = k
        self._draw_image()

    def _changed(self):
        self.v.save()
        opts = list(self.w_pick.options)
        opts[self.k] = (self._label(self.i), self.k)
        self._relabel = True                    # replacing options resets the value; ignore that
        try:
            self.w_pick.options = opts
            self.w_pick.value = self.k
        finally:
            self._relabel = False
        self._draw_overlay()

    # ---- editing -----------------------------------------------------------
    def _in_view(self):
        """Epoch cells whose image-frame centre is inside the current (zoomed) view."""
        X, Y = self.v.image_xy(self.i)
        (x0, x1), (y0, y1) = sorted(self.ax.get_xlim()), sorted(self.ax.get_ylim())
        return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)

    def _nearest_cell(self, x, y):
        X, Y = self.v.image_xy(self.i)
        d2 = (X - x) ** 2 + (Y - y) ** 2
        r, c = np.unravel_index(np.argmin(d2), d2.shape)
        return (r, c) if d2[r, c] <= self.v.T.a ** 2 else None

    def _on_click(self, ev):
        if ev.inaxes not in (self.ax, self.ax2) or ev.button != 1:
            return
        if self.w_spec.value:
            if not (self.fig.canvas.toolbar is not None and getattr(self.fig.canvas.toolbar, "mode", "")):
                rc = self._nearest_cell(ev.xdata, ev.ydata)
                if rc is not None:
                    self._plot_spectrum(*rc)
                    self.w_spec.value = False
            return
        if self.fig.canvas.toolbar is not None and getattr(self.fig.canvas.toolbar, "mode", ""):
            return
        if self.w_mode.value.startswith("polygon"):
            if ev.dblclick:                     # its first click already added this corner
                self._apply_polygon()
            else:
                self._poly.append((ev.xdata, ev.ydata))
                self._draw_polygon()
            return
        rc = self._nearest_cell(ev.xdata, ev.ydata)
        if rc is None:
            return
        if self.w_mode.value.startswith("veto"):
            return self._click_veto(rc)
        tog = self.v.togglable(self.i)
        if not tog[rc]:
            return
        if self.w_mode.value == "vouch patch":
            lab, _ = ndi.label(tog & self._in_view(), structure=np.ones((3, 3)))
            cells = lab == lab[rc]
        else:
            cells = np.zeros_like(tog)
            cells[rc] = True
        self.v.hand[self.i][cells] = not self.v.hand[self.i][rc]
        self._changed()

    # ---- polygons ----------------------------------------------------------
    def _draw_polygon(self, draw=True):
        for a in self._poly_artists:
            a.remove()
        self._poly_artists = []
        if self._poly:
            x, y = np.array(self._poly).T
            col = "#d10d8c" if "veto" in self.w_mode.value else "#1baf7a"
            for ax in (self.ax, self.ax2):
                self._poly_artists += ax.plot(x, y, "-o", color=col, ms=5, lw=1.5, mfc="white")
                if len(x) >= 3:                 # dashed closing edge
                    self._poly_artists += ax.plot([x[-1], x[0]], [y[-1], y[0]], "--", color=col, lw=1)
        if draw:
            self.fig.canvas.draw_idle()

    def _undo_corner(self):
        if self._poly:
            self._poly.pop()
            self._draw_polygon()

    def _cancel_polygon(self, draw=True):
        self._poly = []
        self._draw_polygon(draw)

    def _apply_polygon(self):
        """Set (or unset) the current mode's label on every cell whose image-frame centre is inside."""
        from matplotlib.path import Path as MPath
        if len(self._poly) < 3 or not self.w_mode.value.startswith("polygon"):
            return
        X, Y = self.v.image_xy(self.i)
        inside = MPath(self._poly).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
        mode = self.w_mode.value
        self._cancel_polygon(draw=False)
        v, i = self.v, self.i
        inside &= v.valid[i]
        if "veto" in mode:
            on = mode == "polygon veto"
            n = int((inside & (v.veto[i] != on)).sum())
            v.set_veto(i, inside, on)
            self._note = f"last polygon: {'vetoed' if on else 'un-vetoed'} {n} of {int(inside.sum())} cells with data"
        else:
            on = mode == "polygon vouch"
            tog = inside & v.togglable(i)
            n = int((tog & (v.hand[i] != on)).sum())
            v.hand[i][tog] = on
            skip = [(int((inside & v.il_vouched[i] & ~v.veto[i]).sum()), "already ITS_LIVE-vouched"),
                    (int((inside & v.veto[i]).sum()), "vetoed (un-veto them first)"),
                    (int((inside & ~v.region_of(i) & ~v.il_vouched[i] & ~v.veto[i]).sum()),
                     "outside the region (enough vouchers already)")]
            self._note = (f"last polygon: {'vouched' if on else 'un-vouched'} {n} of {int(inside.sum())} cells "
                          f"with data; skipped " + ", ".join(f"{k} {why}" for k, why in skip if k) if any(k for k, _ in skip)
                          else f"last polygon: {'vouched' if on else 'un-vouched'} {n} of {int(inside.sum())} cells with data")
        self._changed()

    def _click_veto(self, rc):
        i, v = self.i, self.v
        ok = v.vetoable(i)
        if not ok[rc]:
            return
        on = not v.veto[i][rc]
        if self.w_mode.value == "veto patch":
            # the connected cells departing > THR (un-veto: vetoed cells), within the current view
            m = ((ok & (v.dep[i] > THR)) if on else (ok & v.veto[i])) & self._in_view()
            if not m[rc]:
                return
            lab, _ = ndi.label(m, structure=np.ones((3, 3)))
            cells = lab == lab[rc]
        else:
            cells = np.zeros_like(ok)
            cells[rc] = True
        v.set_veto(i, cells, on)
        self._changed()

    # ---- spectra -----------------------------------------------------------
    def _clear_spectra(self):
        for a in self._spec_artists:
            a.remove()
        self._spec_artists = []
        if self._inset is not None:
            self._inset.remove()
            self._inset = None
        self._spec_cell = None
        self.fig.canvas.draw_idle()

    def _plot_spectrum(self, r, c):
        i, v = self.i, self.v
        self._clear_spectra()
        self._spec_cell = (r, c)
        X, Y = v.image_xy(i)
        x, y = X[r, c], Y[r, c]
        for ax in (self.ax, self.ax2):
            self._spec_artists += ax.plot(x, y, marker="s", ms=9, mfc="none", mec="#00e5ff", mew=2)
        if not v.valid[i][r, c]:
            self.fig.canvas.draw_idle()
            return
        d = v.cell_spectra(i, r, c)
        # white card behind the inset and its tick labels, which sit outside the inset box
        from matplotlib.patches import Rectangle
        self._spec_artists.append(self.ax2.add_patch(Rectangle(
            (0.36, 0.40), 0.635, 0.595, transform=self.ax2.transAxes, fc="white", ec="#898781", lw=0.8,
            alpha=0.95, zorder=4.5)))
        ins = self.ax2.inset_axes([0.46, 0.50, 0.52, 0.42], zorder=5)
        self._inset = ins
        ins.set_facecolor("white")
        xb = np.arange(d["spectra"].shape[1])
        for j in np.flatnonzero(d["compatible"]):
            if j != d["k"]:
                ins.plot(xb, d["spectra"][j], color="#7d7b74", lw=0.7, alpha=0.8)
        n_comp = int(d["compatible"].sum() - d["compatible"][d["k"]])
        ins.plot([], [], color="#7d7b74", lw=0.7, label=f"compatible (≤{THR}): {n_comp}")
        if np.isfinite(d["ref"]).all():
            ins.plot(xb, d["ref"], color="#0b0b0b", lw=3, label=f"reference, {d['kind']} ({d['n_members']} members)")
        else:
            ins.plot([], [], " ", label="no reference here")
        ins.plot(xb, d["spectra"][d["k"]], color="#00b3cc", lw=2.2, marker="o", ms=4,
                 label=f"this image (departure {d['dist'][d['k']]:.2f})")
        ins.set_xticks(xb, [f"{a:.0f}" for a in v.scales_m], fontsize=7)
        ins.tick_params(labelsize=7)
        ins.set_xlabel("band start (m)", fontsize=7, labelpad=1)
        ins.set_ylabel("log10 power", fontsize=7, labelpad=1)
        ins.set_title(f"{v.names[i]} at x {x / 1e3:.1f}, y {y / 1e3:.1f} km", fontsize=8, pad=3)
        ins.legend(fontsize=6.5, frameon=False, loc="best")
        self.fig.canvas.draw_idle()

    def _clear_vetoes(self):
        self.v.set_veto(self.i, slice(None), False)
        self._changed()

    def _set_all(self, on):
        tog = self.v.togglable(self.i)
        self.v.hand[self.i][tog] = on
        if not on:
            self.v.hand[self.i][:] = False
        self._changed()
