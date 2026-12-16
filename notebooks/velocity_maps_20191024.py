"""Velocity maps for the short-baseline pairs that include 2019-10-24.

Mosaics each pair across both cubes that tile the ROI, using the grid
placement from ``ROIGrid.locate`` so partial windows land where they belong.
"""
from __future__ import annotations

import logging

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from cloudFreeImages import ROI, Cube, find_cubes
from cloudFreeImages.reference import Reference
from cloudFreeImages.roi import make_grid

logging.basicConfig(level=logging.WARNING)

OUT = "notebooks/results/velocity_20191024_short_pairs.png"
OUT_DIFF = "notebooks/results/velocity_diff_20191024_short_pairs.png"
TARGET = pd.Timestamp("2019-10-24")
DT_MAX = 32.5          # inclusive of the nominal 32-day Landsat repeat
BBOX = (-1_608_886 - 1e4, -286_925 - 1e4, -1_569_486 + 1e4, -251_379 + 1e4)

roi = ROI(bbox=BBOX, crs=3031)
cubes = find_cubes(roi)
opened = [Cube.open(c) for c in cubes]
grid = make_grid(roi, float(opened[0].ds.x.values[0]), float(opened[0].ds.y.values[0]))
ny, nx = grid.shape
print(f"ROI grid {ny} x {nx}")

# ---------------------------------------------------------------- #
# Which pairs                                                       #
# ---------------------------------------------------------------- #
# Landsat date_dt runs a hair under the nominal repeat (15.99998 for a
# 16-day pair), so a literal `>= 16` silently drops every Landsat 16-day
# pair.  Round before banding.
wanted: dict[str, dict] = {}
for cube in opened:
    p = cube.pairs
    hit = (p.date_1.dt.normalize() == TARGET) | (p.date_2.dt.normalize() == TARGET)
    sel = p[hit & (p.date_dt <= DT_MAX) & p.optical]
    for _, row in sel.iterrows():
        wanted.setdefault(row.granule, {
            "date_1": row.date_1, "date_2": row.date_2,
            "date_dt": row.date_dt, "platform": row.platform_1,
            "scene_1": row.scene_1, "scene_2": row.scene_2, "layers": {},
        })["layers"][cube.ref.name] = int(row.layer)

order = sorted(wanted, key=lambda g: (round(wanted[g]["date_dt"]), g))
print(f"\n{len(order)} distinct pairs with dt <= {DT_MAX:g} d including 2019-10-24:")
for g in order:
    w = wanted[g]
    print(f"  dt={w['date_dt']:6.2f}  {w['platform']:5s}  "
          f"{w['date_1']:%Y-%m-%d} -> {w['date_2']:%Y-%m-%d}  "
          f"cubes={len(w['layers'])}  {g[:70]}")

# ---------------------------------------------------------------- #
# Read + mosaic                                                     #
# ---------------------------------------------------------------- #
def blank():
    return np.full((ny, nx), np.nan, dtype="float32")


# Components are kept, not just speed: the difference against the reference is
# a vector difference, and |v| - |v_ref| would hide any change of direction.
pair_vx = {g: blank() for g in order}
pair_vy = {g: blank() for g in order}
ref_vx, ref_vy = blank(), blank()

for cube in opened:
    win = cube.window(grid)
    if win is None:
        continue
    xs, ys, col0, row0 = win
    here = [g for g in order if cube.ref.name in wanted[g]["layers"]]
    if not here:
        continue
    layers = [wanted[g]["layers"][cube.ref.name] for g in here]
    print(f"\n{cube.ref.name}: reading {len(layers)} layer(s) "
          f"over {ys.stop - ys.start} x {xs.stop - xs.start} cells")

    data = cube.read_layers(layers, xs, ys)
    vx, vy, valid = data["vx"], data["vy"], data["valid"]
    nyc, nxc = vx.shape[1], vx.shape[2]
    dst = (slice(row0, row0 + nyc), slice(col0, col0 + nxc))

    def fill(dest, src):
        """Cubes overlap: keep whatever is already there, fill the rest."""
        tgt = dest[dst]
        dest[dst] = np.where(np.isfinite(tgt), tgt, src.astype("float32"))

    for k, g in enumerate(here):
        fill(pair_vx[g], np.where(valid[k], vx[k], np.nan))
        fill(pair_vy[g], np.where(valid[k], vy[k], np.nan))

    ref = Reference.load(cube.ref, xs, ys)
    rvx, rvy = ref.for_year(2019)
    fill(ref_vx, rvx)
    fill(ref_vy, rvy)
    del data

speed = {g: np.hypot(pair_vx[g], pair_vy[g]) for g in order}
ref_speed = np.hypot(ref_vx, ref_vy)
#: |v_pair - v_ref|, the magnitude of the vector difference.
diff = {g: np.hypot(pair_vx[g] - ref_vx, pair_vy[g] - ref_vy) for g in order}

# ---------------------------------------------------------------- #
# Figure                                                            #
# ---------------------------------------------------------------- #
extent_km = tuple(v / 1000.0 for v in grid.extent)

# Pairs with no match anywhere carry no map; name them in the caption instead
# of spending a panel on an empty rectangle.
drawn = [g for g in order if np.isfinite(speed[g]).any()]
empty = [g for g in order if g not in drawn]

finite = np.concatenate([speed[g][np.isfinite(speed[g])] for g in drawn])
vmax = float(np.nanpercentile(np.concatenate([finite, ref_speed[np.isfinite(ref_speed)]]), 99))
vmax = np.ceil(vmax / 250) * 250
norm = Normalize(0, vmax)                 # one scale for every panel
cmap = plt.get_cmap("viridis").copy()
NODATA = "#dcd9d3"
cmap.set_bad(NODATA)                      # holes read the same as the margin

panels = [("ref", None)] + [("pair", g) for g in drawn]
ncols = 3
nrows = -(-len(panels) // ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.7 * nrows),
                         constrained_layout=True)
axes = np.atleast_1d(axes).ravel()

def scale_bar(ax, km=10):
    """A 10 km bar, bottom-right, in data (km) coordinates."""
    x0, x1, y0, y1 = extent_km
    pad = 0.06 * (x1 - x0)
    xa = x1 - pad - km
    ya = y0 + 0.055 * (y1 - y0)
    ax.plot([xa, xa + km], [ya, ya], color="white", lw=3.4, solid_capstyle="butt",
            zorder=5)
    ax.plot([xa, xa + km], [ya, ya], color="#20201e", lw=1.8, solid_capstyle="butt",
            zorder=6)
    ax.text(xa + km / 2, ya + 0.018 * (y1 - y0), f"{km} km", ha="center",
            va="bottom", fontsize=8, color="#20201e", zorder=6,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])


for ax, (kind, g) in zip(axes, panels):
    # Neutral ground so "no match" never reads as "slow".
    ax.set_facecolor(NODATA)
    field = ref_speed if kind == "ref" else speed[g]
    ax.imshow(np.ma.masked_invalid(field), extent=extent_km, origin="upper",
              cmap=cmap, norm=norm, interpolation="nearest")

    if kind == "ref":
        cover = np.isfinite(field).mean()
        ax.set_title("ITS_LIVE 2019 composite\n(annual mean — reference)",
                     fontsize=10, fontweight="bold")
        sub = f"{cover:.0%} of ROI defined"
    else:
        w = wanted[g]
        ok = np.isfinite(field)
        cover, med = ok.mean(), np.nanmedian(field[ok])
        ax.set_title(f"{w['platform']}   dt = {round(w['date_dt']):d} d\n"
                     f"{w['date_1']:%Y-%m-%d} → {w['date_2']:%Y-%m-%d}",
                     fontsize=10)
        tile = w["scene_1"].split("_")[5] if w["platform"].startswith("S2") \
            else "/".join([w["scene_1"].split("_")[2][:3], w["scene_1"].split("_")[2][3:]])
        sub = f"{tile}   {cover:.0%} matched   median {med:,.0f} m/yr"

    ax.text(0.035, 0.035, sub, transform=ax.transAxes, fontsize=8.5,
            color="#20201e", va="bottom",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="none", alpha=0.85))
    scale_bar(ax)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#b8b5ae")

for ax in axes[len(panels):]:
    ax.axis("off")

cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                  ax=axes.tolist(), shrink=0.72, aspect=34, pad=0.012)
cb.set_label("surface speed  (m yr$^{-1}$)", fontsize=10)
cb.outline.set_visible(False)

caption = ("grey = no credible match  ·  all panels share one colour scale  ·  "
           "ITS_LIVE v2, 120 m")
if empty:
    tiles = ", ".join(sorted(
        wanted[g]["scene_1"].split("_")[5] for g in empty))
    caption += (f"\ntwo further 10-day S2B pairs ({tiles}) matched nothing "
                "over this ROI and are not plotted")
fig.suptitle("Pine Island Glacier — velocity from the short-baseline pairs "
             "that use the 2019-10-24 image\n" + caption,
             fontsize=12.5, fontweight="bold")
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print(f"\nwrote {OUT}  (vmax {vmax:.0f} m/yr)")

# Per-pair coverage summary
print("\ncoverage / median speed:")
for g in order:
    f = speed[g]
    ok = np.isfinite(f)
    print(f"  dt={wanted[g]['date_dt']:6.2f}  {wanted[g]['platform']:5s} "
          f"matched {ok.mean():6.1%}  median {np.nanmedian(f[ok]) if ok.any() else float('nan'):7.0f} m/yr")

# ---------------------------------------------------------------- #
# Figure 2 — departure from the reference field                     #
# ---------------------------------------------------------------- #
dfinite = np.concatenate([diff[g][np.isfinite(diff[g])] for g in drawn])
dmax = float(np.percentile(dfinite, 98))
dmax = max(50.0, np.ceil(dmax / 50) * 50)
dnorm = Normalize(0, dmax)
dcmap = plt.get_cmap("Reds").copy()       # magnitude → one hue, light to dark
DNODATA = "#c3c7cd"                       # cool grey, so it cannot read as a low value
dcmap.set_bad(DNODATA)

ncols2 = 2
nrows2 = -(-len(drawn) // ncols2)
fig2, axes2 = plt.subplots(nrows2, ncols2, figsize=(5.0 * ncols2, 5.4 * nrows2),
                           constrained_layout=True)
axes2 = np.atleast_1d(axes2).ravel()

for ax, g in zip(axes2, drawn):
    w = wanted[g]
    field = diff[g]
    ok = np.isfinite(field)
    ax.set_facecolor(DNODATA)
    ax.imshow(np.ma.masked_invalid(field), extent=extent_km, origin="upper",
              cmap=dcmap, norm=dnorm, interpolation="nearest")

    # Reference speed contours orient the eye on the trunk without adding a
    # second colour scale.
    ax.contour(ref_speed, levels=[1000, 3000], extent=extent_km,
               origin="upper", colors="#33373d", linewidths=0.7, alpha=0.75)

    med = np.nanmedian(field[ok])
    p90 = np.nanpercentile(field[ok], 90)
    ax.set_title(f"{w['platform']}   dt = {round(w['date_dt']):d} d\n"
                 f"{w['date_1']:%Y-%m-%d} → {w['date_2']:%Y-%m-%d}", fontsize=10)
    tile = w["scene_1"].split("_")[5] if w["platform"].startswith("S2") \
        else "/".join([w["scene_1"].split("_")[2][:3], w["scene_1"].split("_")[2][3:]])
    ax.text(0.035, 0.035,
            f"{tile}   median |Δv| {med:,.0f}   p90 {p90:,.0f} m/yr",
            transform=ax.transAxes, fontsize=8.5, color="#20201e", va="bottom",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="none", alpha=0.85))
    scale_bar(ax)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#b8b5ae")

for ax in axes2[len(drawn):]:
    ax.axis("off")

cb2 = fig2.colorbar(mpl.cm.ScalarMappable(norm=dnorm, cmap=dcmap),
                    ax=axes2.tolist(), shrink=0.72, aspect=34, pad=0.012,
                    extend="max")
cb2.set_label(r"$|\vec{v}_{\rm pair} - \vec{v}_{\rm ref}|$   (m yr$^{-1}$)", fontsize=10)
cb2.outline.set_visible(False)

fig2.suptitle(
    "Pine Island Glacier — departure of each short-baseline pair from the "
    "ITS_LIVE 2019 composite\n"
    "vector difference magnitude  ·  grey = no credible match  ·  "
    "thin contours = reference speed at 1000 and 3000 m/yr\n"
    "the reference is an ANNUAL MEAN, so a steady offset on the trunk is "
    "seasonal signal, not pair error",
    fontsize=12, fontweight="bold")
fig2.savefig(OUT_DIFF, dpi=150, bbox_inches="tight", facecolor="white")
print(f"\nwrote {OUT_DIFF}  (vmax {dmax:.0f} m/yr)")

print("\ndeparture from reference:")
for g in drawn:
    f = diff[g]
    ok = np.isfinite(f)
    rel = np.nanmedian(f[ok] / np.maximum(ref_speed[ok], 1.0))
    print(f"  dt={wanted[g]['date_dt']:6.2f}  {wanted[g]['platform']:5s} "
          f"median |dv| {np.nanmedian(f[ok]):6.0f}  p90 {np.nanpercentile(f[ok], 90):6.0f}  "
          f"median rel {rel:6.1%}")
