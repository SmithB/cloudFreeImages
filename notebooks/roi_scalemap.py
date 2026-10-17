"""Scale map of the 15 m panchromatic band for an ROI's low-cloud overpasses, one directory a season.

``roi_fft.py`` builds its spectra from the red band averaged to 60 m, because
that is what the cloud test needs: six octave bands from 120-240 m up to
3840-7680 m, in 7.68 km windows, which is where cloud and ice look different.
This runs the same transform (surfStats' ``scale_map_fft2``, through
:func:`cloudFreeImages.fftspectra.band_power`) on the panchromatic band at its
native 15 m, so the six bands are **30-60, 60-120, 120-240, 240-480, 480-960
and 960-1920 m** -- the scales crevasses and rifts live at -- in 1.92 km
windows.

Two pieces of arithmetic make the output line up with everything else:

- With six bands the window is 2 x 64 = 128 px and the cells are N/4 = 32 px
  apart.  At 15 m that is 480 m, the same cell size the 60 m spectra use, and
  the output transforms coincide to 7.5 m: the cloud mask in
  ``results/<roi>/classify.npz`` applies to these maps cell for cell.
- Landsat's panchromatic pixel edges sit half a pan pixel off the 30 m grid
  (x and y both 7.5 mod 15 in EPSG:3031), so the grid here is the 60 m grid
  nudged by 7.5 m rather than snapped to it.  Warping onto the unshifted grid
  would interpolate every pixel, and the 30-60 m band -- the one this is for
  -- is what bilinear blur destroys first.

Each overpass's band is read from the requester-pays ``usgs-landsat`` bucket,
mosaicked over the ROI, turned into TOA reflectance, mapped, and deleted: the
map is ~4 MB, the band ~90 MB.

Run from notebooks/, after roi_select.py:

    MALLOC_ARENA_MAX=2 python roi_scalemap.py Crosson [workers]
    MALLOC_ARENA_MAX=2 python roi_scalemap.py Crosson 2 --min-clear 0.9

With no ``--min-clear`` the overpasses are the picks of ``selection.csv`` --
the clearest of each season in each solar-geometry box.  ``--min-clear X``
takes instead every overpass of ``summary.csv`` whose rift-zone share reaches
X.  Writes results/<roi>/scalemap/<season>/<overpass>.tif, six float32 bands
of log10 power, plus index.csv per season.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import roi_fft as rf

PAN_RES = 15.0      # m, the panchromatic band's native resolution
PAN_PHASE = 7.5     # m, where its pixel edges fall (x and y both 7.5 mod 15 in EPSG:3031)
N_LW = 64           # six octave bands: 30-60, 60-120, ..., 960-1920 m
DEC = 32            # output cells every 32 x 15 m = 480 m, as in roi_fft
BAND = "pan"
ZONE = "clear_rift_zone"
FAMILY = "descending"   # the ascending passes are a different illumination; map them with --family


@lru_cache
def pan_grid(name: str):
    """``(bbox, transform, shape)`` of the 15 m grid: roi_fft's grid moved onto Landsat's pan phase."""
    from affine import Affine
    bbox, T, shp = rf.grid(name)
    dx = (PAN_PHASE - bbox[0]) % PAN_RES - PAN_RES      # the nudge that puts the edge on 7.5 mod 15
    dy = (PAN_PHASE - bbox[1]) % PAN_RES - PAN_RES
    b = (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)
    k = int(round(rf.RES / PAN_RES))
    return b, Affine(PAN_RES, 0, b[0], 0, -PAN_RES, b[3]), (shp[0] * k, shp[1] * k)


def season_dir(season: int) -> str:
    """'2014' (the year of its January) -> '2013-14'."""
    return f"{season - 1}-{season % 100:02d}"


def out_file(name: str, season: int, key: str) -> Path:
    return (Path(f"results/{name.lower()}/scalemap") / season_dir(season)
            / (key.replace(" ", "_") + "_B8_scalemap.tif"))


def one(key: str, ids: str, name: str, season: int) -> tuple[str, str]:
    """Map one overpass: read its pan band, write the six-band GeoTIFF, drop the band."""
    import logging

    import rasterio
    from rasterio.crs import CRS

    from cloudFreeImages.downloader import download_scenes_mosaic
    from cloudFreeImages.fftspectra import band_power, geometry, output_transform
    logging.basicConfig(level=logging.WARNING)
    dst = out_file(name, season, key)
    if dst.exists():
        return key, str(dst)
    bbox, T, shp = pan_grid(name)
    tmp = Path(tempfile.mkdtemp(prefix="roi_scalemap_"))
    try:
        got = download_scenes_mosaic(ids.split(";"), bbox=bbox, bbox_crs=3031, dst_crs=3031,
                                     bands=[BAND], resolution=PAN_RES, out_dir=tmp)
        if BAND not in got:
            return key, "FAILED: no pan band"
        with rasterio.open(got[BAND]) as src:
            if (src.shape != shp or abs(src.transform.c - T.c) > 1e-6
                    or abs(src.transform.f - T.f) > 1e-6):
                return key, f"FAILED: grid {src.shape} {src.transform.c},{src.transform.f} != {shp} {T.c},{T.f}"
            dn = src.read(1)
        # TOA reflectance, with 0 for both the fill value and anything the log cannot take,
        # as in roi_fft.one.  No seam repair: that is for the dark lines reduced-resolution
        # JPEG2000 decoding leaves in Sentinel-2, and at 15 m it would smooth real shadow.
        refl = np.where(dn > 0, 2e-5 * dn.astype("float32") - 0.1, 0.0)
        del dn
        np.maximum(refl, 0.0, out=refl)
        P, g = band_power(refl, N_LW, take_log=True, nodata=0.0, dec=DEC,
                          rows_per_block=max(1, 32 * 16 ** 2 // N_LW ** 2))
        del refl
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(".part.tif")
        with rasterio.open(part, "w", driver="GTiff", height=P.shape[1], width=P.shape[2],
                           count=P.shape[0], dtype="float32", crs=CRS.from_epsg(3031),
                           transform=output_transform(T, g), nodata=np.nan,
                           compress="deflate", tiled=True) as out:
            out.write(P.astype("float32"))
            for b, s in enumerate(g.scales, 1):
                out.set_band_description(b, f"{s * PAN_RES:.0f}-{2 * s * PAN_RES:.0f} m")
            out.update_tags(overpass=key, season=season_dir(season), band="B8 panchromatic",
                            n_lw=N_LW, dec=DEC, window_m=f"{g.N * PAN_RES:.0f}",
                            source="cloudFreeImages.fftspectra.band_power of log10 TOA reflectance")
        part.replace(dst)
        return key, str(dst)
    except Exception as exc:                                   # keep going
        return key, f"FAILED: {type(exc).__name__}: {exc}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def rgb(P, bands=((5,), (3, 4), (0,))):
    """Scale map as colour: red = 960-1920 m, green = 240-960 m, blue = 30-60 m."""
    return np.stack([np.nanmean(P[list(b)], 0) for b in bands], -1)


def sheet(name, rows, out, ncol=4, pct=(2, 98)):
    """Contact sheet of scale maps, one stretch shared by every panel, cloudy cells veiled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.patches import Polygon as MplPoly

    k = np.load(f"results/{name.lower()}/classify.npz", allow_pickle=True)
    # Read the stack once: every k["clear"] decompresses the whole array afresh, and a row of
    # it is a view that keeps that copy alive, so indexing inside the loop holds one per mask.
    stack, inside = k["clear"], k["inside"]
    masks = {key: stack[i] for i, key in enumerate(k["keys"])}
    imgs, ext = [], None
    for r in rows.itertuples():
        with rasterio.open(r.file) as s:
            imgs.append(rgb(s.read()))
            b = s.bounds
            ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    lo, hi = (np.nanpercentile(np.stack(imgs), p, axis=(0, 1, 2)) for p in pct)
    nrow = int(np.ceil(len(imgs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 3.4, nrow * 3.4 * imgs[0].shape[0]
                                                 / imgs[0].shape[1] * 1.18), squeeze=False)
    xy = np.array(rf.polygon(name).exterior.coords) / 1e3
    for ax in axs.ravel():
        ax.axis("off")
    for j, (r, im) in enumerate(zip(rows.itertuples(), imgs)):
        ax = axs[j // ncol, j % ncol]
        ax.axis("on")
        ax.imshow(np.clip((im - lo) / (hi - lo), 0, 1), extent=ext, interpolation="nearest")
        veil = np.zeros(inside.shape + (4,), "float32")
        veil[..., 3] = np.where(masks[r.key] | ~inside, 0, 0.55)
        ax.imshow(veil, extent=ext, interpolation="nearest")
        ax.add_patch(MplPoly(xy, closed=True, fill=False, ec="deepskyblue", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r.key}\n{season_dir(r.season)}  {r.windows}", fontsize=8.5)
    fig.suptitle(f"{name}: panchromatic scale map, red 960-1920 m, green 240-960 m, blue 30-60 m",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=90)
    print("wrote", out, flush=True)


def overpasses(name: str, min_clear: float | None, family: str = FAMILY) -> pd.DataFrame:
    """The overpasses to map: the selection's picks, or every *family* overpass above a clear share.

    ``windows`` names the solar-geometry boxes an overpass was picked for, and
    is empty for one that only cleared the bar, so a directory filled with
    ``--min-clear`` still says which of its maps are the chosen ones.
    """
    d = Path(f"results/{name.lower()}")
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key")
    sel = pd.read_csv(d / "selection.csv")
    picks = (sel[(sel["rank"] == 0) & (sel.qualifies == True)]          # noqa: E712
             .groupby("key").agg(season=("season", "min"),
                                 windows=("window", lambda s: "+".join(sorted(s)))))
    if min_clear is None:
        want = picks
    else:
        tab = pd.read_csv(d / "summary.csv")
        tab = tab[(tab.family == family) & (tab[ZONE] >= min_clear) & (tab.data_frac >= 0.97)]
        want = tab.set_index("key")[["season"]]
        want["windows"] = picks.windows.reindex(want.index).fillna("")
    want["ids"] = inv.ids.reindex(want.index)
    return want.reset_index().sort_values(["season", "key"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Crosson"
    workers = int(args[1]) if len(args) > 1 else 2
    mc = sys.argv[sys.argv.index("--min-clear") + 1] if "--min-clear" in sys.argv else None
    fam = sys.argv[sys.argv.index("--family") + 1] if "--family" in sys.argv else FAMILY
    todo = overpasses(name, None if mc is None else float(mc), fam)
    bbox, T, shp = pan_grid(name)
    print(f"{name}: {len(todo)} overpasses in {todo.season.nunique()} seasons; pan grid "
          f"{shp[1]} x {shp[0]} at {PAN_RES:.0f} m, {shp[1] // DEC} x {shp[0] // DEC} cells of "
          f"{PAN_RES * DEC:.0f} m from {N_LW * 2 * PAN_RES / 1e3:.2f} km windows", flush=True)
    done = {}
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(one, r.key, r.ids, name, r.season): r.key for r in todo.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            key, path = f.result()
            done[key] = path
            print(f"[{i}/{len(futs)}] {key}: {path}", flush=True)
    todo["file"] = todo.key.map(done)
    for season, g in todo.groupby("season"):
        p = Path(f"results/{name.lower()}/scalemap") / season_dir(season)
        p.mkdir(parents=True, exist_ok=True)
        g.drop(columns=["ids"]).to_csv(p / "index.csv", index=False)
    ok = todo[todo.file.notna() & ~todo.file.fillna("").str.startswith("FAILED")]
    print(f"{len(ok)}/{len(todo)} mapped into results/{name.lower()}/scalemap/", flush=True)
    if "--no-sheet" not in sys.argv and len(ok):
        for w, g in ok.groupby(ok.windows.replace("", "all")):
            sheet(name, g.sort_values("season"),
                  Path(f"results/{name.lower()}/scalemap") / f"scalemap_{w}.png")
