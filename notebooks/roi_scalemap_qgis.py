"""A QGIS project of an ROI's panchromatic scale maps: colour, sun-normalised, one stretch.

``roi_scalemap.py`` leaves six bands of log10 power per overpass, 30-60 m up
to 960-1920 m.  This shows each map as colour -- **red 480-1920 m, green
120-480 m, blue 30-120 m**, each the mean of two octave bands, so all six are
used and green sits in the geometric middle -- after two steps that make one
overpass comparable with the next:

- **Sun normalisation.**  The lower the sun, the more a slope's tilt changes
  its brightness (by about cot elevation), so the whole spectrum rises as the
  sun drops.  ``roi_classify.py`` measured that rise as one scalar per
  overpass, ``intercept(season) + slope x log10(cot elev)``; this subtracts
  the sun term, ``slope x (log10 cot elev - log10 cot EL_REF)``, so every map
  reads as if the sun stood EL_REF up.  The slope is refitted from
  ``summary.csv`` with the classifier's own fit (+1.20 for Crosson's
  descending passes), or given with ``--slope``.  The per-season intercepts
  stay in: they are each season's reference zero point, and with it whatever
  the surface itself did between seasons.
- **One stretch.**  Each colour gets one range, the 2-98 % of its values over
  the clear cells inside the polygon of every map, and every layer uses it --
  the same colour is the same power in every image.

Each overpass is a group of the colour layer and a veil over the cells the FFT
test called cloudy (``classify.npz``, the same 480 m cells).  Each
solar-geometry set is a mutually exclusive group: clicking an overpass shows
it and hides the others, so a set flips through in season order.

The numbers are done here, in the project's environment; the project file is
written by PyQGIS, which needs the Python that ships with QGIS
(``$QGIS_PYTHON``, by default the hub's ``/srv/conda/envs/notebook``) -- this
same file, called back with ``--build``.

Run from notebooks/, after roi_scalemap.py:

    python roi_scalemap_qgis.py Crosson
    python roi_scalemap_qgis.py Crosson --slope 1.6

Writes <overpass>_B8_rgb.tif and <overpass>_B8_cloud.tif beside each scale map,
and results/<roi>/scalemap/<roi>_scalemap.qgz with the spec it was built from
(<roi>_scalemap.json: the stretch, the slopes).  Paths in the project are
relative, so the scalemap directory can be copied whole.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

EL_REF = 25.0                       # deg; every map is normalised to this sun elevation
RGB = ((4, 5), (2, 3), (0, 1))      # octave bands (0 = 30-60 m) averaged into red, green, blue
PCT = (2, 98)                       # the stretch: these percentiles of each colour's clear cells
VEIL = 0.55                         # opacity of the black cloud veil, as on the contact sheets
QGIS_PYTHON = Path(os.environ.get("QGIS_PYTHON", "/srv/conda/envs/notebook/bin/python"))


# ------------------------------------------------------------------ the numbers (project environment)
def sun_slopes(name: str) -> dict[str, float]:
    """Slope of scene offset against log10(cot elev), per family, refitted as roi_classify fits it."""
    import pandas as pd

    import roi_classify as rc
    import roi_fft as rf
    tab = pd.read_csv(rf.RESULTS / name.lower() / "summary.csv")
    el = pd.read_csv(rf.inventory_file(name)).set_index("key").sun_el_roi.reindex(tab.key).values
    _, fit = rc.fit_offsets(tab.offset.values, el, (tab.family + " " + tab.season.astype(str)).values,
                            tab.family.values, (tab.offset_src == "measured").values)
    return {f: r["slope"] for f, r in fit.items()}


def maps(name: str):
    """Every scale map roi_scalemap.py wrote, with its sun angles, one row per map."""
    import pandas as pd

    import roi_fft as rf
    d = rf.RESULTS / name.lower() / "scalemap"
    rows = pd.concat([pd.read_csv(f) for f in sorted(d.glob("*/index.csv"))])
    rows = rows[rows.file.notna() & ~rows.file.fillna("").str.startswith("FAILED")]
    inv = pd.read_csv(rf.inventory_file(name)).set_index("key").reindex(rows.key)
    rows = rows.assign(windows=rows.windows.fillna(""), el=inv.sun_el_roi.values, az=inv.sun_az.values,
                       family=np.where(inv.ascending.values, "ascending", "descending"))
    return rows.drop_duplicates("key").sort_values(["season", "key"]).reset_index(drop=True)


def colour(name: str, slopes: dict[str, float], el_ref: float = EL_REF):
    """Write each map's sun-normalised colour bands and cloud veil; return the maps and the stretch."""
    import rasterio

    import roi_fft as rf
    from cloudFreeImages.fftcloud import log_cot
    rows = maps(name)
    k = np.load(rf.RESULTS / name.lower() / "classify.npz", allow_pickle=True)
    stack, inside, keys = k["clear"], k["inside"], list(k["keys"])     # read once: see roi_scalemap.sheet
    pooled = [[] for _ in RGB]
    rgb_files, cloud_files = [], []
    for r in rows.itertuples():
        src = Path(r.file)
        with rasterio.open(src) as s:
            P, prof, desc = s.read(), s.profile, s.descriptions
        shift = slopes[r.family] * (log_cot(r.el) - log_cot(el_ref))
        C = np.stack([P[list(b)].mean(0) for b in RGB]) - shift
        clear = stack[keys.index(r.key)] & inside
        cloudy = inside & ~clear & np.isfinite(C).all(0)
        for c in range(len(RGB)):
            pooled[c].append(C[c][clear & np.isfinite(C[c])])
        dst = src.with_name(src.name.replace("_scalemap.tif", "_rgb.tif"))
        with rasterio.open(dst, "w", **dict(prof, count=len(RGB), dtype="float32")) as out:
            out.write(C.astype("float32"))
            for i, (b, col) in enumerate(zip(RGB, ("red", "green", "blue")), 1):
                out.set_band_description(i, f"{col}: {desc[b[0]].split('-')[0]}-{desc[b[-1]].split('-')[1]}")
            out.update_tags(overpass=r.key, sun_el=f"{r.el:.2f}", el_ref=f"{el_ref:g}",
                            slope=f"{slopes[r.family]:.4f}",
                            normalisation=f"mean of log10 power over each band pair, minus "
                                          f"{slopes[r.family]:+.4f} x (log10 cot {r.el:.2f} - log10 cot {el_ref:g})")
        veil = src.with_name(src.name.replace("_scalemap.tif", "_cloud.tif"))
        with rasterio.open(veil, "w", **dict(prof, count=1, dtype="uint8", nodata=0)) as out:
            out.write(cloudy.astype("uint8")[None])
            out.update_tags(overpass=r.key, values="1 = cloudy by the FFT test (classify.npz), 0 = not")
        rgb_files.append(dst)
        cloud_files.append(veil)
        print(f"  {r.key}: sun {r.el:.1f} deg, shift {-shift:+.3f}, {cloudy.sum() / inside.sum():.0%} cloudy",
              flush=True)
    stretch = [np.percentile(np.concatenate(p), PCT).tolist() for p in pooled]
    return rows.assign(rgb=rgb_files, cloud=cloud_files), stretch


def spec(name: str, rows, stretch, slopes, el_ref: float = EL_REF) -> dict:
    """What the project holds, with paths relative to the scalemap directory it is written to."""
    import roi_fft as rf
    from roi_scalemap import season_dir
    from roi_select import WINDOWS
    home = (rf.RESULTS / name.lower() / "scalemap").resolve()

    def rel(p):
        return os.path.relpath(Path(p).resolve(), home)

    groups = []
    for w in [*WINDOWS, ""]:
        g = rows[rows.windows.str.split("+").apply(lambda s: w in s)] if w else rows[rows.windows == ""]
        if not len(g):
            continue
        title = (f"{w} set: sun {WINDOWS[w]['el'][0]}-{WINDOWS[w]['el'][1]} deg up, "
                 f"azimuth {WINDOWS[w]['az'][0]}-{WINDOWS[w]['az'][1]} deg" if w else
                 "other low-cloud overpasses")
        items = []
        for r in g.itertuples():
            sensor, date, path = r.key.split()
            items.append(dict(name=f"{season_dir(r.season)}  {date}  {sensor} {path}  "
                                   f"(sun {r.el:.1f} deg up, az {r.az:.1f})",
                              rgb=rel(r.rgb), cloud=rel(r.cloud)))
        groups.append(dict(name=title, maps=items))
    x0, y0, x1, y1 = rf.polygon(name).bounds
    pad = 0.05 * max(x1 - x0, y1 - y0)
    bands = ", ".join(f"{c} {lo:.2f} to {hi:.2f}" for c, (lo, hi) in zip(("red", "green", "blue"), stretch))
    slope_txt = ", ".join(f"{f} {s:+.2f}" for f, s in slopes.items())
    vectors = [dict(name=f"{name} polygon", source=rel(rf.ROI_FILE), subset=f"\"name\" = '{name}'",
                    color="0,191,255", line="solid")]
    zones = rf.RESULTS / name.lower() / "zones.geojson"
    if zones.exists():
        vectors.append(dict(name="rift zone (zones.geojson)", source=rel(zones), color="255,255,0", line="dash"))
    return dict(
        project=f"{name.lower()}_scalemap.qgz", crs="EPSG:3031",
        title=f"{name}: panchromatic scale maps, sun-normalised",
        abstract=(f"Landsat B8 scale maps (roi_scalemap.py) as colour: red 480-1920 m, green 120-480 m, "
                  f"blue 30-120 m, each the mean log10 power of two octave bands.  Sun-normalised to "
                  f"{el_ref:g} deg elevation by subtracting slope x (log10 cot elev - log10 cot {el_ref:g}), "
                  f"slope per family {slope_txt} (roi_classify.py's scene-offset fit).  One stretch for "
                  f"every layer, the {PCT[0]}-{PCT[1]} % of each colour over the clear cells inside the "
                  f"polygon: {bands}.  Black veil = cells the FFT test called cloudy."),
        extent=[x0 - pad, y0 - pad, x1 + pad, y1 + pad], stretch=stretch, veil_opacity=VEIL,
        el_ref=el_ref, slopes=slopes, vectors=vectors, groups=groups)


# ------------------------------------------------------------------ the project (QGIS's Python)
def build(spec_file: Path) -> None:
    """Write the project a spec describes."""
    from qgis.core import (Qgis, QgsApplication, QgsContrastEnhancement, QgsCoordinateReferenceSystem,
                           QgsFillSymbol, QgsMultiBandColorRenderer, QgsPalettedRasterRenderer, QgsProject,
                           QgsRasterLayer, QgsRectangle, QgsReferencedRectangle, QgsVectorLayer)
    from qgis.PyQt.QtGui import QColor

    sp = json.loads(spec_file.read_text())
    home = spec_file.resolve().parent
    app = QgsApplication([], False)
    app.initQgis()

    def layer(cls, source, title, *args):
        lyr = cls(str(home / source), title, *args)
        if not lyr.isValid():
            raise SystemExit(f"QGIS cannot read {home / source}")
        prj.addMapLayer(lyr, False)
        return lyr

    def stretched(lyr):
        r = QgsMultiBandColorRenderer(lyr.dataProvider(), 1, 2, 3)
        setters = (r.setRedContrastEnhancement, r.setGreenContrastEnhancement, r.setBlueContrastEnhancement)
        for b, (lo, hi), set_ce in zip((1, 2, 3), sp["stretch"], setters):
            ce = QgsContrastEnhancement(lyr.dataProvider().dataType(b))
            ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
            ce.setMinimumValue(lo)
            ce.setMaximumValue(hi)
            set_ce(ce)
        mmo = r.minMaxOrigin()
        mmo.setLimits(Qgis.RasterRangeLimit.NotSet)    # keep these limits; never recompute per layer
        r.setMinMaxOrigin(mmo)
        lyr.setRenderer(r)
        md = lyr.metadata()
        md.setAbstract(sp["abstract"])
        lyr.setMetadata(md)
        return lyr

    def veiled(lyr):
        r = QgsPalettedRasterRenderer(lyr.dataProvider(), 1,
                                      [QgsPalettedRasterRenderer.Class(1, QColor(0, 0, 0), "cloudy (FFT test)")])
        r.setOpacity(sp["veil_opacity"])
        lyr.setRenderer(r)
        return lyr

    try:
        prj = QgsProject.instance()
        crs = QgsCoordinateReferenceSystem(sp["crs"])
        prj.setCrs(crs)
        prj.setTitle(sp["title"])
        md = prj.metadata()
        md.setAbstract(sp["abstract"])
        prj.setMetadata(md)
        root = prj.layerTreeRoot()
        for v in sp["vectors"]:
            lyr = layer(QgsVectorLayer, v["source"], v["name"], "ogr")
            if v.get("subset"):
                lyr.setSubsetString(v["subset"])
            lyr.renderer().setSymbol(QgsFillSymbol.createSimple(
                {"style": "no", "outline_color": v["color"], "outline_width": "0.6", "outline_style": v["line"]}))
            root.addLayer(lyr)
        for i, g in enumerate(sp["groups"]):
            grp = root.addGroup(g["name"])
            for m in g["maps"]:
                sub = grp.addGroup(m["name"])
                sub.addLayer(veiled(layer(QgsRasterLayer, m["cloud"], "cloudy cells (FFT test)", "gdal")))
                sub.addLayer(stretched(layer(QgsRasterLayer, m["rgb"], "scale map RGB", "gdal")))
                sub.setExpanded(False)
            grp.setIsMutuallyExclusive(True, 0)
            grp.setItemVisibilityChecked(i == 0)
        prj.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(QgsRectangle(*sp["extent"]), crs))
        (home / sp["project"]).unlink(missing_ok=True)        # else QGIS keeps the old one as a ~ backup
        if not prj.write(str(home / sp["project"])):
            raise SystemExit(f"QGIS could not write {home / sp['project']}: {prj.error()}")
        print(f"wrote {home / sp['project']}", flush=True)
    finally:
        app.exitQgis()


def run_build(spec_file: Path, script: str | Path = __file__) -> None:
    """Call *script* (by default this file) back under QGIS's Python to write the project."""
    cmd = [str(QGIS_PYTHON), str(Path(script).resolve()), "--build", str(spec_file.resolve())]
    if not QGIS_PYTHON.exists():
        raise SystemExit(f"no QGIS Python at {QGIS_PYTHON}; set $QGIS_PYTHON, or run\n  {' '.join(cmd)}")
    # GDAL_PAM_ENABLED=NO: loading a raster makes QGIS histogram it for a default stretch, and
    # GDAL would leave that behind as a .aux.xml beside every map.
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", GDAL_PAM_ENABLED="NO",
               PYTHONPATH=str(QGIS_PYTHON.parent.parent / "share" / "qgis" / "python"))
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build(Path(sys.argv[sys.argv.index("--build") + 1]))
        sys.exit()
    import roi_fft as rf
    args = [a for i, a in enumerate(sys.argv[1:], 1)
            if not a.startswith("--") and sys.argv[i - 1] != "--slope"]
    name = args[0] if args else "Crosson"
    slopes = sun_slopes(name)
    if "--slope" in sys.argv:
        slopes = dict.fromkeys(slopes, float(sys.argv[sys.argv.index("--slope") + 1]))
    print(f"{name}: sun slope per family {slopes}, normalised to {EL_REF:g} deg", flush=True)
    rows, stretch = colour(name, slopes)
    sp = spec(name, rows, stretch, slopes)
    print("stretch: " + ", ".join(f"{c} {lo:.3f}..{hi:.3f}" for c, (lo, hi) in zip("rgb", stretch)), flush=True)
    out = rf.RESULTS / name.lower() / "scalemap" / Path(sp["project"]).with_suffix(".json")
    out.write_text(json.dumps(sp, indent=1))
    run_build(out)
