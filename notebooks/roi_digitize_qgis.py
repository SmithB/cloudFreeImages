"""A QGIS project for digitizing features by hand on the clear images around one or more dates.

Each target date is a **set**: one group holding every clear descending
overpass within ``--days`` of it.  Give several dates and the sets sit one
above the other in the same project, so the same rift can be traced in each
epoch and compared across them -- ``Crosson 2021.0 2025.0`` puts the 2021
images in one group and the 2025 images in another.

Inside a set, each overpass is a group of:

- an editable **features** LineString layer in its own GeoPackage, with one
  text attribute, ``note``.  The lines are in that image's frame: ice in the
  rift zone moves ~900 m/yr (ITS_LIVE annual composites), ~2.5 m a day, so a
  feature traced on one image sits tens to hundreds of metres off on the next;
- for every earlier set, a read-only **features_from_<tag>** layer: that set's
  hand tracings carried along the flow to this image's date by
  ``rift_advect.py``, each line from the date of the image it was drawn on.
  Across 2021 to 2025 that is ~3.8 km of travel, so without it a 2021 tracing
  lands nowhere near its feature.  It is a pointer to where the ice went, not
  a prediction of the rift's shape -- rifts also open and lengthen;
- **B8 pan**, Landsat's 15 m panchromatic band as raw DN (a GeoTIFF with
  overviews, written from the npz cache ``roi_rift_label.cache_pan`` keeps),
  grey on its own 2-98 % stretch over the rift zone (the polygon if there is
  no zones.geojson) -- these images run from a 6 to a 30 deg sun, so one
  stretch for all of them would leave the low-sun ones dark, and over the whole
  polygon the nunataks and sunlit slopes take most of the range: the ice's
  quartiles span ~900 DN, against ~17700 DN for the polygon's 1-99 %.

"Clear" is the FFT test's share of the rift-zone box called clear
(``clear_rift_zone`` in summary.csv), at least ``--min-clear``.  Each set is
mutually exclusive in itself, so clicking down a set flips its images and the
one nearest its target date starts visible; the sets are independent, so
unchecking the top one drops straight through to the epoch below it -- a
one-click A/B between 2021 and 2025 over the same ground.

The feature GeoPackages are hand labels and are **never overwritten**: a
re-run keeps every existing one and only creates the missing ones.  The
advected ``features_from_<tag>`` layers are derived, so they *are* rewritten
every run, picking up whatever has been traced since.

Run from notebooks/ (the pan bands are fetched from S3 if not cached, ~20 s each):

    python roi_digitize_qgis.py Crosson 2021.0 2025.0           # decimal years
    python roi_digitize_qgis.py Crosson 2020-12-15 --days 60 --min-clear 0.8

Writes results/<roi>/digitize/<target>/ per set: <overpass>_B8.tif,
<overpass>_features.gpkg, <overpass>_features_from_<tag>.gpkg; and in
results/<roi>/digitize/ the project <roi>_digitize_<targets>.qgz with the .json
spec it was built from.  Paths in the project are relative, so the digitize
directory can be copied whole.  The project is written by PyQGIS, under QGIS's
own Python, as in roi_scalemap_qgis.py.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from roi_scalemap_qgis import run_build

DAYS = 90.0             # half-width of the date window
MIN_CLEAR = 0.5         # least share of the rift zone the FFT test called clear
ZONE = "clear_rift_zone"
FAMILY = "descending"
PCT = (2, 98)           # each image's grey stretch: these percentiles of its DN in the rift zone
OVERVIEWS = [2, 4, 8, 16, 32]
LAYER = "features"      # the GeoPackage table, and the layer's name in the project
FIELD = "note"
HAND = "255,0,200"      # the editable layer: magenta, solid
PRIOR = "255,140,0"     # an advected layer: orange, dashed


# ------------------------------------------------------------------ the numbers (project environment)
def target_date(s: str):
    """'2021.0' (decimal year) or '2021-01-01' -> Timestamp."""
    import pandas as pd
    try:
        y = float(s)
    except ValueError:
        return pd.Timestamp(s)
    y0 = pd.Timestamp(int(np.floor(y)), 1, 1)
    return y0 + (pd.Timestamp(y0.year + 1, 1, 1) - y0) * (y - y0.year)


def picks(name: str, when, days: float = DAYS, min_clear: float = MIN_CLEAR):
    """The clear overpasses within *days* of *when*, in date order."""
    import pandas as pd

    import roi_fft as rf
    tab = pd.read_csv(rf.RESULTS / name.lower() / "summary.csv", parse_dates=["date"])
    tab = tab.assign(days_off=(tab.date - when).dt.days)
    keep = (tab.family == FAMILY) & (tab.days_off.abs() <= days) & (tab[ZONE] >= min_clear)
    return tab[keep].sort_values("date").reset_index(drop=True)


def home_dir(name: str) -> Path:
    """Where the project lives; every set is a subdirectory of it."""
    import roi_fft as rf
    return rf.RESULTS / name.lower() / "digitize"


def set_dir(name: str, tag: str) -> Path:
    return home_dir(name) / tag


def short(tag: str) -> str:
    """'2021.0' -> '2021', for layer and file names; anything else is left alone."""
    return tag[:-2] if tag.endswith(".0") else tag


def stretch_area(name: str):
    """The rift zone of zones.geojson, else the whole polygon."""
    from shapely.geometry import shape

    import roi_fft as rf
    zones = rf.RESULTS / name.lower() / "zones.geojson"
    if zones.exists():
        for f in json.loads(zones.read_text())["features"]:
            if f["properties"].get("name") == "rift_zone":
                return shape(f["geometry"])
    return rf.polygon(name)


def stretch_of(name: str, dn, T) -> list[float]:
    """The grey stretch: these percentiles of the DN inside the rift zone."""
    from rasterio.features import geometry_mask

    inside = ~geometry_mask([stretch_area(name)], out_shape=dn.shape, transform=T)
    return np.percentile(dn[inside & (dn > 0)], PCT).tolist()


def pan_tif(name: str, key: str, home: Path) -> tuple[Path, list[float]]:
    """Write one overpass's pan band as a GeoTIFF with overviews; return it and its stretch.

    Once the tif exists its stretch is read back off it, so a re-run touches
    neither the npz cache nor S3: the tif holds the same DN on the same grid,
    and the percentiles come out identical.  Going through
    ``roi_rift_label.cache_pan`` every time instead would re-fetch ~20 s and
    ~70 MB an image for a number already implied by what is on disk.

    The part file is read back before being renamed into place, and an existing
    tif that cannot be read is treated as absent and rewritten.  Both guard the
    same hole: on a full disk ``build_overviews`` hits ENOSPC without GDAL
    raising, so a truncated image would be renamed over the real one and then
    survive every later run, because this skips whatever is already in place.
    """
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling

    dst = home / (key.replace(" ", "_") + "_B8.tif")
    if dst.exists():
        try:
            with rasterio.open(dst) as s:
                return dst, stretch_of(name, s.read(1), s.transform)
        except rasterio.errors.RasterioIOError as e:
            print(f"  {dst.name}: unreadable ({str(e).split(':')[-1].strip()}); rewriting", flush=True)
            dst.unlink()

    import roi_rift_label as rl
    rl.cache_pan(name, key)
    dn, T = rl.load_pan(name, key)
    stretch = stretch_of(name, dn, T)
    part = dst.with_suffix(".part.tif")
    with rasterio.open(part, "w", driver="GTiff", height=dn.shape[0], width=dn.shape[1], count=1,
                       dtype="uint16", crs=CRS.from_epsg(3031), transform=T, nodata=0,
                       compress="deflate", predictor=2, tiled=True, blockxsize=512,
                       blockysize=512, BIGTIFF="IF_SAFER") as out:
        out.write(dn, 1)
        out.set_band_description(1, "B8 panchromatic, DN")
        out.update_tags(overpass=key, band="B8 panchromatic", units="DN",
                        reflectance="TOA reflectance = 2e-5 x DN - 0.1, not sun-corrected")
        out.build_overviews(OVERVIEWS, Resampling.average)
        out.update_tags(ns="rio_overview", resampling="average")
    with rasterio.open(part) as s:                       # a short write must not be renamed into place
        if len(s.overviews(1)) != len(OVERVIEWS):
            raise SystemExit(f"{part} came out with {len(s.overviews(1))} overview levels, "
                             f"not {len(OVERVIEWS)}; out of disk?")
    part.replace(dst)
    return dst, stretch


# ------------------------------------------------------------------ carrying one set's labels to another
def traced(sets: list[dict], i: int):
    """Every feature hand-traced on set *i*'s images, each stamped with its own image date.

    Reads only the GeoPackages that exist: one that the build step has yet to
    create holds no labels anyway.
    """
    import geopandas as gpd
    import pandas as pd

    import rift_advect as ra
    s = sets[i]
    parts = []
    for r, gpkg in zip(s["rows"].itertuples(), s["features"]):
        if not gpkg.exists():
            continue
        g = ra.read_features(gpkg, LAYER, key=r.key, date=r.date)
        if len(g):
            parts.append(g)
    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:3031")
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)


def advect_into(sets: list[dict], src: int, dst: int) -> None:
    """Write set *src*'s tracings, advected, into every image of set *dst*.

    One velocity field is loaded for the whole pair and reused for each target
    image, which differ only in the date they are carried to.
    """
    import rift_advect as ra
    g = traced(sets, src)
    s, d = sets[src], sets[dst]
    layer = f"{LAYER}_from_{short(s['tag'])}"
    if not len(g):
        print(f"  {short(s['tag'])} -> {short(d['tag'])}: nothing traced yet, no {layer} layer", flush=True)
        return
    span = (g["from_date"].min(), str(d["rows"].date.max().date()))
    flow = ra.Flow.load(tuple(g.total_bounds), *span, crs=g.crs.to_epsg() or 3031)
    print(f"  {short(s['tag'])} -> {short(d['tag'])}: {len(g)} features, ITS_LIVE {flow.speed_stats()}",
          flush=True)
    for j, r in enumerate(d["rows"].itertuples()):
        out = ra.advect_frame(g, r.date, flow)
        path = d["dir"] / f"{r.key.replace(' ', '_')}_{layer}.gpkg"
        path.unlink(missing_ok=True)                      # derived, not a hand label: always rewritten
        out.to_file(path, layer=layer, driver="GPKG")
        d["priors"][j].append(dict(name=layer, source=path, layer=layer, color=PRIOR, line="dash"))
        print(f"    {r.key}: drift {out.drift_m.median():.0f} m "
              f"({out.drift_m.min():.0f}-{out.drift_m.max():.0f}) -> {path.name}", flush=True)


# ------------------------------------------------------------------ the spec
def spec(name: str, sets: list[dict], days: float, min_clear: float) -> dict:
    """What the project holds, with paths relative to the directory it is written to."""
    import roi_fft as rf
    home = home_dir(name).resolve()
    tags = [s["tag"] for s in sets]

    def rel(p):
        return os.path.relpath(Path(p).resolve(), home)

    groups = []
    for s in sets:
        rows = s["rows"]
        images = []
        for r, tif, st, priors in zip(rows.itertuples(), s["tifs"], s["stretches"], s["priors"]):
            sensor, date, path = r.key.split()
            images.append(dict(
                name=(f"{date}  {sensor} {path}  sun {r.sun_el:.1f} deg up, az {r.sun_az:.1f}  "
                      f"(rift zone {r.clear_rift_zone:.0%} clear)"),
                key=r.key, pan=rel(tif), stretch=st,
                features=rel(s["dir"] / f"{r.key.replace(' ', '_')}_features.gpkg"),
                priors=[dict(p, source=rel(p["source"])) for p in priors]))
        first, last = rows.date.iloc[0].date(), rows.date.iloc[-1].date()
        groups.append(dict(
            tag=s["tag"],
            name=f"{short(s['tag'])}: clear Landsat pan, 15 m -- {first} to {last} ({len(rows)} images)",
            visible=int(rows.days_off.abs().idxmin()), images=images))

    x0, y0, x1, y1 = rf.polygon(name).bounds
    pad = 0.05 * max(x1 - x0, y1 - y0)
    vectors = [dict(name=f"{name} polygon", source=rel(rf.ROI_FILE), subset=f"\"name\" = '{name}'",
                    color="0,191,255", line="solid")]
    zones = rf.RESULTS / name.lower() / "zones.geojson"
    if zones.exists():
        vectors.append(dict(name="rift zone (zones.geojson)", source=rel(zones), color="255,255,0", line="dash"))
    epochs = ", ".join(f"{short(s['tag'])} ({s['rows'].date.iloc[0].date()} to "
                       f"{s['rows'].date.iloc[-1].date()}, {len(s['rows'])} images)" for s in sets)
    carried = ("  Each set after the first also carries every earlier set's tracings, advected along the "
               "ITS_LIVE annual mean flow from the date of the image they were drawn on to the date of the "
               "image they are shown on (rift_advect.py), as read-only 'features_from_<year>' layers: the ice "
               "here runs ~900 m/yr, ~3.8 km over 2021 to 2025.  Those lines mark where the ice that was "
               "traced has gone, not what the rift now looks like -- rifts open and lengthen as they go."
               if len(sets) > 1 else "")
    return dict(
        project=f"{name.lower()}_digitize_{'_'.join(tags)}.qgz", crs="EPSG:3031",
        title=f"{name}: clear images around {', '.join(short(t) for t in tags)}, for digitizing",
        abstract=(f"Descending Landsat overpasses whose rift zone the FFT test called at least "
                  f"{min_clear:.0%} clear (summary.csv), within {days:g} days of each of {epochs}.  Pan band "
                  f"B8 as DN, each image on its own {PCT[0]}-{PCT[1]} % stretch over the rift zone.  Every "
                  f"image has its own editable '{LAYER}' LineString layer with a '{FIELD}' text attribute, "
                  f"in that image's frame.{carried}  Scenes are L1GT, so registration between them is not "
                  f"guaranteed."),
        extent=[x0 - pad, y0 - pad, x1 + pad, y1 + pad],
        layer=LAYER, field=FIELD, vectors=vectors, sets=groups)


# ------------------------------------------------------------------ the project (QGIS's Python)
def build(spec_file: Path) -> None:
    """Write the project a spec describes, creating any feature GeoPackage that does not exist yet."""
    from qgis.core import (Qgis, QgsApplication, QgsContrastEnhancement, QgsCoordinateReferenceSystem,
                           QgsCoordinateTransformContext, QgsField, QgsFields, QgsFillSymbol,
                           QgsLineSymbol, QgsProject, QgsRasterLayer, QgsRectangle,
                           QgsReferencedRectangle, QgsSingleBandGrayRenderer, QgsVectorFileWriter,
                           QgsVectorLayer)
    from qgis.PyQt.QtCore import QMetaType

    sp = json.loads(spec_file.read_text())
    home = spec_file.resolve().parent
    app = QgsApplication([], False)
    app.initQgis()

    def layer(cls, source, title, *args):
        lyr = cls(source, title, *args)
        if not lyr.isValid():
            raise SystemExit(f"QGIS cannot read {source}")
        prj.addMapLayer(lyr, False)
        return lyr

    def grey(lyr, lo, hi):
        r = QgsSingleBandGrayRenderer(lyr.dataProvider(), 1)
        ce = QgsContrastEnhancement(lyr.dataProvider().dataType(1))
        ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
        ce.setMinimumValue(lo)
        ce.setMaximumValue(hi)
        r.setContrastEnhancement(ce)
        mmo = r.minMaxOrigin()
        mmo.setLimits(Qgis.RasterRangeLimit.NotSet)    # keep these limits; never recompute on load
        r.setMinMaxOrigin(mmo)
        lyr.setRenderer(r)
        return lyr

    def lines(lyr, color, style="solid", width="0.5"):
        lyr.renderer().setSymbol(QgsLineSymbol.createSimple(
            {"line_color": color, "line_width": width, "line_style": style, "capstyle": "round"}))
        return lyr

    def features_gpkg(path: Path, crs) -> None:
        """An empty LineString table with one text field.  Never touches an existing file."""
        if path.exists():
            print(f"  kept {path.name} (exists)", flush=True)
            return
        fields = QgsFields()
        fields.append(QgsField(sp["field"], QMetaType.Type.QString))
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = sp["layer"]
        w = QgsVectorFileWriter.create(str(path), fields, Qgis.WkbType.LineString, crs,
                                       QgsCoordinateTransformContext(), opts)
        if w.hasError() != QgsVectorFileWriter.NoError:
            raise SystemExit(f"could not create {path}: {w.errorMessage()}")
        del w                                                  # flushes and closes the file
        print(f"  created {path.name}", flush=True)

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
            lyr = layer(QgsVectorLayer, str(home / v["source"]), v["name"], "ogr")
            if v.get("subset"):
                lyr.setSubsetString(v["subset"])
            lyr.renderer().setSymbol(QgsFillSymbol.createSimple(
                {"style": "no", "outline_color": v["color"], "outline_width": "0.6", "outline_style": v["line"]}))
            root.addLayer(lyr)
        for st in sp["sets"]:
            grp = root.addGroup(st["name"])
            for im in st["images"]:
                sub = grp.addGroup(im["name"])
                gpkg = home / im["features"]
                features_gpkg(gpkg, crs)
                sub.addLayer(lines(layer(QgsVectorLayer, f"{gpkg}|layername={sp['layer']}",
                                         sp["layer"], "ogr"), HAND))
                for p in im["priors"]:                     # read-only, under the editable layer
                    src = home / p["source"]
                    lyr = lines(layer(QgsVectorLayer, f"{src}|layername={p['layer']}", p["name"], "ogr"),
                                p["color"], p["line"])
                    lyr.setReadOnly(True)
                    sub.addLayer(lyr)
                pan = grey(layer(QgsRasterLayer, str(home / im["pan"]), "B8 pan 15 m", "gdal"), *im["stretch"])
                md = pan.metadata()
                md.setAbstract(f"{im['key']}: Landsat B8 DN, stretch {im['stretch'][0]:.0f}-{im['stretch'][1]:.0f}.")
                pan.setMetadata(md)
                sub.addLayer(pan)
            grp.setIsMutuallyExclusive(True, st["visible"])
        prj.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(QgsRectangle(*sp["extent"]), crs))
        (home / sp["project"]).unlink(missing_ok=True)        # else QGIS keeps the old one as a ~ backup
        if not prj.write(str(home / sp["project"])):
            raise SystemExit(f"QGIS could not write {home / sp['project']}: {prj.error()}")
        print(f"wrote {home / sp['project']}", flush=True)
    finally:
        app.exitQgis()


if __name__ == "__main__":
    if "--build" in sys.argv:
        build(Path(sys.argv[sys.argv.index("--build") + 1]))
        sys.exit()
    opts = {"--days": DAYS, "--min-clear": MIN_CLEAR}
    for o in opts:
        if o in sys.argv:
            opts[o] = float(sys.argv[sys.argv.index(o) + 1])
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in opts]
    name = args[0] if args else "Crosson"
    tags = args[1:] or ["2021.0"]
    home = home_dir(name)
    home.mkdir(parents=True, exist_ok=True)

    sets = []
    for tag in tags:
        when = target_date(tag)
        rows = picks(name, when, opts["--days"], opts["--min-clear"])
        if not len(rows):
            raise SystemExit(f"no {FAMILY} overpass within {opts['--days']:g} days of {when.date()} "
                             f"has {ZONE} >= {opts['--min-clear']}")
        here = set_dir(name, tag)
        here.mkdir(parents=True, exist_ok=True)
        print(f"{name} {tag}: {len(rows)} clear overpasses within {opts['--days']:g} days of {when.date()}",
              flush=True)
        tifs, stretches = [], []
        for r in rows.itertuples():
            tif, st = pan_tif(name, r.key, here)
            tifs.append(tif)
            stretches.append(st)
            print(f"  {r.key}: {r.days_off:+d} d, rift zone {r.clear_rift_zone:.0%} clear, "
                  f"sun {r.sun_el:.1f} deg, stretch {st[0]:.0f}-{st[1]:.0f} DN", flush=True)
        sets.append(dict(tag=tag, when=when, rows=rows, dir=here, tifs=tifs, stretches=stretches,
                         features=[here / f"{r.key.replace(' ', '_')}_features.gpkg"
                                   for r in rows.itertuples()],
                         priors=[[] for _ in range(len(rows))]))

    if len(sets) > 1:
        print("advecting earlier tracings forward:", flush=True)
        for dst in range(1, len(sets)):
            for src in range(dst):
                advect_into(sets, src, dst)

    sp = spec(name, sets, opts["--days"], opts["--min-clear"])
    out = home / Path(sp["project"]).with_suffix(".json")
    out.write_text(json.dumps(sp, indent=1))
    run_build(out, __file__)
