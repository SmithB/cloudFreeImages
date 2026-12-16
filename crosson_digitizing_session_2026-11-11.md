# Session state — two-epoch rift digitizing project (2026-11-10/11)

Picking up from here: open
`notebooks/results/crosson/digitize/crosson_digitize_2021.0_2025.0.qgz`.

## What was asked

Take the 2021-only QGIS digitizing project from the previous session and

1. group the 2021 images,
2. add a set of cloud-free 2025 images in the same format (each low-cloud image
   in its own folder with a `features` layer to digitize into),
3. advect the features hand-traced on one of the 2021 images to their 2025
   location and include them as `features_from_2021` in the 2025 folders.

All three are done and verified.

## Files

| file | state |
|---|---|
| `notebooks/rift_advect.py` | **new** — Lagrangian advection through the ITS_LIVE annual composites |
| `notebooks/roi_digitize_qgis.py` | **rewritten** for several target dates (was already untracked) |
| `README.md` | **modified** — the `roi_digitize_qgis.py` section rewritten, `rift_advect.py` documented |
| `notebooks/results/crosson/digitize/` | **new outputs**, 1.5 G |

Nothing was committed when this was written; all of it was committed on 2026-12-15
in `79c8b60`. At the time, `git status` also showed unrelated pre-existing work
(`gl_*.py`, `greenland_ROI_polys.geojson`, `results/umiamako*`, `.gitignore`,
`notebooks/roi_scalemap_qgis.py`) that this session did not touch.

## Output layout

The project moved up one level, so that one project can hold several epochs and
each epoch keeps its own subdirectory:

```
notebooks/results/crosson/digitize/
  crosson_digitize_2021.0_2025.0.qgz     <- open this
  crosson_digitize_2021.0_2025.0.json    <- the spec it was built from
  2021.0/   7 x _B8.tif, 7 x _features.gpkg      (hand labels live here)
  2025.0/  12 x _B8.tif, 12 x _features.gpkg, 12 x _features_from_2021.gpkg
```

`2021.0/crosson_digitize_2021.0.qgz` (+ `.json`) is the **superseded**
single-epoch project. Left in place deliberately: it still opens and points at
the same GeoPackages, so the hand labels show either way. Safe to delete.

## Layer tree

```
Crosson polygon  /  rift zone (zones.geojson)
+ 2021: clear Landsat pan, 15 m -- 2020-11-26 to 2021-03-18 (7 images)   [mutually exclusive]
    + <date> <sensor> <path>  sun N deg up, az N  (rift zone N% clear)
        - features                   magenta solid, editable
        - B8 pan 15 m                grey, own 2-98 % stretch over the rift zone
+ 2025: clear Landsat pan, 15 m -- 2024-10-29 to 2025-03-22 (12 images)  [mutually exclusive]
    + <date> ...
        - features                   magenta solid, editable
        - features_from_2021         orange dashed, read-only
        - B8 pan 15 m
```

Each year group is mutually exclusive *in itself*, so clicking down a group
flips its images and the one nearest that group's target date starts visible.
The two groups are independent, so unchecking 2021 drops straight through to
2025 over the same ground — a one-click A/B.

Both epochs were selected by exactly the same rule (descending, within 90 days
of 1 January, `clear_rift_zone >= 0.5` in `summary.csv`), which gives 7 for
2021 and 12 for 2025. Kept identical on purpose rather than trimming 2025, so
the two sets are comparable; `--days` and `--min-clear` still override.

## The advection

`notebooks/rift_advect.py`. Velocity is the **ITS_LIVE v2 annual composites**,
`its-live-data/composites/annual/v2-updated-september2025/S70W100/ITS_LIVE_velocity_EPSG3031_120m_X-1550000_Y-550000.zarr`
(one 120 m tile covers the whole feature extent plus the drift; the loader
merges neighbours when it does not). Years 1996-2026 are published, so
2021-2025 is fully covered.

- Each annual layer is a calendar-year mean of a sinusoidal fit, stamped
  1 January but **placed at the year's midpoint** and interpolated linearly in
  time between midpoints — a step change every 1 January would kink each path.
- Bilinear in space. Clamped to the block, so a path that wandered off an edge
  or past the last annual layer holds the nearest edge's flow instead of being
  driven by scipy's linear extrapolation.
- Midpoint RK2, 10-day steps (`STEP_DAYS`).
- Gaps fall back to the climatology (`vx0`/`vy0`), then to the nearest valid
  cell. Over this box the annual layers have **no gaps at all**, so neither
  fallback actually fires here.

Each 2025 image gets its own `features_from_2021`, advected to *that image's*
acquisition date, each line from the date of the image it was drawn on. Flow is
~900 m/yr toward the north-west (vx ~ -510, vy ~ +680 m/yr).

## Verification evidence

- **Hand labels intact**: 24 LineStrings, 13 distinct notes, in
  `2021.0/LC08_2020-11-26_p007_features.gpkg`. The `features` GeoPackages are
  never overwritten (the build prints `kept ... (exists)`); the advected ones
  are derived and *are* rewritten every run.
- **All 12 advected layers**: 24 lines each, `note` values and per-line vertex
  counts identical to the source, all coordinates finite.
- **Drift grows monotonically with target date**, as it must: 3595 m at
  2024-10-29 → 3963 m at 2025-03-22. Over those 144 days, 368 m ⇒ 933 m/yr.
- **Implied speed** 917-933 m/yr against the field's own 897 m/yr median.
- **Step convergence**: 10-day vs 1-day steps differ by 0.11 m max — far inside
  the velocity's own error (~20 m/yr, ~90 m over four years).
- **Round trip** (advect forward then back) returns to the start to <0.05 m.
- **Source geometries not mutated** by `advect_frame` (shapely's
  `set_coordinates` is in-place, so this was worth checking explicitly).
- **Project reads back** in PyQGIS with no invalid layers; `features_from_2021`
  is read-only, orange `#ff8c00`, `penStyle=2` (dashed); `features` is
  editable, magenta `#ff00c8`, solid.
- **All 19 pan tifs** open with 5 overview levels, 0 corrupt.

## `pan_tif`, reworked (both issues closed)

Originally `pan_tif` called `roi_rift_label.cache_pan` + `load_pan` for *every*
image on *every* run purely to recompute the grey stretch, even when the tif
already existed — ~20 s and ~70 MB of npz cache per image, for a number already
implied by what was on disk. It now **reads the stretch back off the existing
tif** (same DN, same grid) and only falls back to the npz/S3 path when the tif
is absent or unreadable.

Verified by re-running the whole build with all 19 tifs present: zero S3 pan
fetches, no new npz (count stayed at 24), and all 19 stretches **byte-identical**
to the npz-derived values from the previous run.

The same rework closes the corrupt-tif hole. On a full disk `build_overviews`
hits ENOSPC without GDAL raising, so the `.part.tif` → final rename used to put
a truncated image in place, where it survived every later run because `pan_tif`
skips whatever already exists (this actually happened — a 64 MB
`LC09_2025-01-09_p006_B8.tif`). Now guarded at both ends:

- the part file is read back and its overview count checked before the rename,
  so a short write raises instead of being promoted;
- an existing tif that cannot be read is treated as absent and rewritten.

Tested by truncating a good tif to 40 MB: it was detected
(`unreadable (Failed to read directory at offset ...); rewriting`), rewritten
with all 5 overview levels, and its recomputed stretch matched the previous
run's value for that image exactly. `OVERVIEWS` is now a module constant so the
build and the check cannot drift apart.

## Open items

1. **Disk.** The `/home/jovyan` share hit its space limit mid-session: `df`
   reported ~900 G free while every write failed with `ENOSPC`, down to 3 bytes.
   With the user's approval I deleted `notebooks/downloads/stack_2019_20/`
   (2.3 G, 110 raw gitignored Landsat B4 / Sentinel-2 B04 scenes, no derived
   products, regenerable via `stack_2019_20_download.py`). One run still failed
   after that because it was relaunched seconds after the delete, before the NFS
   server had reclaimed the blocks — allow a pause next time. Now at ~921 G free.

## How to re-run

```bash
cd /home/jovyan/git_repos/cloudFreeImages/notebooks
MALLOC_ARENA_MAX=2 /home/jovyan/envs/cloudfree/bin/python \
    roi_digitize_qgis.py Crosson 2021.0 2025.0

# the drift a single file would get, without touching the project
/home/jovyan/envs/cloudfree/bin/python rift_advect.py \
    results/crosson/digitize/2021.0/LC08_2020-11-26_p007_features.gpkg 2025-01-09
```

Re-running is safe, idempotent and now cheap: existing pan tifs and **all**
`features` GeoPackages are kept, the stretches come off the tifs rather than
S3, and only the advected layers and the project are rewritten (so they pick up
anything traced since). A re-run over the full 19 images touches no pan data on
S3 at all — the only network read is the velocity composite for the advection.

Environment: the numbers run under `/home/jovyan/envs/cloudfree/bin/python`
(needs `xarray`/`zarr`/`s3fs`/`geopandas`/`scipy`); the project file is written
by PyQGIS under `$QGIS_PYTHON`, default `/srv/conda/envs/notebook/bin/python`,
which the script calls itself back into. Adding a third epoch is just another
tag: `roi_digitize_qgis.py Crosson 2021.0 2025.0 2026.0` gives that set both a
`features_from_2021` and a `features_from_2025` layer.

## Caveat to keep in mind when using the advected lines

They mark **where the traced ice went**, not what the rift now looks like.
Rifts open and lengthen as they travel — that is the signal, and advection
cannot predict it. The composites are also a mean annual field, so seasonal
swing (~30 m/yr amplitude here) and any speed-up since the fit are absent, and
the scenes are L1GT, so registration between them is not guaranteed. Use an
advected line to *find* a feature again, then trace the real thing into that
image's own `features` layer.
