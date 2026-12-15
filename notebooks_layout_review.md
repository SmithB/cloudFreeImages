# What in `notebooks/` wants to move

Reviewed 2026-12-15 against branch `l1c-fft-cloudmask`: 43 Python scripts and 7 notebooks in
`notebooks/`, against 17 modules in `cloudFreeImages/`. Nothing here has been moved — this is
the list, with the evidence for each item and a proposed destination.

Two separate questions are answered: **what is library code sitting in a script** (part 1), and
**what is a one-notebook helper sitting at the top level** (part 2).

---

## Part 1 — code that belongs in the `cloudFreeImages` package

Ordered by payoff. "Duplicated" below means the same logic, not just the same name — each was
compared line by line.

### 1. The sun. Fix this one first, because it is backwards right now

The package exports the **less accurate** solar calculator and a script holds the accurate one:

| where | what | accuracy against the scene metadata |
|---|---|---|
| `cloudFreeImages/fftcloud.py:75` `solar_elevation` | short Fourier series | 0.05–0.33° off in elevation, Nov–Feb (a declination error) |
| `notebooks/roi_surface_rms.py:150` `sun_position` | full NOAA/Meeus | 0.003° in elevation, 0.009° in azimuth |

Anything fitting an illumination correction reads the first one today, including
`roi_fft.inventory`'s `sun_el_roi`, which is what the whole offset model is regressed against.

**Move to a new `cloudFreeImages/solar.py`:** `sun_position`, `grid_north` (azimuth of grid north,
needed for hillshading), and `log_cot` (already in `fftcloud`). Keep the old formula only if
something needs bit-for-bit reproduction of past results, and if so name it
`solar_elevation_fourier` and say in its docstring what it costs.

Also in `roi_surface_rms.py` and worth taking along: `mtl()` and `scene_info()`, which parse a
Landsat MTL file into a dict. Nothing else in the repo can read an MTL.

### 2. The named-polygon-and-its-grid layer

`polygon()`, `grid()`, `cache_dir()`, `inventory_file()` are written twice, in
`roi_fft.py:58-106` and `gl_stack.py:62-105`, and `polygon()` a third time in
`rift_edge_label.py`. The two copies differ only in constants:

| | `roi_fft.py` (Antarctica) | `gl_stack.py` (Greenland) |
|---|---|---|
| projection | EPSG:3031 | EPSG:3413 |
| pixel size | 60 m | 30 m |
| grid phase | 15 m, to match Landsat's own pixel edges | none — Landsat is UTM here, so every pixel is resampled anyway |
| padding | half an analysis window | half an analysis window |

**Move to `cloudFreeImages/sitegrid.py`**, or extend `roi.py`, which already owns `ROI`,
`ROIGrid` and `make_grid` for the ITS_LIVE grid — so this is an extension of an existing idea
rather than a new one. One dataclass holding (polygon file, projection, pixel size, phase, pad)
replaces both copies, and the phase argument stops the next site from silently losing its finest
scale to resampling blur.

### 3. The Landsat catalogue query

`inventory()` exists in five scripts (`roi_fft`, `gl_stack`, `fft_stack_download`,
`landsat_history_download`, `stack_2019_20_download`). The two current ones are ~90 % identical
and share all the non-obvious parts:

- the retry policy that exists because LandsatLook answers some search pages with 5xx, on a POST;
- grouping scenes into one row per *satellite pass* — several along-track scenes, one date;
- the `roi_cover` fraction, from the union of the scene outlines against the polygon;
- the `"LC08 2023-12-14 p006"` identifier, and `key_of()`, which parses it back out of a filename.

**Move to `cloudFreeImages/landsat.py`.** What stays in each script is only the usability rule —
which sun elevation, which coverage, which orbit directions the site accepts.

### 4. Reading a band from the requester-pays bucket

Three implementations: `gl_stack.s3_href` + `warp` (`gl_stack.py:155-180`),
`roi_surface_rms.s3_band` + `cache_pan_s3`, and the package's own
`downloader.download_scenes_mosaic`, which goes through LandsatLook instead of S3 and is
**~50× slower** (≈ 70 s per pass against ≈ 1.3 s per band in region). The package today ships
only the slow route.

The reflectance scaling `2 × 10⁻⁵ × DN − 0.1` is also written out separately in at least four
scripts, with the no-data convention (`DN = 0`) handled slightly differently each time.

**Move to `cloudFreeImages/landsat.py`:** the S3 key builder, the mosaic-and-warp call with its
GDAL options, and one `to_reflectance()`. `roi_surface_rms` already proves the S3 route is
bit-identical to the LandsatLook one, and it is the only route that works when the catalogue has
dropped a scene the bucket still holds.

### 5. `gl_grimp.py` — move the file as it stands

It is already a pure data-access module: no CLI, no site constants, a usage example in its
docstring, and it is the Greenland sibling of `catalog.py` and `downloader.py`. It also carries a
credential subtlety that belongs in library documentation rather than in a script comment — NSIDC
hands out hour-long S3 credentials against the EarthData login, and because GDAL reads
credentials from the process environment, **a process that reads velocity must not also read the
requester-pays imagery bucket**.

**Move to `cloudFreeImages/grimp.py`.** No refactoring needed.

### 6. Display helpers

| helper | copies | what it does |
|---|---|---|
| `wallis` | `roi_sheet.py:27`, `fft_landsat_history.py` — identical | local-contrast stretch, so texture reads at any sun elevation |
| `km_axes` | `fft_landsat_stack`, `fft_stack_figures` | axes labelled in km instead of projection metres |
| `scale_bar` | `gl_water`, `velocity_maps_20191024` | |
| `outline` | `fft_label_errors`, `gl_water` | draws the boundary of a boolean mask |
| `panel` / `sheet` | `roi_sheet`, `roi_scalemap`, `roi_surface_rms`, `stack_2019_20_tiers` | contact sheet of many images with a verdict drawn on |

**Move to `cloudFreeImages/display.py`**, or extend `visual.py`. `wallis` in particular is the
one piece of display code that changes what a reader concludes from an image, so it should have
one definition and a test.

### 7. Advection along a velocity field

`rift_advect.py` is already written as a library with a thin CLI, and `advect` appears in three
other scripts (`fft_stack_classify`, `fft_window_metric_test`, `roi_damage_ref`).

**Move to `cloudFreeImages/advect.py`**, and while moving it, make the velocity source an
argument. It reads ITS_LIVE annual composites today; the Greenland work requires GRIMP, so the
function as written would give the wrong answer if it were ever pointed north. That is a latent
trap, not a current bug — nothing points it north yet.

### 8. Classifier primitives — but only the primitives

Shared between `roi_classify.py` and `gl_classify.py`, and partly already in `fftcloud.py`:

- `on_grid()` — identical in both, scatters a per-cell vector back onto the raster;
- `pair_offset()` / `agreement()` — the pairwise distance matrix between images;
- the sun-slope fit from pair offsets;
- the "median of neighbouring references, widened until enough cover each cell" loop;
- the departure calculation itself.

**Add to `cloudFreeImages/fftcloud.py`.** The caution: the three classifiers genuinely differ in
*policy* — one pooled reference fixed in space (Pine Island), one reference per season (Crosson),
anchors by absolute texture level with a threshold that tracks local scatter (Greenland). Lift the
primitives; leave each site's policy in its own script. Unifying the policies would be a mistake,
and each is justified by measurements recorded in its docstring.

### 9. The PyQGIS project writer

`roi_digitize_qgis.py:62` already does `from roi_scalemap_qgis import run_build` — one script
importing another script's infrastructure, which is the signal that the infrastructure is
library code. Shared: the self-re-invocation under QGIS's own Python, `.qgz` packaging (a `.qgs`
needs a sidecar attachment zip and leaves backup files), `GDAL_PAM_ENABLED=NO` to stop QGIS
writing a histogram sidecar per raster, and the mutually-exclusive layer-group idiom that makes
clicking down a list flip between images.

**Move to `cloudFreeImages/qgis_project.py`.**

### 10. The water test

`gl_water.water_mask` is ~15 lines and self-contained, and its docstring carries the finding that
the conventional index fails here. **Move to `cloudFreeImages/water.py`** when something besides
Umiamako needs it; low priority while it has one caller.

---

## Part 2 — scripts that should go in a subdirectory named after their notebook

Applying the convention literally, `notebooks/` has seven notebooks and these are their helpers:

| notebook | imports | verdict |
|---|---|---|
| `pine_island_glacier_example.ipynb` | package only | nothing to move |
| `visual_check.ipynb` | package only | nothing to move |
| `label_rift_regions.ipynb` | `roi_damage_ref`, `roi_rift_label` | **leave** — both are also imported by `rift_icesat2`, `roi_surface_rms`, `rift_edge_label`, `roi_digitize_qgis`. They are shared Crosson infrastructure, not this notebook's helpers |
| `label_round2_s2.ipynb` | `vouch_gui` | see below |
| `vouch_never_vouched_landsat.ipynb` | `vouch_gui`, `fft_landsat_stack`, `fft_stack_classify` | see below |
| `vouch_never_vouched_s2.ipynb` | `vouch_gui`, `fft_apply_vouches`, `fft_stack_classify` | see below |
| `gl_water_workflow.ipynb` (new) | `gl_*`, plus its own `gl_water_workflow/helpers.py` | already follows the convention |

**The three labelling notebooks share their helpers**, so no single notebook-named directory
fits. Two defensible readings of the convention:

- `vouch_gui.py` (31 KB, a matplotlib GUI for marking images by hand) is general enough to be
  library code → `cloudFreeImages/vouchgui.py`, with `fft_apply_vouches.py` and
  `fft_threshold_from_labels.py` beside it as the code that turns labels into a threshold. **This
  is my recommendation**: three callers is the definition of shared.
- Or treat the three notebooks as one workflow and give them a shared
  `notebooks/hand_labelling/` directory. Honest, but it is a directory named after a workflow,
  not a notebook, so it bends the rule you asked for.

### The larger finding: 19 scripts belong to no notebook at all

Nothing imports them, no notebook uses them, and the README never mentions them:

```
cloudmask_metrics_pig      cloudmask_spectral_pig    cloudmask_thresholds_pig
cloudmask_two_test_preview fft_b01_test              fft_cloud_classify
fft_label_errors           fft_landsat_seasons       fft_reference_options
fft_stack_figures          fft_stack_itslive         fft_stack_spectra
fft_threshold_from_labels  fft_window_metric_test    landsat_history_download
stack_2019_20_download     stack_2019_20_tiers       velocity_maps_20191024
fft_landsat_history
```

(`fft_landsat_history` is imported only by `fft_landsat_seasons`, which is itself in this list;
`fft_stack_download` only by `fft_b01_test`, likewise.)

These are the Pine Island method-development record — the threshold sweeps, the reference-option
comparison, the window-metric test, the band-01 test. Several hold measurements that the current
design rests on and that exist nowhere else (`fft_reference_options.py` is 30 KB and is cited from
`fftcloud.py`'s own docstring as where the classifier was tested). They are not notebook helpers
and they are not library code; they are experiments.

**Suggested:** `notebooks/experiments/pig_cloudmask/` for the `cloudmask_*` and `stack_2019_20_*`
scripts, `notebooks/experiments/pig_fft/` for the `fft_*` ones, each with a short `README.md`
saying which question the scripts answered and what the answer was. That keeps the top level to
the pipelines the README documents, without deleting the provenance of the design.

### Also

- `notebooks/Untitled.ipynb` — one empty cell, untracked. Delete.
- `notebooks/.ipynb_checkpoints/` and `notebooks/__pycache__/` are present in the working tree;
  worth a `.gitignore` line if not already covered.

---

## Suggested order of work

1. `solar.py` — it is a correctness problem, not a tidiness one, and it is small.
2. `grimp.py` — a file move, no edits.
3. `landsat.py` (inventory + S3 band reading) — the biggest de-duplication, and it removes five
   near-copies.
4. `sitegrid.py` — touches every pipeline, so do it once the above are stable.
5. `display.py`, `qgis_project.py`, `advect.py` — mechanical.
6. `fftcloud` primitives — last, and conservatively.
7. The `notebooks/experiments/` move, which is pure bookkeeping and independent of the rest.

Each of 1–6 needs its tests added under `tests/`, which already covers `fftcloud`, `cloudmask`,
`spectral`, `visual` and the rest of the package.
