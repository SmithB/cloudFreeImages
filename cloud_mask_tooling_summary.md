# Tools used to find cloud-free images

Written 2026-12-15, from the state of branch `l1c-fft-cloudmask`. Two ROIs are
covered: **Crosson Ice Shelf, Antarctica** (`notebooks/roi_*.py`) and
**Umiamako Glacier, Greenland** (`notebooks/gl_*.py`). The underlying cloud
test is the same idea in both — the texture spectrum of the surface, measured
by windowed FFT — but the two places broke it in different ways, so the
classifiers around it differ.

---

## Crosson Ice Shelf

The fuller written version of this is `README.md` §"Picking images for a named
ROI, from Landsat alone".

### Where the images come from

- **Inventory**: LandsatLook's STAC API (`pystac_client` against
  `https://landsatlook.usgs.gov/stac-server`), queried per polygon in
  `notebooks/roi_fft.py:120-136`. For Crosson this gave **2757 overpasses**, of
  which 670 reach 98 % of the polygon with the sun up.
- **Pixels**: the requester-pays `usgs-landsat` S3 bucket, read directly from
  the CryoCloud hub (same AWS region, so a band takes seconds rather than the
  ~70 s an overpass cost via LandsatLook). `roi_surface_rms.py` can warp
  straight from bucket keys when STAC has dropped a scene the bucket still
  holds — as it has for LC09 2021-12-23 p007.
- **Gridding**: rasterio/GDAL warp onto EPSG:3031, with the grid *phased on
  Landsat's own pixel edges* (multiples of 30 m offset by 15 m for the 60 m
  work; 7.5 mod 15 for the 15 m panchromatic) rather than snapped to round
  coordinates, so no resampling blur enters the texture measurement.
- USGS scene cloud cover is carried in the tables but **never used as a
  filter** — it is unreliable over ice.

### The cloud test

- `cloudFreeImages/fftspectra.py` — windowed-FFT octave-band power, a batched
  reimplementation of surfStats' `scale_map_fft2` (checked against its GeoTIFF
  output to float32). 7.68 km windows every 480 m on the 60 m red band, six
  octave bands from 120–240 m up.
- `cloudFreeImages/fftcloud.py` — the per-cell classifier: clear ice has a
  characteristic texture spectrum, cloud changes it; a cell is cloudy when its
  RMS departure from a clear reference crosses threshold.
- `notebooks/roi_fft.py` — builds and caches the spectra per overpass, throwing
  the band away (~2 MB against ~20 MB, ~25 s each, restartable). Crosson's cache
  is **667 overpasses, 1.1 GB**.
- `notebooks/roi_classify.py` — the Crosson classifier, threshold 0.50. Two
  measurements forced a redesign away from the Pine Island approach:
  - the surface does not persist — clear-to-clear spectra differ by 0.26 RMS
    within a season and 0.63 after eight years, as far as cloud moves them — so
    references are built **per season**;
  - clear sky is rare — about **one descending overpass in eight** — so a
    season holds two to six clear images, too few for the tight-cluster rule to
    find unaided.

  So the clear images are found first with **no reference at all**, by asking
  which overpasses agree with another overpass: two cloud-free images of the
  same ice agree to 0.1–0.3 RMS of log power, while cloud is never in the same
  place twice. That is one matrix product over the whole record. The reference
  is then built from the agreeing overpasses, and contributors are compared
  against a reference rebuilt without them.

### Choosing and checking the picks

- `notebooks/roi_select.py` — groups picks into **solar-geometry boxes**
  (spring / solstice / autumn) rather than date ranges: a sun-synchronous orbit
  traces a loop in (azimuth, elevation) over a season, and widening a date
  window to reach a cloudy season walks the sun round that loop. Output:
  `results/crosson/selection.csv`, `set_*.png`.
- `notebooks/roi_sheet.py` — contact sheets with a Wallis local-contrast
  stretch and the cloudy cells veiled in red. This is how a verdict gets
  checked; the numbers mean nothing until the images agree with them.

### Built on the clear sets

- `roi_scalemap.py` / `roi_scalemap_qgis.py` — the same FFT transform on the
  15 m pan band, into a QGIS project on one stretch for every layer, with the
  sun term removed.
- `roi_digitize_qgis.py` + `rift_advect.py` — hand-tracing project per epoch,
  with earlier tracings advected forward along ITS_LIVE v2 annual composites
  (~3.8 km of drift over 2021 → 2025).
- `roi_surface_rms.py` — local mean and RMS of pan reflectance under a 200 m
  Gaussian for the clear picks around 1 January.
- `~/crosson_fft_export/` — the packaged clear-mask export answering
  `crosson_fft_cloud_request.md`, delivered 2026-11-23 as
  `results/crosson/crosson_fft_clear_2019_2025.tar`.

Adjacent, not image-finding: `rift_icesat2.py` screens candidate rifts with
SlideRule/ICESat-2 ATL03 before they are labelled.

The pipeline is three commands, parametrised by polygon name:

```bash
cd notebooks
MALLOC_ARENA_MAX=2 python roi_fft.py Crosson 3
MALLOC_ARENA_MAX=2 python roi_classify.py Crosson
python roi_select.py Crosson
```

---

## Umiamako Glacier

Committed as 84fd0f5; not yet written up in `README.md`. ROI polygons live in
`notebooks/greenland_ROI_polys.geojson` (untracked); most work is on
`Umiamako_front`, a 30 × 30 km box at the terminus.

### Where the images come from

- Same route as Crosson — LandsatLook STAC for the inventory, requester-pays
  `usgs-landsat` S3 for the pixels — but everything is in **EPSG:3413**, and
  Landsat here is natively UTM 22N, so there is **no grid phase to match** and
  every pixel is resampled (cubic, to protect the finest band).
- `notebooks/gl_stack.py` caches one `.npz` per overpass holding R/G/B at 30 m
  (TOA reflectance ÷ sin elevation), `QA_PIXEL`, and the red-band spectra. The
  `Umiamako_front` record is **1459 overpasses inventoried, 784 cached**.
  Night-side paths (sun in the NW, 6–12° up) are excluded; daytime paths 11–15
  are kept.
- **Windows are 1.92 km every 240 m** (`N_LW=32` at 30 m, five octave bands from
  60–120 m), not Crosson's 7.68 km: the trunk is only ~4 km wide between rock
  walls, and a 7.68 km window would mix ice, rock and fjord.
- `notebooks/gl_grimp.py` reads GRIMP v5 velocity mosaics (NSIDC-0725/0727/0731)
  from NSIDC's S3 bucket with temporary EarthData credentials, cached in
  `~/.cache/cloudfree`. GRIMP is the authoritative advection here; ITS_LIVE is
  only for finding correlated features. Note that a process reading GRIMP must
  not also read the requester-pays Landsat bucket — GDAL takes credentials from
  the environment, and those are two different identities.

### Why the Crosson classifier does not transfer

`notebooks/gl_classify.py` is a different classifier, and the reasons are
measured on Umiamako 2020:

- **Overcast overpasses agree with each other.** Whole-image agreement is
  0.06–0.4 between clear overpasses and ~1.0 between clear and overcast, **but
  0.4–0.7 between two overcast ones** — featureless cloud has the same flat
  spectrum everywhere. So "cloud is never in the same place twice", which is
  what finds the clear Crosson images, fails outright here.
- **What separates them is texture _level_**: median log power of the finest
  band is −4.6…−4.9 clear and −7.5…−8.4 under overcast, against a sun effect of
  ~0.3 over the season. A freely fitted per-scene offset hides exactly that, and
  would hide thin cloud too, which mainly attenuates texture — so the offset is
  clipped at ±0.25.
- **The surface changes within a season.** Snow goes, bare ice and melt water
  and crevasses appear, the fjord empties and fills with ice. So references are
  built from overpasses *close in time*, not pooled over the season.

### How it works

1. **Anchors** — overpasses whose texture level is within 1.0 of the most
   textured overpass inside ±30 days, *and* which agree (≤ 0.45) with at least 2
   such overpasses inside ±48 days. 303 of the 784 overpasses are anchors.
2. **Sun slope** fitted to the anchor pair offsets: **+0.65** per unit
   log10(cot elevation) for this ROI.
3. **Reference** per overpass: per cell, the median of the sun-normalised
   anchor spectra within ±24 days (excluding itself), widened until 2 anchors
   cover the cell.
4. **Departure** = RMS over bands of (spectrum − sun-shifted reference −
   offset), offset held within ±0.25.
5. **Local noise, and a threshold that follows it.** How far clear overpasses
   depart from their reference depends on the time of year: 0.04–0.11 in April,
   when the surface is still, but 0.2–0.26 in July–August. So an overpass's
   noise is the median departure of nearby anchors; a cell is cloudy at 3 × that
   noise, clipped to [0.25, 0.50]. An anchor departing more than 2 × its noise is
   demoted and the references rebuilt, iterating up to 12 passes (this catches
   the thin veil of 2023-04-11, which a fixed 0.5 passed).
6. **Two kinds of cell are reported but not scored**: windows touching the
   **fjord** (open water and drifting icebergs agree with nothing — defined from
   GRIMP velocity gaps, or from Smith & Sutterley's ATL14/15 ice masks for years
   GRIMP does not cover), and **smooth** cells whose clear texture level is below
   −6.0, like the snow plateau north-east of the glacier, where clear ice is as
   featureless as cloud. For `Umiamako_front` that is 5 % fjord and 1 % smooth,
   leaving 14701 scored cells.

Worth recording: **`QA_PIXEL` (USGS Fmask) does not separate these cases** — it
flags a clear 2020-04-01 at 15 % while flagging visibly cumulus-strewn frames at
2–8 %. It is cached as a baseline, not used as a filter.

### Output

- `notebooks/gl_movie.py` — true-colour movies of every overpass at least 75 %
  clear over the judgeable cells, one stretch for all frames, a grey veil only
  over *broad* cloudy patches (≥ 10 km² after an opening — scattered flags on a
  clear day are real surface change on the melting trunk and Rink's crevasses),
  with silent-film title cards per season.
  `results/umiamako_front/movie_2015-2026.mp4` is **212 frames across 12
  seasons** (15 15 10 9 10 10 13 21 22 31 26 30 per season).
- `notebooks/gl_water.py` — standing-water mapping on the clear frames, in
  seven regions A–G. Water is `log(g/r) > 0.25` and
  `log(g/r) − log(b/g) > 0.12` on TOA reflectance; NDSI-style `NDWI_ice` is
  useless here because every sky-lit snow shadow passes it (shadow reddens
  evenly, Rayleigh; water bends at red).

```bash
cd notebooks
MALLOC_ARENA_MAX=2 python gl_stack.py Umiamako_front 4
python gl_classify.py Umiamako_front
python gl_movie.py Umiamako_front
python gl_water.py Umiamako_front
```

---

## The two in one line each

Crosson: *find the clear images by which ones agree with each other, then build
a per-season reference from them.* Umiamako: *agreement is useless because
overcast agrees with overcast, so anchor on absolute texture level and compare
each image with its neighbours in time, with a threshold that tracks how much
the surface is changing that week.*
