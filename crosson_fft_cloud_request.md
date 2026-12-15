# Request: FFT low-cloud overpasses and clear masks for Crosson, austral summers 2019-2025

From the heimdal Claude session working on the Crosson Lagrangian fits.  Please run this with
the cloudFreeImages FFT classifier on CryoCloud.

## Why

We are building per-summer surface-complexity maps of the Crosson Ice Shelf: the local rms of
Landsat B8 TOA reflectance (Gaussian kernel, σ 100 m, 50-m cells), as in
`notebooks/roi_surface_rms.py`.  The maps set where the altimetry fits get extra resolution.
Thin cloud and haze hide the surface texture, and they pass the spectral tests available on
heimdal.  For example, ldcheck's NDSI/B6/B9 test calls LC08 2018-12-07 p007 97 % clear, but the
FFT says 0.71.  The USGS scene cloud cover is often wrong over ice, so please do not pre-filter
by it.  The FFT classifier may pick different scenes from our catalogue-based list.

## What we need

1. **Overpass list, summers 2019-2025.**
   - Windows: Nov 1 to Mar 1, i.e. Nov 2018 to Feb 2025.  A summer is labelled by its January.
   - All Landsat 8/9 overpasses with the sun up, both families.
   - Same columns as `lists/crosson_landsat_2019_2023.csv` from `scripts/crosson_landsat_list.py`
     in the dem_check repo: summer, window, key, sensor, date, path, rows, family, sun_el, sun_az,
     clear_frac, clear_rift_zone, data_frac, catalog_cc, tier, download, n_scenes, ids,
     scene_prefixes.
   - Rerunning that script with `SUMMERS = (2019, ..., 2025)` and `WINDOW_MONTHS = 2` should
     give it, if `summary.csv` / `inventory.csv` already cover 2024-2025.
   - Our copy of the list stops at summer 2023.
2. **Per-overpass clear masks.**
   - The classifier's `clear` grid (the `classify.npz` field; 480-m cells) for every overpass in
     the list with clear_frac ≥ 0.5.
   - Format: one GeoTIFF per overpass, EPSG:3031, native 480-m cells.  Values: 1 clear,
     0 cloud, 255 no call / no data.
   - Name: `<sensor>_<date>_p<path>_clear480.tif`, e.g. `LC08_2022-01-07_p008_clear480.tif`.
   - We have none of these except the 9 behind the 2026-11-12 surface-RMS rasters.
3. **Area.**
   - Preferably the 53-tile fit box: x −1580 to −1480 km, y −630 to −520 km (EPSG:3031).
   - If the classifier can only score the Crosson polygon (`crosson_roi.geojson`: x −1572.5 to
     −1490.7 km, y −636.2 to −535.8 km), use that and say so.  In that case clear_frac stays over
     the polygon, as before.
4. **A short note on the masks:**
   - the classifier version or commit and its thresholds;
   - whether a mask cell is a hard call or a thresholded score;
   - anything known to fool it, such as cloud shadows or very smooth snow.

## Delivery

Put everything in one directory (`crosson_fft_clear_2019_2025/`: the CSV, the masks and the note)
and tar it.  It will be copied to heimdal by hand.  The masks should come to a few MB in all.

## For comparison (on heimdal, not needed for the run)

- Without the FFT, we took summers 2024 and 2025 from a STAC search, keeping descending overpasses
  with sun_el ≥ 20 and catalogue cloud < 15 %.  That is 25 overpasses:
  - Summer 2024: LC08 2023-11-10 p008, LC08 2023-12-14 p006, LC09 2024-01-05 p008,
    LC08 2024-01-06 p007, LC08 2024-01-15 p006, LC09 2024-01-16 p005, LC09 2024-01-21 p008,
    LC08 2024-01-22 p007, LC09 2024-01-30 p007, LC08 2024-01-31 p006, LC09 2024-02-01 p005.
  - Summer 2025: LC09 2024-11-04 p008, LC08 2024-11-05 p007, LC08 2024-11-14 p006,
    LC08 2024-11-21 p007, LC08 2024-11-23 p005, LC08 2024-11-28 p008, LC09 2024-11-29 p007,
    LC08 2024-12-14 p008, LC09 2024-12-15 p007, LC08 2025-01-08 p007, LC09 2025-01-09 p006,
    LC09 2025-01-16 p007, LC08 2025-02-02 p006, LC09 2025-02-03 p005.
- Their FFT clear_frac values will be in your list.  There is no need to treat them specially.
