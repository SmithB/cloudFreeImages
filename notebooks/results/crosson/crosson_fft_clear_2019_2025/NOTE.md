# FFT low-cloud overpasses and clear masks, Crosson, summers 2019-2025

This answers `crosson_fft_cloud_request.md`. It was run on CryoCloud on 2026-11-23 with the cloudFreeImages FFT
classifier.

## Contents

| file | what it is |
|---|---|
| `crosson_landsat_2019_2025.csv` | The overpass list, 1012 rows, with the requested columns. It was made by dem_check's own `scripts/crosson_landsat_list.py`, unchanged apart from `SUMMERS = 2019..2025` and `WINDOW_MONTHS = 2`. |
| `masks/<sensor>_<date>_p<path>_clear480.tif` | 264 clear masks, one for every row with `clear_frac >= 0.5` (`download == True`). |
| `overpass_stats.csv` | Per-overpass statistics behind the list: the fit-box fractions, how each overpass was scored, and its mask file. |
| `qa/*.png` | Contact sheets of the masks (red) over band 4, with the polygon in cyan and the fit box in yellow. |

**Windows.** Each window runs from 1 Nov to 1 Mar, and a summer is labelled by its January. All Landsat 8/9 overpasses with
the sun up are included, both families. There are 1012 in all: 368 ascending and 644 descending.

## Masks

- **Format.** The masks are GeoTIFFs in EPSG:3031 with native 480 m cells, uint8, deflate-compressed. Values are 1 clear, 0 cloud,
  and 255 for no call or no data.
- **Extent.** All masks share one grid, 208 x 242 cells, with x from −1579.965 to −1480.125 km and y from −636.345 to
  −520.185 km. This is the classifier's own 480 m lattice from the October run, extended by whole cells.
- **Area.** A cell is called if its centre lies in the 53-tile fit box or in `crosson_roi.geojson`. Cells outside both are 255.
  The edge cells of the box whose centres fall outside it are 255, so the mask stops up to 185 m inside the box edge.
- **Tags.** Each file carries its overpass, the threshold, the polygon and box `clear_frac` / `data_frac`, the family,
  the sun elevation, and whether it was scored in October or in this extension.
- **Hard calls.** A mask cell is a thresholded score: cloud if the cell's spectral departure is ≥ 0.50, clear
  otherwise. There is no smoothing, no opening and no minimum patch size. The departures themselves can be supplied
  if you want a different threshold.
- **Resolution.** Each cell's departure comes from a 7.68 km FFT window centred on the cell, so the masks are
  effectively about 8 km resolution sampled every 480 m. Cloud edges are blurred by roughly 4 km, and clear holes
  in cloud that are smaller than a window are not resolved.

## List columns

- **Columns.** The columns are exactly those of `crosson_landsat_2019_2023.csv`.
- **Polygon statistics.** `clear_frac`, `clear_rift_zone` and `data_frac` are computed over the Crosson polygon, as before.
  The fit-box versions are in `overpass_stats.csv`, as `clear_frac_box` and `data_frac_box`.
- **`clear_frac`.** This is clear cells divided by *called* cells, not by all polygon cells. Use it together with `data_frac`
  (see below).
- **`clear_rift_zone`.** This is clear rift-zone cells divided by *all* rift-zone cells, as in October. For the new
  rows, it is blank when no rift-zone cell was called (248 rows). For October rows that case reads 0.
- **`sun_el` and `sun_az`.** These are the catalogue's scene-centre means. The dem_check list README says they are
  computed at the polygon centre, but they are not: the two differ by up to 1.06°. The classifier uses the
  polygon-centre value internally, for its sun-dependent offset.
- **`tier` and `download`.** These are the list script's own: A ≥ 0.90, B ≥ 0.70, C ≥ 0.50. There are 264 to download.

## Classifier version and thresholds

- **Code.** cloudFreeImages commit `8350430`, branch `l1c-fft-cloudmask`. The classifier code
  (`notebooks/roi_fft.py`, `notebooks/roi_classify.py`, `cloudFreeImages/fftcloud.py`, `fftspectra.py`) has not changed
  since the Crosson run of 2026-10-16.
- **Spectra.** The input is band 4 TOA reflectance from `s3://usgs-landsat`, warped bilinearly at 30 m and averaged to 60 m.
  The spectra are log power in six octave bands, from 120-240 m up to 3.84-7.68 km, in 7.68 km windows every 480 m.
- **References.** Each (family, season) group has a reference, built from up to 12 overpasses that agree with each other
  (`PARTNER_D = 0.40`, `REF_MAX = 12`, `REF_MIN = 4`).
- **Scene offset.** Each scene gets a brightness offset against its reference. It is measured on shape-clear cells
  (shape departure < 0.1) when at least 1000 such cells exist. Otherwise it is predicted from a per-family fit against
  log10(cot sun elevation).
- **Cloud call.** A cell is cloud when the RMS departure over the six bands is ≥ `THRESHOLD = 0.50`.

### How the 1012 overpasses were scored

- **288 (October run).** These passes cover at least 98% of the polygon with the sun ≥ 5°. They were scored in the
  October run, and their values here are bit-identical to it: departures, offsets, `clear_frac`, `data_frac` and sun
  angles all match. The re-read spectra also match the October cache exactly, in all 309 overpasses that both hold.
- **724 (scored now).** These are scored against the October references, offsets and sun fit, all frozen. They never
  contribute to a reference, so no October score can change. They are:
  - 683 partial-footprint passes;
  - 24 passes with the sun below 5°;
  - 17 passes that reach the fit box but not the polygon. These have no `clear_frac` and therefore no tier, although
    6 of them are ≥ 0.5 clear over the box.
- **Two passes that failed in October** read correctly now:
  - LC08 2021-01-20 p008: `clear_frac` 0.479;
  - LO09 2023-02-28 p007: `clear_frac` 0.067.

## What the masks get wrong

**1. Very small footprints.** Because `clear_frac` counts only called cells, a sliver of a few clear cells
scores 1.0 and earns tier A.
- 67 of the new passes have fewer than 50 called polygon cells, and 20 of those reach tier C or better.
- 21 of the 264 masks have `data_frac` < 0.05.
- Filter on `data_frac`, or on `n_called` in `overpass_stats.csv`, before treating a tier as meaning a usable image.

**2. Partial footprints are otherwise reliable.** To test this, full-cover October passes were cut to the real
footprints of partial passes and re-scored the way a partial pass is scored, including re-measuring the offset on
the footprint alone.
- Per-cell agreement with the full-scene call had a median of 1.00, and a 10th percentile of 0.94 or better in
  every footprint-size bin.
- The ≥ 0.5 decision agreed in 99-100% of cases.

**3. Sun below 5°.** Do not trust these masks. The offset there is extrapolated beyond the fit, and long shadows
change the texture.
- The errors are mostly false cloud. For example, LC08 2019-02-05 p164 (sun 1.3°) looks largely clear but scores
  0.02.
- Eight masks are in this class: LC08 2018-11-12 p161, 2018-11-19 p162, 2019-01-22 p162, 2019-01-24 p160,
  2019-01-25 p167, 2019-01-27 p165 and 2019-02-03 p166, and LC09 2023-11-16 p163.

**4. Smooth surfaces read as cloud more often.** The test measures departure from the expected texture, which in
practice is closer to *trackability* than to cloud.
- In mostly clear descending scenes (`clear_frac` 0.5-0.9), 58% of the smoothest fifth of cells are called clear,
  against 83% of the roughest fifth.
- Very smooth snow is therefore more likely to be marked cloud.
- Fine speckle from drifting snow is also called cloud. That is intended, since it hides the surface texture too.

**5. Rock, shadow and the ice front.** On clear days, the nunataks (the massif at upper right) and parts of the ice rise
at lower left are often called cloud, because their shadows move with the sun.
- The NW corner of the box (the ice front and mélange) is also often called cloud. That area changes from year to
  year, so it drifts from the reference.
- In descending scenes that are ≥ 0.9 clear over the polygon, 95% of polygon cells are clear, against 85% of the box
  cells outside it (81% north, 79% east, 89% west).
- In cloudy scenes, the clear rate is the same inside and outside the polygon (6%). So the cells outside the polygon
  err towards cloud and do not let extra cloud through as clear.
- Ascending scenes call only 87% of the outside cells. Their references are thinner there: for example, the
  ascending 2024 reference covers 94% of the grid.

**6. Cloud shadows** were not tested separately at Crosson. A shadow that changes the texture will be called cloud. A
shadow over uniform snow that leaves the texture unchanged may not be.

**7. Box and polygon fractions mostly agree.** `clear_frac_box − clear_frac` has a mean of 0.001 and a standard
deviation of 0.08. Even so, 23 passes reach 0.5 only over the box, and 22 only over the polygon.

## The 10 comparison overpasses that had no FFT score

| overpass | sun_el | data_frac | clear_frac | clear_rift_zone | clear_frac_box |
|---|---|---|---|---|---|
| LC08 2023-11-10 p008 | 25.6 | 0.957 | 0.620 | 0.772 | 0.665 |
| LC09 2024-01-05 p008 | 29.6 | 0.948 | 0.980 | 0.982 | 0.975 |
| LC09 2024-01-16 p005 | 27.1 | 0.864 | 1.000 | 1.000 | 0.999 |
| LC09 2024-01-21 p008 | 26.6 | 0.949 | 1.000 | 1.000 | 0.999 |
| LC09 2024-02-01 p005 | 23.2 | 0.864 | 0.252 | 0.093 | 0.279 |
| LC09 2024-11-04 p008 | 24.1 | 0.934 | 0.945 | 0.969 | 0.946 |
| LC08 2024-11-23 p005 | 28.0 | 0.865 | 0.799 | 0.828 | 0.864 |
| LC08 2024-11-28 p008 | 29.5 | 0.945 | 0.937 | 0.962 | 0.905 |
| LC08 2024-12-14 p008 | 30.8 | 0.959 | 0.943 | 0.961 | 0.944 |
| LC09 2025-02-03 p005 | 22.4 | 0.859 | 0.726 | 0.660 | 0.754 |

The other 15 already had October scores, and those scores are unchanged here. `qa/compare_00.png` shows all 10 of these
overpasses.

## `overpass_stats.csv` columns

- **Fractions.** `data_frac`, `n_called` and `clear_frac` cover the polygon; the `_box` versions cover the fit box.
- **`october_run`.** True if the pass was scored in October.
- **`in_reference`.** True if the pass was one of its group's reference contributors. Such a pass was scored with
  itself left out of the reference.
- **`ref_window_seasons`.** How many seasons either side the group's reference had to borrow from.
- **`offset` and `offset_src`.** The scene offset, and whether it was `measured` or predicted from the `sun`.
- **`n_shape_clear`.** The number of cells the offset was measured on.
- **`mask`.** The mask file, if there is one.

## QA sheets

- `compare_00.png`: the 10 comparison overpasses above.
- `newkeep_00.png`: newly scored passes with `clear_frac` ≥ 0.5 and `data_frac` > 0.05.
- `lowsun_00.png`: passes with the sun below 5°.
- `octclear_00.png`: October passes ≥ 0.9 clear, showing the false cloud on rock and at the ice front.
