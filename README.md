# cloudFreeImages

Find cloud-free satellite images of ice, in places and seasons where the
cloud masks that ship with the imagery do not work.

Over bright ice a cloud detector written for land has little to go on: cloud
is not much darker than the surface, often not much colder, and thin cloud has
no edge to find. The cloud fraction delivered with a Landsat scene shows it —
over the glaciers studied here it has called a clear April image 15 % cloudy
while giving visibly cumulus-strewn images 2–8 %.

## The idea: cloud is what takes the texture away

An ice surface has structure at every scale — crevasse fields, flow stripes,
rifts, hollows, the granular look of bare ice. Cloud and haze scatter light
back before it has reached the ground and returned, so that structure fades
long before a scene looks obviously cloudy. The question asked of each patch
of ground is therefore not *is this bright or grey?* but **does the ground
here still look as rough as this ground usually looks?**

Each image's red band is cut into overlapping windows, and the power in each
window is measured in octave wavelength bands, from a few tens of metres to a
few kilometres (`fftspectra.py`, which reproduces surfStats' `scale_map_fft2`
in one batched transform). A patch is cloudy when its spectrum sits further
from a clear reference for the same ground than a threshold allows
(`fftcloud.py`). Verdicts come out every 240–480 m, so a scene is usable in
part: most of what this finds is not a clear image but the clear half of one.

Everything difficult is in the words *clear reference*, because nothing
outside the images says which of them are clear. The answer differs by site,
and each of these was measured rather than assumed:

| site | how the clear images are found | why that way |
|---|---|---|
| Pine Island Glacier | one reference pooled over the whole record, fixed in space | the surface persists well enough over 2018–21 for a single reference to hold |
| Crosson Ice Shelf | first the images that **agree with each other**, then a reference per season | the surface does not persist: two clear images eight years apart differ as much as cloud makes them differ |
| Umiammakku Isbræ | first the images that are **roughest in absolute terms**, then a reference from their neighbours in time | agreement fails here — two overcast images agree with each other, since featureless cloud looks the same everywhere |

The sections below give the measurements behind each, and the docstring of
each script carries them too.

## Picking images for a named ROI, from Landsat alone

`notebooks/roi_*.py` is the current pipeline, and it judges a polygon on
nothing but that polygon's own Landsat record — no Sentinel-2 reference, no
velocity product. It runs for any polygon in
`notebooks/P7F907_916_ROI_polys.geojson`:

```bash
cd notebooks
MALLOC_ARENA_MAX=2 python roi_fft.py Crosson 3   # inventory, then cache every overpass
MALLOC_ARENA_MAX=2 python roi_classify.py Crosson
python roi_select.py Crosson
```

`roi_fft.py` reads each overpass's red band from the requester-pays
`usgs-landsat` bucket, averages it onto a 60 m EPSG:3031 grid phased on
Landsat's own pixel edges, turns it into octave-band log power in 7.68 km
windows every 480 m, and throws the band away: ~2 MB an overpass against
~20 MB, and ~25 s each. The grid is the polygon's bounding box padded by half
a window, so every cell inside the polygon has a full window of data.

`roi_classify.py` then has to decide which of those overpasses are cloud-free
without anything to compare them against. **The clear ones are found first, by
asking which overpasses agree with another overpass** — two cloud-free images
of the same ice agree to 0.1–0.3 RMS of log power, while cloud is never in the
same place twice. That is one matrix product over the whole record. Only then
is the usual reference built, from the agreeing overpasses, and every image
compared with it; contributors are compared with a reference rebuilt without
them.

Two things force this design, and both are measured rather than assumed:

- **The surface does not persist.** Between two cloud-free Crosson overpasses
  the spectra differ by 0.26 RMS within a season, 0.35 one to two years apart
  and 0.63 after eight — as far as cloud moves them. So every reference is
  built within a season, widening to the neighbours only when a season cannot
  fill one. Over fast, crevassed ice a reference pooled over the record would
  call the ice cloudy in the years furthest from its middle.
- **Clear sky can be rare.** About one Crosson descending overpass in eight is
  cloud-free, so a season holds two to six of them — too few for the
  tight-cluster rule to pick out unaided.

`roi_select.py` turns the result into sets of images that share a solar
geometry. A sun-synchronous orbit sees one place at one local solar time, so
over a season the sun traces a loop in (azimuth, elevation) and the date says
where on it an overpass sits; a set is a box on that loop, not a range of
dates, because widening a date range to reach a cloudy season walks the sun
round the loop. `roi_sheet.py` draws any list of overpasses with the verdict
painted on them, which is how the verdict gets checked.

`roi_scalemap.py` then runs the same windowed-FFT transform on the **15 m
panchromatic** band of the overpasses that survived, into one directory per
season:

```bash
python roi_scalemap.py Crosson 2        # the picks; --min-clear X for everything above X
```

Six octave bands at 15 m are 30–60 m to 960–1920 m — the scales crevasses and
rifts live at — against 120–240 m to 3840–7680 m from the 60 m red band the
cloud test uses. The windows are 1.92 km, and because the cells are N/4 = 32
px apart they land on the same 480 m grid as the cloud mask, to 7.5 m. That
7.5 m is Landsat's panchromatic pixel phase: its pixel edges sit half a pan
pixel off the 30 m grid (x and y both 7.5 mod 15 in EPSG:3031), so the grid is
nudged onto them rather than snapped to the 60 m one — warping onto the
unshifted grid would interpolate every pixel, and bilinear blur takes out the
30–60 m band first.

`roi_scalemap_qgis.py` puts those maps in a QGIS project as colour — red
480–1920 m, green 120–480 m, blue 30–120 m, each the mean of two octave bands
— on **one stretch for every layer** (2–98 % of each colour over the clear
cells inside the polygon), after removing the sun: the classifier's scene
offset is `intercept(season) + slope × log10(cot elev)`, and the sun term is
subtracted so every map reads as if the sun were 25° up. Each overpass carries
a veil over the cells the FFT test called cloudy, and each solar-geometry set
is a mutually exclusive group, so clicking through it flips the seasons:

```bash
python roi_scalemap_qgis.py Crosson               # slope refitted from summary.csv (+1.20)
python roi_scalemap_qgis.py Crosson --slope 1.6   # or given
```

The project is written by PyQGIS, so it needs the Python that ships with QGIS
(`$QGIS_PYTHON`, by default the hub's `/srv/conda/envs/notebook/bin/python`);
the script calls itself back under it. The `.qgz` and the `.json` spec beside it
(stretch, slopes) use relative paths, so the scalemap directory travels whole.
The +1.20 slope is the whole record's; on the 15 m picks, pairs from one
season shift by about 1.6 per unit of log10 cot elev in the long bands and
more in the short ones, so a little sun is left, most of it in blue (≈ 5–10 %
of the stretch between a 15° and a 31° sun).

`roi_digitize_qgis.py` makes a QGIS project for tracing features by hand on the
clear images around one or more dates. Each date is a **set** — one group per
clear descending overpass, holding its 15 m pan band (grey, its own 2–98 %
stretch over the rift zone) and an editable `features` LineString layer with a
`note` text field in its own GeoPackage. A set is mutually exclusive in itself,
so clicking down it flips its images, and the sets are independent, so
unchecking the top one drops straight through to the epoch below — a one-click
A/B over the same ground. Each image's lines are in that image's frame — the
Crosson rift zone moves ~900 m/yr. Existing GeoPackages are never overwritten:

```bash
python roi_digitize_qgis.py Crosson 2021.0 2025.0           # two epochs in one project
python roi_digitize_qgis.py Crosson 2020-12-15 --days 60 --min-clear 0.8
```

Every set after the first also carries each earlier set's tracings forward, as
a read-only `features_from_<year>` layer per image: `rift_advect.py` advects
every vertex along the **ITS_LIVE v2 annual composites**, from the date of the
image a line was drawn on to the date of the image it is shown on. The annual
layers are calendar-year means of a sinusoidal fit, so each is placed at its
year's midpoint and interpolated linearly in time between midpoints (a step
every 1 January would kink each path) and bilinearly in space; vertices are
stepped with midpoint RK2 at 10-day steps, which here agrees with a 1-day step
to 0.11 m. Over 2021 → 2025 the Crosson ice carries a tracing ~3.8 km to the
north-west, so without this a 2021 line lands nowhere near its feature. Those
layers are derived, not hand labels, so unlike the `features` GeoPackages they
*are* rewritten every run. They mark where the traced ice has gone, not what
the rift now looks like — rifts open and lengthen as they travel, which is the
signal, and the composites are a mean annual field, so seasonal swing (~30 m/yr
amplitude here) is absent. Standalone, to see the drift it would apply:

```bash
python rift_advect.py results/crosson/digitize/2021.0/LC08_2020-11-26_p007_features.gpkg 2025-01-09
```

`roi_surface_rms.py` turns the clear pan images around 1 January of each year
asked for into **surface-variability rasters**: every descending overpass
within 61 days whose polygon the FFT test calls ≥ 90 % clear (the clearest one
if none is), as a local mean and a local RMS of B8 TOA reflectance under a
200 m Gaussian, on one 100 m grid (edges on multiples of 100 m in EPSG:3031):

```bash
python roi_surface_rms.py Crosson 2021 2022 2025
python roi_surface_rms.py Crosson 2023 --days 45 --min-clear 0.95
```

`rms = sqrt(G*I² − (G*I)²)` is the Gaussian-weighted standard deviation about
the local mean, so `rms² + mean²` gives back `G*I²`; it is computed at 15 m as a
normalised convolution and sampled bilinearly at the 100 m centres (a 200 m
Gaussian leaves 3e-9 of the power at that grid's Nyquist). Reflectance is *not*
sun-corrected, so both scale with sin(elevation) and their ratio does not.
Each GeoTIFF carries `SUN_ELEVATION` / `SUN_AZIMUTH` at the polygon's centroid
(NOAA solar calculator; it matches the MTL's scene-centre angles to 0.01°),
`SUN_AZIMUTH_GRID` (clockwise from grid +y, for hillshading), the MTL's
per-scene angles and the product ids. A third file, `_clear.tif`, is the FFT
test's cloud call on the same grid; the rms and mean are not masked by it.
When LandsatLook's STAC has lost a scene that the S3 bucket still holds (as
it has for LC09 2021-12-23 p007), the pan band is warped straight from the
bucket's keys instead, with the same options and bit-identical results.

## A Greenland glacier, where agreement stops working

`notebooks/gl_*.py` do the same job for **Umiamako** (Umiammakku Isbræ, 71.7° N
52.4° W), for any polygon in `greenland_ROI_polys.geojson`.
`notebooks/gl_water_workflow.ipynb` walks through the whole pipeline on a small
box, and [SETUP.md](SETUP.md) says how to get it running on a new machine — on
NASA MAAP, one `pip` command and one 25 MB download:

```bash
cd notebooks
MALLOC_ARENA_MAX=2 python gl_stack.py Umiamako_front 4   # inventory, then cache every overpass
python gl_classify.py Umiamako_front
python gl_movie.py Umiamako_front
```

Everything is in **EPSG:3413**, and Landsat is natively UTM 22N here, so unlike
EPSG:3031 there is no grid phase to land on and every pixel is resampled
(cubic, to keep the finest band). `gl_stack.py` caches red, green, blue and
`QA_PIXEL` per overpass, as reflectance over sin(sun elevation) at 30 m, beside
the red band's spectra. The windows are **1.92 km every 240 m**, not Crosson's
7.68 km every 480 m: the trunk is ~4 km wide between rock walls, and a 7.68 km
window would mix ice, rock and fjord in one spectrum. `Umiamako_front`, a
30 × 30 km box on the terminus, holds 1459 overpasses of which 784 are usable.

**The partner bootstrap fails here, and the reason is worth stating.** Over
Crosson the clear overpasses are the ones that agree with each other. Over
Umiamako, whole-image agreement is 0.06–0.4 between clear overpasses and ~1.0
between clear and overcast — but **0.4–0.7 between two overcast ones**.
Featureless cloud has the same flat spectrum everywhere, so overcast vouches
for overcast and the clear set fills with cloud. What does separate them is
texture *level*: the median log power of the finest band is −4.6…−4.9 clear and
−7.5…−8.4 under overcast, against a sun effect of ~0.3 across the season. A
freely fitted scene offset hides exactly that, and would hide thin cloud with
it, which mostly attenuates texture rather than replacing it.

So `gl_classify.py` anchors on the level and compares each image with its
neighbours in time:

1. **Anchors** are overpasses within `LEVEL_DROP` = 1.0 of the most textured
   overpass inside ±30 days, which also agree (≤ 0.45) with two other such
   overpasses inside ±48 days. 303 of the 784 qualify.
2. **One sun slope**, fitted to the offsets between anchor pairs: +0.65 per unit
   `log10(cot elev)` over this box.
3. **A reference per overpass** — per cell, the median of the sun-normalised
   anchor spectra within ±24 days, itself excluded, widened until two anchors
   cover the cell. Not a seasonal pool: a melt season changes the surface
   underneath the reference as snow goes and bare ice, water and crevasses
   appear.
4. **Departure** = RMS over bands of (spectrum − sun-shifted reference −
   offset), with the offset held inside ±0.25 so a veil over the whole scene
   cannot be absorbed into it.
5. **A threshold that follows the surface.** Clear overpasses depart from their
   reference by 0.04–0.11 in April, when the surface is still, and 0.2–0.26 in
   July–August. An overpass's *noise* is the median departure of the anchors
   near it in time; a cell is cloudy at 3 × that noise, held within [0.25, 0.50],
   and an anchor departing more than 2 × its own noise is demoted and the
   references rebuilt, for up to 12 rounds. The thin veil of 2023-04-11 departs
   0.26 — clear by a fixed 0.5, plainly not by its neighbours.
6. **Two kinds of cell are reported but never scored.** Windows touching the
   **fjord**, because open water and drifting icebergs agree with nothing; and
   **smooth** ones, whose clear texture level is below −6.0, like the snow
   plateau north-east of the glacier, where clear snow is as featureless as
   overcast. Here that is 5 % fjord and 1 % smooth, leaving 14701 scored cells.

The fjord comes from the velocity, not from the imagery: `gl_grimp.py` reads
the **GRIMP v5** mosaics (NSIDC-0725/0727/0731) from NSIDC's S3 bucket, where a
window over one glacier takes under a second, and the gaps in an annual mosaic
are the fjord — GRIMP has velocity on rock, so a gap means water. Those
mosaics stop with Dec 2022–Nov 2023, so later seasons fall back to
[Smith & Sutterley's ATL14/15 ice masks](https://zenodo.org/records/23198759):
pixels non-ice in any slice inside the season, less *land* — pixels non-ice in
every slice that GRIMP gave a velocity in every year it covers. Over 2019–23,
where both routes exist, they agree to within 1–3 km² of ~25. NSIDC hands out temporary S3 credentials against the
EarthData login in `~/.netrc` — or, on NASA MAAP, against the EarthData account
behind the MAAP login, through `maap-py` — cached in `~/.cache/cloudfree`. GDAL
takes credentials from the process environment, and they are not the identity
that should read (and pay for) the requester-pays Landsat bucket, so
`gl_grimp.read` puts them there only for the duration of each read.

`QA_PIXEL` is cached beside every overpass as a baseline, and the baseline does
not hold: USGS Fmask flags a clear 2020-04-01 at 15 % while giving visibly
cumulus-strewn frames 2–8 %.

`gl_movie.py` writes the result as a movie — every overpass at least 75 % clear
over the cells that can be judged, all frames on one stretch (reflectance over
sin elevation, so brightness does not follow the sun through the season), with
a grey veil over cloudy patches of **at least 10 km² after an opening**: on a
clear day the test still flags scattered cells where the surface itself changed,
on the melting trunk and in Rink Isbræ's crevasses, while cloud is broad. Each
season opens on a silent-film title card.
`results/umiamako_front/movie_2015-2026.mp4` is 212 frames over twelve seasons.

`gl_water.py` maps standing water on those frames, into regions seeded by how
often water appears. Water is `log(g/r) > 0.25` and `log(g/r) − log(b/g) > 0.12`
on TOA reflectance; the usual `NDWI_ice` is useless here, because every sky-lit
snow shadow passes it — shadow reddens evenly, as Rayleigh scattering requires,
while water turns down sharply at red. The lakes themselves are flagged
"cloudy" by the texture test, being surface change, so only the movie's broad
veil patches are excluded.

## The first method: ITS_LIVE feature-tracking coverage

The package began from a different idea, which still works, is still tested
and is still exported. Rather than look at the imagery, it asks whether
feature tracking succeeded on it.

Use it when the question is *which image pairs will track*, since that is
literally what it measures, and when a velocity product already covers the
area: it needs no imagery download at all, only a datacube read. Use the
texture test above when the question is *which ground in this one image shows
the surface* — it needs nothing but the image, and answers per patch rather
than per pair.

ITS_LIVE only reports a match where **both** source images showed real ground,
so match coverage is a proxy for clear sky. The proxy leaks: a match can lock
onto something that is not the ice surface, and those matches are what let an
obviously cloudy scene score well on coverage alone.

The fix is to ask a second question of every matched pixel — *does the offset
it implies describe a plausible surface velocity?* Real ice motion is smooth
and close to the ITS_LIVE velocity composite; a bad match is neither. Two
tests, both in metres of displacement so short- and long-interval pairs are
judged alike:

- **bias** — how far the pair's displacement sits from the composite's. Catches
  whole-field offsets: co-registration failures, or a match that tracked a
  coherently drifting cloud deck rather than the surface.
- **scatter** — the same residual after subtracting its local 5×5 average. A
  smooth field (real flow, real acceleration, a uniform mis-registration)
  leaves nothing behind; incoherent matches do. This is the part a plausible
  velocity pattern cannot fake.

A pixel counts as credible when it has a real match and passes both.

### Usage

```python
from cloudFreeImages import ROI, pair_quality, scene_clearance

roi = ROI(bbox=(-1_618_886, -296_925, -1_569_486, -241_379), crs=3031)

pq = pair_quality(roi, start="2019-09-01", end="2019-10-30", max_dt_days=96)
sc = scene_clearance(pq, min_partners=2)

sc.scenes[["platform", "date", "match_frac", "clear_frac", "credibility"]].head()
```

`match_frac` is what a coverage-only approach measures; `clear_frac` is what
survives the velocity tests; `credibility` is their ratio. A well-covered scene
with low credibility is the signature of an image whose matches are not
describing the ice surface.

### Overpasses, not granules

A scene ID names a *granule*, and one satellite pass arrives as several:
consecutive Landsat rows down a path, adjacent MGRS tiles of one Sentinel-2
datatake. The siblings show up as extra low-scoring rows on the same date, and
because `clear_frac` is a fraction of the whole ROI, a granule covering half of
it cannot score above about 0.5 however clear the sky was.

```python
from cloudFreeImages import acquisition_clearance

ac = acquisition_clearance(pq, min_partners=2, scenes=sc)
ac.acquisitions[["platform", "date", "n_scenes", "n_partners", "clear_frac"]].head()
```

This runs the same partner vote one level up rather than unioning granule
verdicts after the fact: both sides of every pair are mapped to their overpass,
all the granule pairs joining two overpasses become a single mask, and that
counts as one vote from one partner. So evidence pools across siblings — a
pixel seen through row 114 in one pair and row 113 in another has been vouched
for twice — while two granules of one *partner* pass count once, since they are
nearly the same image and cannot corroborate each other.

At `min_partners=1` both levels give identical masks. `scene_ids` is ready to
hand to `downloader.download_scenes_mosaic`, and passing `scenes=sc` adds the
`gain` over the best single granule.

### Short repeats and long intervals cover different ground

A scene is only ever judged through its pairs, and smooth, uncrevassed ice
decorrelates over a long interval — it is matched only on short repeats. So
`clear_frac` is also reported per separation band (`clear_frac_short`,
`clear_frac_long`), and the ROI-wide version is

```python
from cloudFreeImages import dt_band_coverage

dt_band_coverage(pq).table   # n_pairs, matched/credible union, credible_only
```

`credible_only` is what dropping a band would cost. Over Pine Island Glacier in
Sept–Oct 2019 the two bands reach a similar amount of the ROI (98% against 95%)
but not the same ground: 3.6% of it is credible only on short repeats against
0.9% only on long ones, and the short band's residuals are the *tighter* of the
two. Compared against the 80–96 day pairs alone the short-only share is 13%.
The pairs most likely to be filtered out on the assumption that fast ice needs a
long interval are the ones doing the work.

### Saving a result, and checking it by eye

Scoring an ROI is minutes of S3 reads; looking at the answer is the part that
gets repeated. `save_results` writes the tables, the mask stacks and the grid
to one compressed `.npz` — a few hundred kB — so anything that only needs to
*look* at an assessment opens it in a second:

```python
from cloudFreeImages import save_results, load_results

save_results("results/pig_2019.npz", acquisitions=ac, scenes=sc, roi=roi,
             start="2019-09-01", end="2019-10-30")   # plus any provenance

res = load_results("results/pig_2019.npz")
res.acquisitions.mask_for(res.acquisitions.acquisitions.index[0])
```

`cloudFreeImages.visual` then turns downloaded bands into a stretched RGBA
composite, lets you draw polygons on it with the mouse (`%matplotlib widget`),
and — the part that makes drawing worth it — reports what the algorithm claimed
inside each one:

```python
stats = polygon_stats(drawer.polygons, {"clear": mask}, ac.mask_extent)
```

Polygons save as ordinary lon/lat GeoJSON, so QGIS can draw or read them too.

## Notebooks

| notebook | what it does |
|---|---|
| `pine_island_glacier_example.ipynb` | the method end to end, and saves its result |
| `visual_check.ipynb` | mosaics the top overpasses and puts the verdict on the imagery, for marking up by hand |
| `gl_water_workflow.ipynb` | the Greenland pipeline end to end, from a polygon file to mapped standing water, written for a reader new to the repository; runs two melt seasons over a 24 km box in an hour. Its own files are in `gl_water_workflow/` |

## Data access

| source | what is read from it | where |
|---|---|---|
| USGS Landsat Collection 2 Level-1 | the imagery: red, green, blue, panchromatic and the quality band | `s3://usgs-landsat`, us-west-2, **requester pays** |
| LandsatLook STAC | which passes cover a polygon, and their sun angles | `landsatlook.usgs.gov/stac-server` |
| ITS_LIVE | velocity pairs and annual composites — the first method, and advecting hand tracings | `s3://its-live-data`, us-west-2 |
| GRIMP (NSIDC 0725/0727/0731) | Greenland ice velocity, used to tell land and ice from sea | `nsidc-cumulus-prod-protected`, us-west-2 |
| ICESat-2 ATL14/15 ice masks | land and ice for the seasons GRIMP does not reach | [Zenodo](https://zenodo.org/records/23198759) |

Run this in **us-west-2** if you can: everything above lives there, and a
Landsat band reads in about a second in region against roughly a minute out
of it.

Two notes on credentials. The Landsat bucket is requester pays, so the account
running the code is billed for the transfer — pennies at the scale used here,
and on a host inside AWS its own role is usually enough. NSIDC issues one-hour
S3 credentials against an EarthData login read from `~/.netrc`; GDAL takes
credentials from the process environment, so **a process reading velocity from
NSIDC must not also read the requester-pays Landsat bucket**, as those are two
different identities.

### What the ITS_LIVE cube chunking implies

The 3-D variables are chunked `(all_times, 10, 10)`. The cost of a read is
therefore set by the **area** requested, not by how many dates you ask for:
widening the time window is nearly free, widening the ROI is not. `pair_quality`
is built around this — it reads the ROI once, in tiles sized to a memory
budget, and scores every pair from each tile.

## Install

Conda is the practical route, because the imagery downloader needs the
`osgeo` GDAL bindings and pip cannot install those without matching system
libraries:

```bash
mamba env create -f environment.yml -p ~/.conda/envs/cloudfree
~/.conda/envs/cloudfree/bin/python -m pip install -e . --no-deps
~/.conda/envs/cloudfree/bin/python -m ipykernel install --user \
    --name cloudfree --display-name "cloudFreeImages" \
    --env PROJ_DATA ~/.conda/envs/cloudfree/share/proj \
    --env GDAL_DATA ~/.conda/envs/cloudfree/share/gdal \
    --env GDAL_DRIVER_PATH ~/.conda/envs/cloudfree/lib/gdalplugins
```

The `--env` lines matter on a JupyterHub whose server runs from another conda
environment: a kernel inherits the server's `PROJ_DATA`, and with another PROJ
version's database every reprojection fails. On NASA MAAP the stock kernel
already has GDAL and everything else, and `python -m pip install --user -e
".[download,viz]"` is all it takes; [SETUP.md](SETUP.md) has both routes.

Pip alone is enough for the core analysis, which needs no GDAL:

```bash
pip install -e '.[viz]'
```

> **On JupyterHub**, install into persistent storage (`~/.conda/envs/...`, or `pip install --user`), not the
> base environment at `/srv/conda`. That one lives on the container overlay
> and is discarded whenever the server restarts, which leaves a stale
> `cloudFreeImages.egg-info/` behind in the repo — enough for `pip show` to
> report the package as installed while importing it still fails.

## Layout

The texture cloud test, and the imagery it runs on:

| module | role |
|---|---|
| `fftspectra.py` | windowed-FFT power in octave wavelength bands, plus (`scale_map`) their anisotropy: ratio `R` and direction `az`; matches surfStats' `scale_map_fft2` to float32, without needing surfStats |
| `fftcloud.py` | the cloud test: clear references, per-scene illumination offsets, departure |
| `solar.py` | where the sun was, to the accuracy the scene metadata claims; the illumination correction is fitted against it |
| `spectral.py` | the earlier multi-band version, which judges a stack against its own clearest images |
| `cloudmask.py` | the earlier per-pixel test: local correlation against a partner image sampled where the ice has moved to |
| `downloader.py` | windowed reads of the source imagery |
| `visual.py` | RGB composites, hand-drawn polygons, and scoring them against the masks |
| `usgs_login.py` | EarthData cookies, needed only for Landsat L1 downloads |

The ITS_LIVE route:

| module | role |
|---|---|
| `roi.py` | the ROI and the ITS_LIVE 120 m grid it is sampled on |
| `catalog.py` | which datacubes and composites cover an ROI |
| `cube.py` | opening cubes; the per-pair table; windowed reads |
| `granule.py` | the same velocity read from the source granules, which is faster for a short window of dates |
| `reference.py` | reference velocity from the annual composites |
| `quality.py` | the per-pixel credibility tests |
| `scenes.py` | pair verdicts aggregated to scenes, separation bands, and overpasses |
| `export.py` | saving a finished assessment to one file, and reading it back |
| `scene_parser.py`, `crs_utils.py` | scene ID parsing, CRS helpers |

The per-site pipelines live in `notebooks/`, one family per prefix: `roi_*.py`
for a named Antarctic polygon, `gl_*.py` for a Greenland one, `rift_*.py` for
the Crosson rift labelling, and `fft_*.py` for the Pine Island work the method
was developed on.

### The previous design, and why it went

Before v0.2 the package queried STAC for ITS_LIVE granules, downloaded each
one, and scored scenes on coverage alone (`coverage.py`, `scorer.py`,
`stac_client.py`, `enrich.py`, `cli.py`, `results.py` — removed, still in git
history). Reading the datacubes directly replaces all of it, and is both
faster and less code.

One defect from that design is worth remembering: when a granule covered only
part of the bbox, `coverage.py` pasted its coverage window into the
**top-left corner** of the ROI grid rather than at its true position, so
scenes were credited with clear sky where they had never imaged. The
mismatch was routine, not rare — the old code snapped the grid to multiples
of 120 m + 60, while the real ITS_LIVE grid is phased differently. This is
the likeliest reason obviously cloudy scenes used to rank well.
