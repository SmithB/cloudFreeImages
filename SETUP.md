# Setting up to run the Greenland water workflow

These are the steps for running `notebooks/gl_water_workflow.ipynb` — and the `gl_*.py`
scripts behind it — on a fresh machine. They were tested end to end on a NASA MAAP workspace
(image `pangeo:v6.1.0`, Python 3.13) on 2026-12-17.

## On NASA MAAP: about five minutes

### 1. Get the code

Clone into your home directory, which is kept when the workspace restarts and is backed up
daily. Do not clone into one of the `~/my-*-bucket` folders (see *Storage and sharing* below).

```bash
cd ~
git clone https://github.com/SmithB/cloudFreeImages.git
cd cloudFreeImages
```

### 2. Install the package: one command, about ten seconds

```bash
python -m pip install --user -e ".[download,viz]"
```

MAAP's stock `notebook` environment already carries GDAL with its Python bindings, rasterio,
pystac-client, shapely and the rest, so this installs only two things: this package (as an
editable install, so `git pull` updates it) and `imageio-ffmpeg`, which `gl_movie.py` uses for
its `.mp4`s.

`--user` is what makes it last. Without it pip writes into `/srv/conda`, which is part of the
container and is wiped whenever the workspace restarts; with it the install goes to
`~/.local/lib/python3.13/`, in your home directory. If a MAAP image update ever changes the
Python version, run the same command again.

### 3. Download the ice mask: 25 MB, once

```bash
wget -P notebooks/downloads/zenodo_23198759 \
    https://zenodo.org/records/23198759/files/GreenlandIceMask_2018.1_2026.5_100m_v5.tif
```

Section 4 of the notebook masks the sea using gaps in the GRIMP velocity mosaics, and those end
with December 2022 – November 2023. For later seasons (2024 in the notebook as configured) it
uses the ATL14/15 ice masks from [Zenodo record 23198759](https://zenodo.org/records/23198759)
instead. The `downloads/` folder is git-ignored.

Use `wget`. MAAP's image has no `curl`, and from a MAAP workspace Zenodo answered Python's
`requests` with `403 Forbidden — unusual traffic from your network`, while `wget` downloaded the
file without trouble.

### 4. Credentials: usually nothing to do

| data | where it comes from | what it needs on MAAP |
|---|---|---|
| Landsat 8/9 bands and browse images | `s3://usgs-landsat`, requester pays, us-west-2 | nothing: the workspace's own AWS role reads it. The transfer is billed to MAAP's AWS account, not to you |
| Landsat catalogue | `landsatlook.usgs.gov/stac-server` | nothing |
| GRIMP velocity mosaics (the sea mask) | NSIDC's protected S3 bucket | temporary S3 credentials from NSIDC, which the code gets either from an EarthData login in `~/.netrc` or, if that is missing or fails, through MAAP's own API (`maap.aws.earthdata_s3_credentials`) using the EarthData account behind your MAAP login. Both routes worked here |
| GRIMP search | NASA CMR | nothing |
| the ice mask | Zenodo, step 3 | nothing |

If NSIDC refuses both routes with a 401, the EarthData account has probably never authorized
NSIDC's cloud data: open <https://data.nsidc.earthdatacloud.nasa.gov/s3credentials> once in a
browser, log in, and accept what it asks, then try again. The credentials last an hour and are
cached in `~/.cache/cloudfree/`.

### 5. Run it

Open `notebooks/gl_water_workflow.ipynb` in JupyterLab, choose the **Python 3 (ipykernel)**
kernel, and run all cells. A cell in section 1 checks steps 2–4 in about ten seconds and says
exactly what is missing, so nothing fails half an hour into the download.

From a fresh clone on MAAP the whole notebook took **8½ minutes**, almost all of it downloading
114 passes at about 4 seconds each, and left **430 MB** in `notebooks/results/umiamako_demo/`.
Run again, with those files in place, it takes half a minute. Its results matched the ones
the notebook was first written with: the same 89 reference images, the same demotions and the
same 57 usable images. The download triage rejected 65 passes rather than 68 (three extra
downloads, no verdict changed), and the water results moved slightly — region A's footprint
1.8 km² rather than 1.6, its peak 0.105 km² rather than 0.103.

The full 2015–2026 record (section 8 of the notebook) downloads for about a day. Run those
scripts from a JupyterLab terminal under `nohup`, so that closing the browser does not stop
them (there is no `tmux` or `screen` on the image):

```bash
cd ~/cloudFreeImages/notebooks
mkdir -p results/umiamako_front
MALLOC_ARENA_MAX=2 nohup python gl_stack.py Umiamako_front 4 > results/umiamako_front/stack.log 2>&1 &
tail -f results/umiamako_front/stack.log        # Ctrl-C stops the tail, not the run
```

## A dedicated conda environment instead

Use this off MAAP, or on MAAP if an image update ever breaks the stock environment. It takes
about a minute to build and 2.9 GB of disk.

```bash
mamba env create -f environment.yml -p ~/.conda/envs/cloudfree
~/.conda/envs/cloudfree/bin/python -m pip install -e . --no-deps
~/.conda/envs/cloudfree/bin/python -m ipykernel install --user --name cloudfree \
    --display-name cloudFreeImages \
    --env PROJ_DATA ~/.conda/envs/cloudfree/share/proj \
    --env GDAL_DATA ~/.conda/envs/cloudfree/share/gdal \
    --env GDAL_DRIVER_PATH ~/.conda/envs/cloudfree/lib/gdalplugins
```

Two things here are not optional on MAAP:

- **`-p ~/.conda/envs/cloudfree`, not `-n cloudfree`.** `/srv/conda/envs` is writable and comes
  first in conda's list of places to put environments, so `-n` builds the environment inside
  the container, where the next restart deletes it.
- **The three `--env` lines.** A kernel inherits the environment variables of the Jupyter server
  that starts it, and MAAP's server points `PROJ_DATA`, `GDAL_DATA` and `GDAL_DRIVER_PATH` at
  the stock environment's files. A kernel from another environment then reads another PROJ
  version's database: pyproj warns `unable to set PROJ database path` and every reprojection
  fails (29 of the unit tests, here). The `--env` lines point the kernel at its own.

Then choose the **cloudFreeImages** kernel in the notebook.

Off MAAP, the requester-pays Landsat reads need AWS credentials of your own (`AWS_PROFILE`, or
keys in the environment), are billed to your account, and are fast only from AWS region
us-west-2: a band that takes about a second there takes about a minute across the internet.

## Storage, links and sharing on MAAP

**Results live in your home directory.** Everything the notebook writes goes under
`notebooks/results/<area>/`, on the home directory's network disk.

**The `~/my-*-bucket` folders cannot hold the cache, though files can be copied there.** They are
S3 buckets mounted with `mountpoint-s3`, which writes new files from start to end and nothing
else: `numpy.savez_compressed` goes back to write the zip index and fails with
`OSError: [Errno 22] Invalid argument`, and the cache's write-then-rename cannot work either. So
do not point `results/` — or a symbolic link inside it — at a bucket for writing. Copying a
finished file there with `cp` (or `aws s3 cp`) works, and reading it back, through a symbolic
link too, works.

**Handing results to another MAAP user** is a copy into your public bucket:

| you write to | they read, read-only, from | S3 path |
|---|---|---|
| `~/my-public-bucket/` | `~/shared-buckets/<your MAAP username>/` | `s3://maap-ops-workspace/shared/<your username>/` |
| `~/my-private-bucket/` | nobody else | `s3://maap-ops-workspace/private/<your username>/` |

"Public" here means every MAAP user, not the internet. A collaborator can use your downloaded
imagery without downloading it again by linking to it — this is the slow step, about a day for
the full record:

```bash
# you, once the cache is complete
mkdir -p ~/my-public-bucket/cloudFreeImages/umiamako_front
cp -r notebooks/results/umiamako_front/cache ~/my-public-bucket/cloudFreeImages/umiamako_front/

# them, from their clone's notebooks/ folder, before running anything
mkdir -p results/umiamako_front
ln -s ~/shared-buckets/<your username>/cloudFreeImages/umiamako_front/cache results/umiamako_front/cache
```

`results/umiamako_front/inventory.csv` is in git, so with the cache linked, the download step
finds every pass already there and goes straight on. The link is read-only: a pass that is
missing from it will print `FAILED` instead of being downloaded.

**For someone outside MAAP**, the code is on GitHub (the repository is public). For a file, MAAP
can make a temporary link: in JupyterLab, *Command Palette → User → Get Presigned S3 Url* for a
file in one of the buckets; the link expires after 12 hours. Single files can also be
downloaded from the JupyterLab file browser (right-click → *Download*), and the MAAP docs
describe SSH access for copying larger amounts.

## Known gaps

- Two unit tests fail in MAAP's stock environment, neither in code the Greenland workflow uses:
  `tests/test_cloudmask.py::test_clear_and_cloudy_regions_are_separated` (also in the conda
  environment) and `tests/test_export.py::test_tables_survive_intact` (a pandas dtype
  difference). They failed before the changes that added this file.
- `pytest` is not in the stock environment: `python -m pip install --user pytest pytest-mock`.
