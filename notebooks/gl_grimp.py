"""GRIMP (MEaSUREs Greenland ice velocity, v5) mosaics read straight from NSIDC's S3 bucket.

The monthly (NSIDC-0731), quarterly (NSIDC-0727) and annual (NSIDC-0725)
mosaics are tiled 200 m GeoTIFFs in EPSG:3413 in ``nsidc-cumulus-prod-protected``
(us-west-2, the hub's region); a window over one glacier reads in under a
second.  Reading needs temporary S3 credentials, which EarthData hands out
against the login in ~/.netrc -- or, on NASA MAAP, against the EarthData account
behind the MAAP login, through maap-py, with no ~/.netrc at all -- and
which last an hour; they are cached in ~/.cache/cloudfree (outside the repo)
and renewed when stale.  They are handed to GDAL only for the duration of each
read (:func:`credentials_env`), so the same process goes on reading the
requester-pays Landsat bucket as the hub's own role.

    import gl_grimp
    g = gl_grimp.granules("monthly", "2020-03-01", "2020-10-01")      # one row per mosaic
    vx, T = gl_grimp.read(g.vx.iloc[0], bbox)                         # its 200 m window over bbox
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

SHORT_NAMES = {"monthly": "NSIDC-0731", "quarterly": "NSIDC-0727", "annual": "NSIDC-0725"}
VERSION = "5"
CREDS_URL = "https://data.nsidc.earthdatacloud.nasa.gov/s3credentials"
CREDS_FILE = Path.home() / ".cache" / "cloudfree" / "nsidc_s3_creds.json"   # outside the repo
VARS = ("vx", "vy", "vv", "ex", "ey", "dT")


def _from_netrc() -> dict:
    """NSIDC's credential endpoint, answered by the EarthData login in ~/.netrc."""
    import requests
    r = requests.get(CREDS_URL, timeout=60)          # EarthData redirects; ~/.netrc answers it
    r.raise_for_status()
    return r.json()                                  # a login page instead of JSON: no usable ~/.netrc


def _from_maap() -> dict:
    """The same credentials through NASA MAAP's own API, for a MAAP account linked to EarthData."""
    from maap.maap import MAAP
    return MAAP().aws.earthdata_s3_credentials(CREDS_URL)


def _credentials() -> dict:
    """Temporary NSIDC S3 credentials, renewed when less than 5 min remain."""
    if CREDS_FILE.exists():
        c = json.loads(CREDS_FILE.read_text())
        if pd.Timestamp(c["expiration"]) - pd.Timestamp.now("UTC") > pd.Timedelta("5min"):
            return c
    errors = []
    for how, get in (("~/.netrc", _from_netrc), ("maap-py", _from_maap)):
        try:
            c = get()
            break
        except Exception as exc:
            errors.append(f"{how}: {type(exc).__name__}: {exc}"[:200])
    else:
        raise RuntimeError(
            "no NSIDC S3 credentials.  Put an EarthData login in ~/.netrc "
            "(machine urs.earthdata.nasa.gov login USER password PASS), or run on NASA MAAP, "
            "which gets them for the EarthData account behind the MAAP login.  Tried:\n  "
            + "\n  ".join(errors))
    c = {k: c[k] for k in ("accessKeyId", "secretAccessKey", "sessionToken", "expiration")}
    CREDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CREDS_FILE.write_text(json.dumps(c))
    CREDS_FILE.chmod(0o600)
    return c


@contextmanager
def credentials_env():
    """NSIDC's S3 credentials in this process's environment for the duration of a ``with`` block.

    Scoped, not left behind: GDAL tries explicit keys before the hub's own role, so keys left
    in the environment would be used for every later S3 read in the process, including the
    requester-pays Landsat bucket, which should be read -- and billed -- as the hub's role.
    (``rasterio.Env`` will not take AWS keys without boto3, hence this.)
    """
    c = _credentials()
    new = dict(AWS_ACCESS_KEY_ID=c["accessKeyId"], AWS_SECRET_ACCESS_KEY=c["secretAccessKey"],
               AWS_SESSION_TOKEN=c["sessionToken"], AWS_REGION="us-west-2",
               GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
    old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def use_credentials() -> None:
    """Put NSIDC's S3 credentials in this process's environment, where GDAL reads them.

    Kept for scripts that open GRIMP with something other than rasterio; :func:`read` uses
    :func:`credentials_env`, which does not leave them behind.
    """
    c = _credentials()
    os.environ.update(AWS_ACCESS_KEY_ID=c["accessKeyId"], AWS_SECRET_ACCESS_KEY=c["secretAccessKey"],
                      AWS_SESSION_TOKEN=c["sessionToken"], AWS_REGION="us-west-2",
                      GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")


def granules(kind: str, start: str, end: str) -> pd.DataFrame:
    """Mosaics of *kind* overlapping [start, end): t0, t1 and an S3 path per variable."""
    import requests
    url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    q = dict(short_name=SHORT_NAMES[kind], version=VERSION, page_size=200,
             temporal=f"{pd.Timestamp(start):%Y-%m-%dT%H:%M:%SZ},{pd.Timestamp(end):%Y-%m-%dT%H:%M:%SZ}")
    rows = []
    for e in requests.get(url, params=q, timeout=60).json()["feed"]["entry"]:
        if not e["title"].endswith("_velocity_v05.0"):
            continue                                  # the _LS / _SAR shapefile granules
        row = dict(title=e["title"], t0=pd.Timestamp(e["time_start"]), t1=pd.Timestamp(e["time_end"]))
        for ln in e["links"]:
            h = ln["href"]
            for v in VARS:
                if h.startswith("https://") and h.endswith(f"_{v}_v05.0.tif"):
                    row[v] = "/vsis3/" + h.split(".earthdatacloud.nasa.gov/", 1)[1]
        rows.append(row)
    if not rows:                                      # e.g. a year the product does not reach yet
        return pd.DataFrame(columns=["title", "t0", "t1", *VARS])
    return pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)


def read(path: str, bbox, pad: float = 2000.0):
    """``(array, transform)``: the mosaic's 200 m window over *bbox* (EPSG:3413), NaN = no data."""
    import rasterio
    from rasterio.windows import from_bounds
    x0, y0, x1, y1 = bbox
    for attempt in range(3):
        try:
            with credentials_env(), rasterio.open(path) as ds:
                w = from_bounds(x0 - pad, y0 - pad, x1 + pad, y1 + pad, ds.transform).round_offsets().round_lengths()
                a = ds.read(1, window=w, boundless=True, fill_value=ds.nodata).astype("float32")
                a[a == ds.nodata] = np.nan
                return a, ds.window_transform(w)
        except rasterio.errors.RasterioIOError:
            if attempt == 2:
                raise
            time.sleep(5)


def to_grid(a, transform, dst_transform, dst_shape, resampling="bilinear"):
    """Warp a GRIMP window onto another EPSG:3413 grid."""
    from rasterio.warp import Resampling, reproject
    out = np.full(dst_shape, np.nan, "float32")
    reproject(a, out, src_transform=transform, src_crs="EPSG:3413", src_nodata=np.nan,
              dst_transform=dst_transform, dst_crs="EPSG:3413", dst_nodata=np.nan,
              resampling=getattr(Resampling, resampling))
    return out
