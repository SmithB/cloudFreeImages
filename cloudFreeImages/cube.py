"""Read ITS_LIVE datacubes: pair metadata, and windows of the velocity grids.

A datacube stores every image pair that overlaps its 100 km tile, stacked
along ``mid_date``.  Its one-dimensional variables (acquisition dates,
satellites, time separation, error estimates, source granule URL) describe
the pairs and are cheap to read in full; the three-dimensional variables
(``vx``, ``vy``, ``interp_mask``) hold the per-pixel feature-tracking result
and are read a window at a time.

Chunking note
-------------
The 3-D variables are chunked as ``(all_times, 10, 10)``, so the cost of a
read is set by the *area* requested, not by how many pairs are asked for:
reading one date over an ROI costs the same as reading every date.  The
readers here therefore take a whole list of layer indices at once, and the
pipeline is built to make a single pass over the ROI.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .catalog import CubeRef
from .roi import ROIGrid
from .scene_parser import OPTICAL_PLATFORMS, parse_scene_id

logger = logging.getLogger(__name__)

#: ITS_LIVE ``satellite_img*`` codes for cloud-sensitive (optical) sensors.
OPTICAL_SATELLITE_CODES = frozenset({"4", "5", "7", "8", "9", "2A", "2B"})

#: Trailing part of an ITS_LIVE granule name, after the second scene ID.
_GRANULE_SUFFIX = re.compile(r"_G\d{4}V\d{2}_P\d{3}\.nc$", re.IGNORECASE)

#: 1-D datacube variables describing each pair.
_META_VARS = (
    "acquisition_date_img1", "acquisition_date_img2",
    "satellite_img1", "satellite_img2",
    "date_dt", "vx_error", "vy_error", "roi_valid_percentage",
    "granule_url",
)

#: 3-D datacube variables needed to judge a match.
_DATA_VARS = ("vx", "vy", "interp_mask")


def split_granule(granule: str) -> tuple[Optional[str], Optional[str]]:
    """Split an ITS_LIVE granule name into its two source scene IDs.

    ``'LC08_..._T2_X_LC09_..._T2_G0120V02_P046.nc'`` →
    ``('LC08_..._T2', 'LC09_..._T2')``.  Returns ``(None, None)`` when the
    name does not follow the convention.
    """
    name = _GRANULE_SUFFIX.sub("", granule)
    parts = name.split("_X_")
    if len(parts) != 2:
        return None, None
    return parts[0], parts[1]


def _open_zarr(path: str):
    import s3fs
    import xarray as xr

    fs = s3fs.S3FileSystem(anon=True)
    return xr.open_zarr(s3fs.S3Map(path, s3=fs), consolidated=True, chunks={})


@dataclass
class Cube:
    """An open ITS_LIVE datacube, with its pair table."""

    ref: CubeRef
    ds: "object"                 # xarray.Dataset, lazily chunked
    pairs: pd.DataFrame
    """One row per image pair; ``layer`` indexes ``mid_date`` in the cube."""

    # ------------------------------------------------------------------ #
    # Construction                                                        #
    # ------------------------------------------------------------------ #

    @classmethod
    def open(cls, ref: CubeRef) -> "Cube":
        ds = _open_zarr(ref.zarr_path)
        logger.debug("Opened %s (%d pairs)", ref.name, ds.sizes["mid_date"])
        return cls(ref=ref, ds=ds, pairs=_pair_table(ds))

    # ------------------------------------------------------------------ #
    # Reading                                                             #
    # ------------------------------------------------------------------ #

    def window(self, grid: ROIGrid):
        """Where this cube meets *grid*: ``(x_slice, y_slice, col0, row0)``."""
        return grid.locate(self.ds.x.values, self.ds.y.values)

    def read_layers(self, layers: Iterable[int], xs: slice, ys: slice) -> dict:
        """Read ``vx``, ``vy`` and ``interp_mask`` for *layers* over a window.

        Returns a dict of ``(n_layers, ny, nx)`` arrays plus ``valid``, the
        boolean mask of pixels carrying a real (non-interpolated) match.
        """
        layers = np.asarray(list(layers), dtype=int)
        sub = self.ds[list(_DATA_VARS)].isel(mid_date=layers, y=ys, x=xs).load()
        vx = sub["vx"].values
        vy = sub["vy"].values
        interp = sub["interp_mask"].values
        del sub
        valid = np.isfinite(vx) & np.isfinite(vy) & (interp != 1)
        return {"vx": vx, "vy": vy, "valid": valid}


def _pair_table(ds) -> pd.DataFrame:
    """Build the per-pair table from a cube's 1-D variables."""
    meta = ds[list(_META_VARS)].load()

    urls = meta["granule_url"].values.astype(str)
    granules = [u.rsplit("/", 1)[-1] for u in urls]
    scene_1, scene_2 = zip(*(split_granule(g) for g in granules)) if granules else ((), ())

    sat_1 = meta["satellite_img1"].values.astype(str)
    sat_2 = meta["satellite_img2"].values.astype(str)

    df = pd.DataFrame({
        "granule": granules,
        "granule_url": urls,
        "layer": np.arange(len(granules)),
        "scene_1": scene_1,
        "scene_2": scene_2,
        "date_1": pd.to_datetime(meta["acquisition_date_img1"].values),
        "date_2": pd.to_datetime(meta["acquisition_date_img2"].values),
        "mid_date": pd.to_datetime(meta["mid_date"].values),
        "date_dt": meta["date_dt"].values.astype("float64"),
        "sat_1": sat_1,
        "sat_2": sat_2,
        "vx_error": meta["vx_error"].values.astype("float64"),
        "vy_error": meta["vy_error"].values.astype("float64"),
        "roi_valid_percentage": meta["roi_valid_percentage"].values.astype("float64"),
    })
    df["optical"] = np.isin(sat_1, list(OPTICAL_SATELLITE_CODES)) & \
        np.isin(sat_2, list(OPTICAL_SATELLITE_CODES))
    df["platform_1"] = [_platform(s) for s in df["scene_1"]]
    df["platform_2"] = [_platform(s) for s in df["scene_2"]]
    return df


def _platform(scene_id: Optional[str]) -> Optional[str]:
    if not scene_id:
        return None
    parsed = parse_scene_id(scene_id)
    return parsed.platform if parsed is not None else scene_id.split("_")[0]


def select_pairs(
    pairs: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
    optical_only: bool = True,
    max_dt_days: Optional[float] = None,
    min_dt_days: Optional[float] = None,
    platforms: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Filter a pair table.

    A pair is kept when *either* source image was acquired inside
    ``[start, end]`` — the question being asked is about the individual
    images, not the pair's midpoint.
    """
    keep = pd.Series(True, index=pairs.index)

    if optical_only:
        keep &= pairs["optical"]
    if start is not None or end is not None:
        t0 = pd.Timestamp(start) if start is not None else pd.Timestamp.min
        t1 = pd.Timestamp(end) if end is not None else pd.Timestamp.max
        keep &= pairs["date_1"].between(t0, t1) | pairs["date_2"].between(t0, t1)
    if max_dt_days is not None:
        keep &= pairs["date_dt"] <= max_dt_days
    if min_dt_days is not None:
        keep &= pairs["date_dt"] >= min_dt_days
    if platforms is not None:
        wanted = set(platforms)
        keep &= pairs["platform_1"].isin(wanted) & pairs["platform_2"].isin(wanted)

    return pairs[keep]
