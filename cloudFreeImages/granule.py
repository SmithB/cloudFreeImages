"""Read ITS_LIVE velocity straight from the source granule NetCDFs.

Why bypass the datacube
-----------------------
A datacube chunks its 3-D variables as ``(all_times, 10, 10)``, which is
ideal for a pixel's time series and poor for a short window of dates: every
~72 kB chunk is fetched in full to use a few of its thousands of layers, and
over an ROI that is thousands of high-latency GETs.  The granules the cube
was built from are the opposite shape — one pair per file, a few MB each —
so for a window of a few hundred pairs it is far cheaper to fetch the files
themselves, concurrently, and cut the ROI out locally.

The cube still supplies the pair table (its 1-D variables are cheap), so
pair selection is unchanged; only the per-pixel read moves.

Grid and validity
-----------------
Granules are posted on the same 120 m grid as the cubes, with the same
off-integer phase (cell centres at 52.5 / 67.5 m modulo 120 over Pine
Island), so cells are copied across unchanged.  Placement uses the nearest
granule cell to each ROI cell centre, accepted within half a cell; with an
aligned grid that is an exact copy, and should a granule ever be offset by
a fraction of a cell it degrades to nearest-neighbour resampling, which is
logged.

A cell is valid exactly as in :meth:`~cloudFreeImages.cube.Cube.read_layers`:
both components present (not ``_FillValue``) and ``interp_mask != 1``.
"""

from __future__ import annotations

import io
import logging
from typing import Iterable, Mapping, Optional

import numpy as np

from .catalog import _to_s3_path
from .roi import GRID_SPACING

logger = logging.getLogger(__name__)

#: Offset, in metres, above which a granule counts as not grid-aligned.
_ALIGN_TOL_M = 1.0


def granule_s3_path(url: str) -> str:
    """Bucket-relative S3 key of a granule, from its ``granule_url``."""
    return _to_s3_path(url)


def fetch_granules(paths: Iterable[str], fs=None, batch_size: int = 32) -> dict:
    """Download granules concurrently.

    Parameters
    ----------
    paths:
        S3 keys (``bucket/key``).
    fs:
        An ``s3fs.S3FileSystem``; anonymous by default.
    batch_size:
        Concurrent requests in flight.

    Returns
    -------
    dict
        ``{path: bytes}`` for every file that downloaded.  Failures are
        logged and left out, so the caller can fall back to another source.
    """
    paths = list(paths)
    if not paths:
        return {}
    if fs is None:
        import s3fs
        fs = s3fs.S3FileSystem(anon=True)
    got = fs.cat(paths, batch_size=batch_size, on_error="return")
    if not isinstance(got, dict):          # a single path comes back bare
        got = {paths[0]: got}
    out = {}
    for p, blob in got.items():
        if isinstance(blob, Exception):
            logger.warning("Could not fetch %s: %s", p, blob)
        else:
            out[p] = blob
    return out


def _nearest_index(coords: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, float]:
    """Nearest cell of a regular coordinate vector for each target.

    Returns ``(index, max_offset)``: ``index`` is ``-1`` where the target is
    more than half a cell outside *coords*; ``max_offset`` is the largest
    distance, in metres, between a target and the cell it was given.
    """
    n = len(coords)
    if n == 0:
        return np.full(len(targets), -1), 0.0
    step = float(coords[1] - coords[0]) if n > 1 else GRID_SPACING
    k = np.rint((targets - coords[0]) / step).astype(int)
    inside = (k >= 0) & (k < n)
    kk = np.clip(k, 0, n - 1)
    off = np.abs(coords[kk] - targets)
    inside &= off <= abs(step) / 2
    return np.where(inside, k, -1), float(off[inside].max()) if inside.any() else 0.0


def _field(h5, name: str):
    """A granule variable with any leading singleton (time) axes indexed away."""
    ds = h5[name]
    lead = (0,) * (ds.ndim - 2)
    return ds, lead


def _decode(ds, raw: np.ndarray) -> np.ndarray:
    """Apply CF ``_FillValue`` / ``scale_factor`` / ``add_offset`` to *raw*."""
    out = raw.astype("float32")
    fill = ds.attrs.get("_FillValue")
    if fill is not None:
        out[raw == np.asarray(fill).item()] = np.nan
    scale = ds.attrs.get("scale_factor")
    offset = ds.attrs.get("add_offset")
    if scale is not None:
        out *= np.float32(np.asarray(scale).item())
    if offset is not None:
        out += np.float32(np.asarray(offset).item())
    return out


def granule_epsg(h5) -> Optional[int]:
    """EPSG code of an open granule's grid, or ``None`` if not recorded."""
    if "mapping" not in h5:
        return None
    code = h5["mapping"].attrs.get("spatial_epsg")
    return int(np.asarray(code).item()) if code is not None else None


def read_granule(blob, x: np.ndarray, y: np.ndarray, epsg: Optional[int] = None) -> Optional[dict]:
    """Sample one granule's velocity at the cell centres ``x`` × ``y``.

    Only the rows and columns covering the target grid are decoded, so a
    small ROI costs a few HDF5 chunks rather than the whole file.

    Parameters
    ----------
    blob:
        The granule file: bytes, or anything ``h5py.File`` accepts.
    x, y:
        Target cell centres (``x`` ascending, ``y`` descending).
    epsg:
        CRS the targets are in.  A granule on another projection returns
        ``None`` rather than being silently misplaced.

    Returns
    -------
    dict or None
        ``vx``, ``vy`` (float32, NaN where not valid) and ``valid`` (bool),
        each ``(len(y), len(x))`` — the same meaning as
        :meth:`Cube.read_layers <cloudFreeImages.cube.Cube.read_layers>`.
    """
    import h5py

    if isinstance(blob, (bytes, bytearray, memoryview)):
        blob = io.BytesIO(blob)
    shape = (len(y), len(x))
    with h5py.File(blob, "r") as h5:
        code = granule_epsg(h5)
        if epsg is not None and code is not None and code != int(epsg):
            logger.debug("Granule is EPSG:%d, targets EPSG:%s", code, epsg)
            return None

        ix, offx = _nearest_index(h5["x"][:], np.asarray(x, dtype=float))
        iy, offy = _nearest_index(h5["y"][:], np.asarray(y, dtype=float))
        if max(offx, offy) > _ALIGN_TOL_M:
            logger.info("Granule grid offset %.1f m from the ROI grid; "
                        "resampling to nearest cell", max(offx, offy))

        vx = np.full(shape, np.nan, dtype="float32")
        vy = np.full(shape, np.nan, dtype="float32")
        valid = np.zeros(shape, dtype=bool)
        cols = np.flatnonzero(ix >= 0)
        rows = np.flatnonzero(iy >= 0)
        if len(cols) == 0 or len(rows) == 0:
            return {"vx": vx, "vy": vy, "valid": valid}

        c0, c1 = int(ix[cols].min()), int(ix[cols].max()) + 1
        r0, r1 = int(iy[rows].min()), int(iy[rows].max()) + 1
        take = np.ix_(iy[rows] - r0, ix[cols] - c0)

        def slab(name):
            ds, lead = _field(h5, name)
            return ds, ds[lead + (slice(r0, r1), slice(c0, c1))][take]

        dsx, rx = slab("vx")
        dsy, ry = slab("vy")
        gx, gy = _decode(dsx, rx), _decode(dsy, ry)
        ok = np.isfinite(gx) & np.isfinite(gy)
        if "interp_mask" in h5:
            # Compared raw: the flag's _FillValue (0) is also "measured".
            ok &= slab("interp_mask")[1] != 1

    place = np.ix_(rows, cols)
    vx[place] = np.where(ok, gx, np.nan)
    vy[place] = np.where(ok, gy, np.nan)
    valid[place] = ok
    return {"vx": vx, "vy": vy, "valid": valid}


def read_granules(
    blobs: Mapping[str, bytes],
    paths: Iterable[str],
    x: np.ndarray,
    y: np.ndarray,
    epsg: Optional[int] = None,
) -> tuple[dict, list[int]]:
    """Stack :func:`read_granule` over *paths*, in order.

    Returns ``(data, missing)``: ``data`` holds ``(n, ny, nx)`` arrays and
    ``missing`` the positions whose granule was not fetched, could not be
    decoded, or is on another projection — left all-invalid in ``data``.
    """
    paths = list(paths)
    shape = (len(paths), len(y), len(x))
    vx = np.full(shape, np.nan, dtype="float32")
    vy = np.full(shape, np.nan, dtype="float32")
    valid = np.zeros(shape, dtype=bool)
    missing = []
    for k, p in enumerate(paths):
        blob = blobs.get(p)
        got = None
        if blob is not None:
            try:
                got = read_granule(blob, x, y, epsg)
            except (OSError, KeyError, ValueError) as err:
                logger.warning("Could not decode %s: %s", p, err)
        if got is None:
            missing.append(k)
            continue
        vx[k], vy[k], valid[k] = got["vx"], got["vy"], got["valid"]
    return {"vx": vx, "vy": vy, "valid": valid}, missing
