"""Save a finished assessment to one file, and read it back.

Scoring an ROI is the expensive half of this package — minutes of S3 reads —
while looking at the answer is cheap and gets repeated.  Everything needed
to *look* at a result is small: a table of a few dozen rows and a stack of
boolean masks on the decimated grid, a couple of megabytes compressed.  So
it is worth writing that out once and opening it from anywhere afterwards,
which is what a second notebook doing visual checks needs.

The file is a single compressed ``.npz``: masks and grid vectors as arrays,
the tables as JSON in pandas' ``orient="table"`` form, which keeps dtypes,
the tz-aware dates and the list-valued ``scene_ids`` column intact.

::

    save_results("results/pig_2019.npz", acquisitions=ac, scenes=sc, roi=roi,
                 start="2019-09-01", end="2019-10-30")

    res = load_results("results/pig_2019.npz")
    res.acquisitions.acquisitions.head()
    res.acquisitions.mask_for(key)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .roi import ROI, ROIGrid
from .scenes import AcquisitionClearance, SceneClearance

logger = logging.getLogger(__name__)

#: Bumped when the layout below changes incompatibly.
SCHEMA = 1


@dataclass
class Results:
    """What :func:`load_results` gives back.

    Attributes
    ----------
    acquisitions, scenes:
        The objects that were saved, or ``None`` if they were not.  Fully
        usable — ``mask_for``, ``mask_extent`` and the band masks all work.
    roi:
        The region they were computed over, if it was saved.
    meta:
        Whatever keyword arguments were passed to :func:`save_results`,
        plus ``saved_at`` and ``schema``.
    """

    acquisitions: Optional[AcquisitionClearance] = None
    scenes: Optional[SceneClearance] = None
    roi: Optional[ROI] = None
    meta: dict[str, Any] = field(default_factory=dict)


def _crs_out(crs) -> str:
    return str(crs)


def _crs_in(text: str):
    """EPSG codes round-trip as ints so they compare equal to the original."""
    try:
        return int(text)
    except ValueError:
        return text


def _table_out(df: pd.DataFrame) -> str:
    # The JSON table schema carries dtypes, but only to its own resolution —
    # a datetime64[us] column comes back as [ns].  Record the dtypes verbatim
    # so the reader can restore them and the frames compare equal.
    return json.dumps({
        "table": df.to_json(orient="table"),
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
    })


def _table_in(text: str) -> pd.DataFrame:
    blob = json.loads(text)
    df = pd.read_json(StringIO(blob["table"]), orient="table")
    for col, dtype in blob.get("dtypes", {}).items():
        if col not in df.columns:
            continue
        if dtype == "object":
            # JSON nulls read back as NaN, and `float('nan')` is truthy —
            # `row.path_row or row.tile` would then print "nan" rather than
            # falling through.  Put the Nones back.
            df[col] = df[col].where(pd.notna(df[col]), None)
        elif str(df[col].dtype) != dtype:
            try:
                df[col] = df[col].astype(dtype)
            except (TypeError, ValueError):       # pragma: no cover
                logger.debug("Left %s as %s, wanted %s", col, df[col].dtype, dtype)
    return df


def save_results(
    path: str | Path,
    *,
    acquisitions: Optional[AcquisitionClearance] = None,
    scenes: Optional[SceneClearance] = None,
    roi: Optional[ROI] = None,
    **meta: Any,
) -> Path:
    """Write an assessment to *path* as a single compressed ``.npz``.

    Parameters
    ----------
    acquisitions, scenes:
        Either or both of the objects to save.  Their grids must match if
        both are given, since one grid is stored.
    roi:
        The region scored, kept so the reader can re-derive the bbox for a
        download without hard-coding it again.
    **meta:
        Free-form provenance — the window, ``max_dt_days``, whatever you
        will want to read off the file in six months.  Must be
        JSON-serialisable.

    Returns
    -------
    Path
        The file written.  A ``.npz`` suffix is added if missing.
    """
    if acquisitions is None and scenes is None:
        raise ValueError("nothing to save: pass acquisitions, scenes, or both")

    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    grid = (acquisitions or scenes).grid
    stride = (acquisitions or scenes).stride
    if acquisitions is not None and scenes is not None:
        if (acquisitions.stride != scenes.stride
                or not np.array_equal(acquisitions.grid.x, scenes.grid.x)
                or not np.array_equal(acquisitions.grid.y, scenes.grid.y)):
            raise ValueError("acquisitions and scenes are on different grids")

    out: dict[str, Any] = {
        "schema": np.array(SCHEMA),
        "grid_x": grid.x,
        "grid_y": grid.y,
        "grid_crs": np.array(_crs_out(grid.crs)),
        "stride": np.array(stride),
        "meta": np.array(json.dumps({
            **meta,
            "schema": SCHEMA,
            "saved_at": pd.Timestamp.now("UTC").isoformat(),
        })),
    }

    if roi is not None:
        out["roi_bbox"] = np.asarray(roi.bbox, dtype="float64")
        out["roi_crs"] = np.array(_crs_out(roi.crs))

    for kind, obj, table in (("acq", acquisitions,
                              getattr(acquisitions, "acquisitions", None)),
                             ("scene", scenes,
                              getattr(scenes, "scenes", None))):
        if obj is None:
            continue
        out[f"{kind}_table"] = np.array(_table_out(table))
        out[f"{kind}_masks"] = obj.masks
        out[f"{kind}_min_partners"] = np.array(obj.min_partners)
        names = list(obj.band_masks)
        out[f"{kind}_bands"] = np.array(json.dumps(names))
        for i, name in enumerate(names):
            out[f"{kind}_band_{i}"] = obj.band_masks[name]

    if scenes is not None:
        out["scene_matched_masks"] = scenes.matched_masks

    np.savez_compressed(path, **out)
    logger.info("Wrote %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


def load_results(path: str | Path) -> Results:
    """Read back a file written by :func:`save_results`."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        schema = int(z["schema"])
        if schema != SCHEMA:
            raise ValueError(
                f"{path} was written with schema {schema}, this is {SCHEMA}")

        grid = ROIGrid(x=z["grid_x"], y=z["grid_y"],
                       crs=_crs_in(str(z["grid_crs"])))
        stride = int(z["stride"])
        meta = json.loads(str(z["meta"]))

        roi = None
        if "roi_bbox" in z:
            roi = ROI(bbox=tuple(float(v) for v in z["roi_bbox"]),
                      crs=_crs_in(str(z["roi_crs"])))

        def bands_of(kind: str) -> dict[str, np.ndarray]:
            names = json.loads(str(z[f"{kind}_bands"]))
            return {n: z[f"{kind}_band_{i}"] for i, n in enumerate(names)}

        acquisitions = scenes = None
        if "acq_table" in z:
            acquisitions = AcquisitionClearance(
                acquisitions=_table_in(str(z["acq_table"])),
                masks=z["acq_masks"], band_masks=bands_of("acq"),
                grid=grid, stride=stride,
                min_partners=int(z["acq_min_partners"]))
        if "scene_table" in z:
            scenes = SceneClearance(
                scenes=_table_in(str(z["scene_table"])),
                masks=z["scene_masks"],
                matched_masks=z["scene_matched_masks"],
                band_masks=bands_of("scene"), grid=grid, stride=stride,
                min_partners=int(z["scene_min_partners"]))

    held = []
    if acquisitions is not None:
        held.append(f"{len(acquisitions.acquisitions)} acquisitions")
    if scenes is not None:
        held.append(f"{len(scenes.scenes)} scenes")
    logger.info("Read %s: %s", path, ", ".join(held))
    return Results(acquisitions=acquisitions, scenes=scenes, roi=roi, meta=meta)
