"""Find the ITS_LIVE datacubes and velocity composites covering an ROI.

ITS_LIVE tiles the ice sheets into 100 km datacubes, each a Zarr store on
S3 holding every image pair that overlaps the tile, and each paired with an
annual velocity composite on the same grid.  The published catalog lists
every tile's footprint in its own projected CRS, so tiles can be selected by
exact overlap rather than through a distorted lon/lat envelope.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

from .crs_utils import CRSInput, transform_bbox
from .roi import ROI

logger = logging.getLogger(__name__)

#: Published catalog of ITS_LIVE v2 datacubes.
CATALOG_S3 = "its-live-data/datacubes/catalog_v02.json"

_S3_PREFIX = "https://its-live-data.s3.amazonaws.com/"


def _to_s3_path(url: str) -> str:
    """Rewrite a public https ITS_LIVE URL as a bucket-relative S3 key."""
    if url.startswith(_S3_PREFIX):
        return "its-live-data/" + url[len(_S3_PREFIX):]
    if url.startswith("s3://"):
        return url[len("s3://"):]
    return url


@dataclass(frozen=True)
class CubeRef:
    """One ITS_LIVE datacube tile and its matching velocity composite."""

    zarr_path: str
    """S3 key (``bucket/key``) of the datacube Zarr store."""
    composite_path: Optional[str]
    """S3 key of the annual velocity composite, or ``None`` if absent."""
    epsg: int
    """EPSG code of the cube's projected grid."""
    bbox: tuple[float, float, float, float]
    """Tile footprint ``(min_x, min_y, max_x, max_y)`` in the cube's CRS."""
    granule_count: int

    @property
    def name(self) -> str:
        return self.zarr_path.rsplit("/", 1)[-1]


@lru_cache(maxsize=1)
def _load_catalog() -> tuple[dict, ...]:
    """Fetch and cache the datacube catalog (~8 MB)."""
    import s3fs

    fs = s3fs.S3FileSystem(anon=True)
    logger.debug("Reading datacube catalog from %s", CATALOG_S3)
    raw = json.loads(fs.cat(CATALOG_S3))
    return tuple(raw["features"])


def find_cubes(roi: ROI, epsg: Optional[int] = None) -> list[CubeRef]:
    """Return the datacubes overlapping *roi*, most-overlapping tile first.

    Parameters
    ----------
    roi:
        Region of interest.
    epsg:
        Restrict the search to cubes on this projection.  By default the
        projection covering the largest share of the ROI is chosen, which is
        what you want unless the ROI straddles a UTM zone boundary.

    Raises
    ------
    ValueError
        If no datacube covers the ROI.
    """
    features = _load_catalog()

    by_epsg: dict[int, list[tuple[float, CubeRef]]] = {}
    roi_bbox_cache: dict[int, tuple[float, float, float, float]] = {}

    for feat in features:
        props = feat.get("properties", {})
        if not props.get("datacube_exist"):
            continue
        cube_epsg = int(props["epsg"])
        if epsg is not None and cube_epsg != epsg:
            continue

        if cube_epsg not in roi_bbox_cache:
            roi_bbox_cache[cube_epsg] = transform_bbox(roi.bbox, roi.crs, cube_epsg)
        rx0, ry0, rx1, ry1 = roi_bbox_cache[cube_epsg]

        ring = np.asarray(props["geometry_epsg"]["coordinates"][0], dtype=float)
        cx0, cy0 = ring.min(axis=0)
        cx1, cy1 = ring.max(axis=0)

        ox = min(rx1, cx1) - max(rx0, cx0)
        oy = min(ry1, cy1) - max(ry0, cy0)
        if ox <= 0 or oy <= 0:
            continue

        ref = CubeRef(
            zarr_path=_to_s3_path(props["zarr_url"]),
            composite_path=(_to_s3_path(props["composite_zarr_url"])
                            if props.get("composite_zarr_url") else None),
            epsg=cube_epsg,
            bbox=(float(cx0), float(cy0), float(cx1), float(cy1)),
            granule_count=int(props.get("granule_count", 0)),
        )
        by_epsg.setdefault(cube_epsg, []).append((ox * oy, ref))

    if not by_epsg:
        raise ValueError(
            f"No ITS_LIVE datacube covers ROI {roi.bbox} (EPSG:{roi.crs}). "
            "ITS_LIVE only tiles glaciated regions."
        )

    best = max(by_epsg, key=lambda e: sum(a for a, _ in by_epsg[e]))
    if len(by_epsg) > 1:
        logger.info("ROI spans EPSG %s; using EPSG:%d", sorted(by_epsg), best)

    hits = sorted(by_epsg[best], key=lambda t: -t[0])
    logger.info("ROI covered by %d datacube(s) on EPSG:%d", len(hits), best)
    return [ref for _, ref in hits]
