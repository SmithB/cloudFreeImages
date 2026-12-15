"""Find cloud-free Landsat and Sentinel-2 imagery over ice.

Cloud takes the texture away.  An ice surface has structure at every scale,
and cloud and haze scatter light back before it has reached the ground, so
that structure fades long before a scene looks obviously cloudy.  Each
image's red band is therefore cut into overlapping windows and measured in
octave wavelength bands (:mod:`cloudFreeImages.fftspectra`), and a patch of
ground is called cloudy when its spectrum departs from a clear reference for
that same ground (:mod:`cloudFreeImages.fftcloud`).  Verdicts come out every
few hundred metres, so the clear half of a scene is usable as such.  The
per-site pipelines built on this live in ``notebooks/roi_*.py`` (Antarctic)
and ``notebooks/gl_*.py`` (Greenland); see the README.

The package began from a different idea, which still works and is still
exported: ITS_LIVE feature tracking only produces a match where both source
images showed real ground, which makes match coverage a proxy for clear sky.
The proxy leaks, though: a match can lock onto something that is not the ice
surface, and those matches are what let an obviously cloudy scene score
well.  So every matched pixel is also tested against the ITS_LIVE velocity
composite — a credible match has to describe a plausible surface velocity,
smooth and close to the long-term mean.  See :mod:`cloudFreeImages.quality`.
Reach for it when the question is which image *pairs* will track, or when a
velocity product covers the area and the imagery is not worth downloading.

Quickstart (the ITS_LIVE route)
-------------------------------
::

    from cloudFreeImages import ROI, pair_quality, scene_clearance

    roi = ROI(bbox=(-1_618_886, -296_925, -1_569_486, -241_379), crs=3031)
    pq = pair_quality(roi, start="2019-09-01", end="2019-10-30")
    scenes = scene_clearance(pq).scenes

    scenes.head(10)[["platform", "date", "match_frac", "clear_frac", "credibility"]]

Data access
-----------
Everything is read straight from the ITS_LIVE datacubes and composites in
``s3://its-live-data`` (us-west-2).  Running in that region, an ROI-sized
window costs seconds and the per-pair metadata for a whole 100 km tile
about a second.  Nothing is downloaded to disk.
"""

from __future__ import annotations

from .catalog import CubeRef, find_cubes
from .crs_utils import CRSInput, bbox_to_wgs84, transform_bbox
from .cube import Cube, select_pairs, split_granule
from .export import Results, load_results, save_results
from .quality import PairQuality, QualityParams, pair_quality
from .reference import Reference
from .roi import ROI, ROIGrid, make_grid
from .scene_parser import parse_scene_id
from .solar import grid_north, log_cot, solar_elevation, sun_position
from .scenes import (
    DT_BANDS,
    AcquisitionClearance,
    BandCoverage,
    SceneClearance,
    acquisition_clearance,
    dt_band_coverage,
    scene_clearance,
)

__version__ = "0.2.0"

__all__ = [
    "ROI",
    "ROIGrid",
    "make_grid",
    "find_cubes",
    "CubeRef",
    "Cube",
    "select_pairs",
    "split_granule",
    "Reference",
    "pair_quality",
    "PairQuality",
    "QualityParams",
    "scene_clearance",
    "SceneClearance",
    "acquisition_clearance",
    "AcquisitionClearance",
    "dt_band_coverage",
    "BandCoverage",
    "DT_BANDS",
    "parse_scene_id",
    "sun_position",
    "solar_elevation",
    "grid_north",
    "log_cot",
    "save_results",
    "load_results",
    "Results",
    "transform_bbox",
    "bbox_to_wgs84",
    "CRSInput",
]
