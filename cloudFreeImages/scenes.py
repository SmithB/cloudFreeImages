"""Turn per-pair credibility into a per-scene — and per-overpass — verdict.

Every ITS_LIVE pair carries evidence about two images at once, and the pair
alone cannot say which of the two was cloudy.  The way to separate them is
repetition: an image that produces credible matches with several *different*
partners was clear at those pixels, because the alternative — the same false
match arising independently against several partner images — does not happen.

So a scene's clear map is built by counting, per pixel, how many distinct
partner images it matched credibly, and requiring at least ``min_partners``
of them.  With ``min_partners=1`` this reduces to the union of the scene's
credible masks; raising it trades coverage for confidence.

Two things the raw per-scene view hides, and this module exposes:

*Separation.*  A scene is judged through its pairs, and pairs of different
time separation do not sample the ice alike — smooth, uncrevassed ground
decorrelates over a long interval and matches only on short repeats, while
some pixels need a long interval to move far enough to be measured.  A
single ``clear_frac`` averages the two away, so it is also reported per
``dt`` band (see :data:`DT_BANDS`), and :func:`dt_band_coverage` answers the
ROI-wide version of the question.

*Granule geometry.*  A scene ID names a granule, not an overpass: one pass
arrives as consecutive Landsat rows down a path, or adjacent MGRS tiles of
one Sentinel-2 datatake.  A granule covering half the ROI cannot score above
about 0.5 however clear the sky was, and its siblings show up as separate
low-scoring rows on the same date.  :func:`acquisition_clearance` runs the
same vote one level up, over overpasses rather than granules — the unit that
matches the question "could I have got a clear image of this ROI on date D",
and the unit a mosaicking download delivers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .quality import PairQuality
from .roi import ROIGrid
from .scene_parser import parse_scene_id

logger = logging.getLogger(__name__)

#: Default pair-separation bands, in days, as half-open ``[lo, hi)``
#: intervals.  The split is at 36 days: ITS_LIVE's optical repeats cluster at
#: 16 and 32 days, and the next cluster up is 48 days and longer.
DT_BANDS: dict[str, tuple[float, float]] = {
    "short": (0.0, 36.0),
    "long": (36.0, float("inf")),
}


def _extent(grid: ROIGrid, stride: int) -> tuple[float, float, float, float]:
    """``(left, right, bottom, top)`` for plotting a decimated mask."""
    from .roi import GRID_SPACING
    h = GRID_SPACING * stride / 2
    x = grid.x[::stride]
    y = grid.y[::stride]
    return (float(x[0]) - h, float(x[-1]) + h, float(y[-1]) - h, float(y[0]) + h)


@dataclass
class SceneClearance:
    """Per-scene clear-sky assessment over an ROI.

    Attributes
    ----------
    scenes:
        One row per source image, indexed by scene ID, sorted by
        ``clear_frac`` descending.
    masks:
        ``(n_scenes, ny, nx)`` boolean stack of clear-pixel masks, row order
        matching ``scenes``.
    matched_masks:
        Same shape; pixels the scene's pairs matched at all, credible or
        not.  ``masks`` is a subset of it.
    band_masks:
        ``{band name: stack}``, the clear masks built from that separation
        band's pairs alone.  Same row order again.
    """

    scenes: pd.DataFrame
    masks: np.ndarray
    matched_masks: np.ndarray
    band_masks: dict[str, np.ndarray]
    grid: ROIGrid
    stride: int
    min_partners: int

    @property
    def mask_extent(self) -> tuple[float, float, float, float]:
        return _extent(self.grid, self.stride)

    def mask_for(self, scene_id: str, band: Optional[str] = None) -> np.ndarray:
        """Clear mask of one scene, optionally from one dt band's pairs."""
        i = self.scenes.index.get_loc(scene_id)
        return self.masks[i] if band is None else self.band_masks[band][i]


@dataclass
class AcquisitionClearance:
    """Per-overpass clear-sky assessment, judged as a pass.

    Attributes
    ----------
    acquisitions:
        One row per overpass, indexed by acquisition key, sorted by
        ``clear_frac`` descending.  ``scene_ids`` lists the pass's granules
        that appear in the pair table — pass it to
        :func:`~cloudFreeImages.downloader.download_scenes_mosaic` to fetch
        the pass as a single mosaic.
    masks:
        ``(n_acquisitions, ny, nx)`` boolean stack, row order matching
        ``acquisitions``.
    """

    acquisitions: pd.DataFrame
    masks: np.ndarray
    band_masks: dict[str, np.ndarray]
    grid: ROIGrid
    stride: int
    min_partners: int

    @property
    def mask_extent(self) -> tuple[float, float, float, float]:
        return _extent(self.grid, self.stride)

    def mask_for(self, key: str, band: Optional[str] = None) -> np.ndarray:
        i = self.acquisitions.index.get_loc(key)
        return self.masks[i] if band is None else self.band_masks[band][i]


@dataclass
class BandCoverage:
    """ROI-wide credible coverage, broken out by pair separation.

    Attributes
    ----------
    table:
        One row per band; see :func:`dt_band_coverage` for the columns.
    matched, credible:
        ``{band name: 2-D mask}`` — the union over that band's pairs of
        matched, and of credible, pixels.
    """

    table: pd.DataFrame
    matched: dict[str, np.ndarray]
    credible: dict[str, np.ndarray]
    grid: ROIGrid
    stride: int

    @property
    def mask_extent(self) -> tuple[float, float, float, float]:
        return _extent(self.grid, self.stride)

    def only(self, band: str) -> np.ndarray:
        """Pixels credible in *band* and in no other band."""
        return _only(self.credible, band)


# ------------------------------------------------------------------ #
# Internals                                                            #
# ------------------------------------------------------------------ #

def _only(credible: Mapping[str, np.ndarray], band: str) -> np.ndarray:
    """Pixels credible in *band* and in none of the others."""
    others = [m for name, m in credible.items() if name != band]
    rest = (np.logical_or.reduce(others) if others
            else np.zeros_like(credible[band]))
    return credible[band] & ~rest


def _band_rows(dt: np.ndarray, bands: Mapping[str, tuple[float, float]]
               ) -> dict[str, np.ndarray]:
    """Row positions belonging to each half-open ``[lo, hi)`` band."""
    return {name: np.flatnonzero((dt >= lo) & (dt < hi))
            for name, (lo, hi) in bands.items()}


def _partner_index(scene_1, scene_2, sizes: np.ndarray, rows: Sequence[int],
                   ) -> dict[str, dict[str, int]]:
    """``scene -> {partner: row of the largest credible mask joining them}``.

    Only the best pair per partner is kept, so repeat pairings against the
    same image count as one piece of evidence rather than several.
    """
    partners: dict[str, dict[str, int]] = {}
    for i in rows:
        s1, s2 = scene_1[i], scene_2[i]
        if not s1 or not s2 or s1 == s2:
            continue
        for a, b in ((s1, s2), (s2, s1)):
            slot = partners.setdefault(a, {})
            prev = slot.get(b)
            if prev is None or sizes[i] > sizes[prev]:
                slot[b] = i
    return partners


def _clear_masks(pq: PairQuality, partners: Mapping[str, Mapping[str, int]],
                 min_partners: int, shape: tuple[int, int],
                 ) -> dict[str, np.ndarray]:
    """Per-pixel count of distinct credible partners, thresholded."""
    out = {}
    for scene_id, slot in partners.items():
        votes = np.zeros(shape, dtype=np.uint16)
        for i in slot.values():
            votes += pq.masks[i]
        out[scene_id] = votes >= min_partners
    return out


def _membership(unit_1, unit_2, rows: Sequence[int]) -> dict[str, list[int]]:
    """``unit -> rows containing it``; a self-pair is counted once."""
    out: dict[str, list[int]] = {}
    for i in rows:
        for s in {unit_1[i], unit_2[i]}:
            if s:
                out.setdefault(s, []).append(i)
    return out


def _partner_groups(unit_1, unit_2, rows: Sequence[int],
                    ) -> dict[str, dict[str, list[int]]]:
    """``unit -> {partner unit -> all rows joining them}``.

    The acquisition-level counterpart of :func:`_partner_index`.  There the
    rows joining a scene to one partner are the *same two images* over
    again, so the fullest of them is taken; here they are different granule
    pairs — two rows down a path against two rows of the partner path — and
    the pass's evidence against that partner is all of them together.
    """
    groups: dict[str, dict[str, list[int]]] = {}
    for i in rows:
        u1, u2 = unit_1[i], unit_2[i]
        if not u1 or not u2 or u1 == u2:
            continue
        for a, b in ((u1, u2), (u2, u1)):
            groups.setdefault(a, {}).setdefault(b, []).append(i)
    return groups


def _clear_masks_grouped(pq: PairQuality,
                         groups: Mapping[str, Mapping[str, Sequence[int]]],
                         min_partners: int, shape: tuple[int, int],
                         ) -> dict[str, np.ndarray]:
    """One vote per partner *unit*, its mask unioned across the group."""
    out = {}
    for unit, slot in groups.items():
        votes = np.zeros(shape, dtype=np.uint16)
        for idx in slot.values():
            joint = np.zeros(shape, dtype=bool)
            for i in idx:
                joint |= pq.masks[i]
            votes += joint
        out[unit] = votes >= min_partners
    return out


def _acquisition_keys(scene_ids, memo: dict) -> np.ndarray:
    """Acquisition key of every scene ID, parsing each distinct one once."""
    out = np.empty(len(scene_ids), dtype=object)
    for i, sid in enumerate(scene_ids):
        if not sid:
            out[i] = None
            continue
        if sid not in memo:
            parsed = parse_scene_id(sid)
            memo[sid] = parsed
        parsed = memo[sid]
        out[i] = parsed.acquisition_key if parsed else sid
    return out


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #

def scene_clearance(
    pq: PairQuality,
    min_partners: int = 1,
    dt_bands: Optional[Mapping[str, tuple[float, float]]] = None,
) -> SceneClearance:
    """Aggregate :class:`~cloudFreeImages.quality.PairQuality` to scenes.

    Parameters
    ----------
    pq:
        Output of :func:`~cloudFreeImages.quality.pair_quality`.
    min_partners:
        How many distinct partner images must match credibly at a pixel
        before that pixel counts as clear.  ``2`` is a good setting when
        chasing false positives; it needs a scene to appear in at least two
        pairs, so it thins out scenes at the edge of the record.
    dt_bands:
        ``{name: (lo_days, hi_days)}`` half-open separation bands to report
        separately; :data:`DT_BANDS` by default.  Pass ``{}`` to skip the
        breakdown.

    Returns
    -------
    SceneClearance
        ``scenes`` carries, per scene:

        ``match_frac``
            Fraction of ROI cells matched by any pair containing this scene.
        ``clear_frac``
            Fraction of ROI cells credibly matched against at least
            ``min_partners`` distinct partners.  This is the ranking score.

            The denominator is the *whole* ROI, so this is coverage of the
            area you asked about, not quality of the image: a granule whose
            footprint covers half the ROI is capped near 0.5 however clear
            it was.  ``credibility`` is the footprint-independent number,
            and :func:`acquisition_clearance` lifts the cap where it is an
            artefact of granule boundaries rather than of sky.
        ``clear_frac_<band>``
            The same, from that separation band's pairs alone.  ``NaN``
            when the scene has no pair in the band at all — distinct from
            ``0.0``, which means it had some and none were credible.
        ``credibility``
            ``clear_frac / match_frac`` — how much of this scene's apparent
            coverage survives the velocity tests.  A low value on a
            well-covered scene is the signature of a cloudy image whose
            matches are not describing the ice surface.
        ``n_pairs``, ``n_partners``
            Pairs containing the scene, and distinct partner images.
        ``acq_key``
            Overpass this granule came from; see
            :func:`acquisition_clearance`.
        ``best_bias_m``, ``best_scatter_m``
            Residual statistics of this scene's most credible pair.
    """
    bands = dict(DT_BANDS if dt_bands is None else dt_bands)

    if pq.pairs.empty:
        empty = np.zeros((0,) + pq.masks.shape[1:], bool)
        return SceneClearance(pd.DataFrame(), empty, empty.copy(),
                              {b: empty.copy() for b in bands},
                              pq.grid, pq.stride, min_partners)

    shape = pq.masks.shape[1:]
    n = len(pq.pairs)
    scene_1 = pq.pairs["scene_1"].to_numpy()
    scene_2 = pq.pairs["scene_2"].to_numpy()
    dt = pq.pairs["date_dt"].to_numpy(dtype="float64")
    sizes = pq.masks.reshape(n, -1).sum(axis=1)
    all_rows = np.arange(n)

    unparsed = sum(1 for i in all_rows if not scene_1[i] or not scene_2[i])
    if unparsed:
        logger.debug("Skipping %d granule(s) whose scene IDs did not parse",
                     unparsed)

    partners = _partner_index(scene_1, scene_2, sizes, all_rows)
    clear = _clear_masks(pq, partners, min_partners, shape)
    rows_of = _membership(scene_1, scene_2, all_rows)

    band_rows = _band_rows(dt, bands)
    band_clear, band_seen = {}, {}
    for name, rows in band_rows.items():
        band_clear[name] = _clear_masks(
            pq, _partner_index(scene_1, scene_2, sizes, rows),
            min_partners, shape)
        band_seen[name] = set(_membership(scene_1, scene_2, rows))
        logger.debug("dt band %s: %d pairs, %d scenes", name, len(rows),
                     len(band_seen[name]))

    records, masks, matched_masks = [], [], []
    band_stacks: dict[str, list[np.ndarray]] = {b: [] for b in bands}
    blank = np.zeros(shape, dtype=bool)

    for scene_id, slot in partners.items():
        pos = rows_of[scene_id]
        matched = np.zeros(shape, dtype=bool)
        for i in pos:
            matched |= pq.valid_masks[i]

        sub = pq.pairs.iloc[pos]
        best = sub["credibility"].idxmax() if sub["credibility"].notna().any() else None
        # No platform hint: for a cross-platform pair the row's platform is
        # as likely to be the *partner's* as this scene's.
        parsed = parse_scene_id(scene_id)

        # Fractions are taken on the decimated mask grid, which samples the
        # ROI evenly, so they estimate the same quantity as the full-res
        # per-pair numbers in PairQuality.pairs.
        cells = blank.size
        rec = {
            "scene_id": scene_id,
            "platform": parsed.platform if parsed else None,
            "date": parsed.acquisition_date if parsed else pd.NaT,
            "path_row": parsed.path_row if parsed else None,
            "tile": parsed.tile if parsed else None,
            "acq_key": parsed.acquisition_key if parsed else scene_id,
            "n_pairs": len(pos),
            "n_partners": len(slot),
            "match_frac": float(matched.sum()) / cells,
            "clear_frac": float(clear[scene_id].sum()) / cells,
        }
        for name in bands:
            m = band_clear[name].get(scene_id)
            band_stacks[name].append(blank if m is None else m)
            rec[f"clear_frac_{name}"] = (
                float(m.sum()) / cells if m is not None
                else (0.0 if scene_id in band_seen[name] else np.nan))
        rec["best_bias_m"] = float(sub.loc[best, "bias_m"]) if best else np.nan
        rec["best_scatter_m"] = float(sub.loc[best, "scatter_m"]) if best else np.nan

        records.append(rec)
        masks.append(clear[scene_id])
        matched_masks.append(matched)

    scenes = pd.DataFrame(records).set_index("scene_id")
    scenes["credibility"] = (scenes["clear_frac"] /
                             scenes["match_frac"].replace(0, np.nan))
    scenes["date"] = pd.to_datetime(scenes["date"], utc=True)

    order = np.argsort(-scenes["clear_frac"].to_numpy(), kind="stable")
    scenes = scenes.iloc[order]

    def stack(frames):
        return np.stack([frames[i] for i in order]) if frames else \
            np.zeros((0,) + shape, bool)

    cols = (["platform", "date", "path_row", "tile", "acq_key",
             "n_pairs", "n_partners", "match_frac", "clear_frac"] +
            [f"clear_frac_{b}" for b in bands] +
            ["credibility", "best_bias_m", "best_scatter_m"])
    logger.info("Assessed %d scenes from %d pairs", len(scenes), len(pq.pairs))
    return SceneClearance(scenes[cols], stack(masks), stack(matched_masks),
                          {b: stack(band_stacks[b]) for b in bands},
                          pq.grid, pq.stride, min_partners)


def acquisition_clearance(
    pq: PairQuality,
    min_partners: int = 1,
    dt_bands: Optional[Mapping[str, tuple[float, float]]] = None,
    scenes: Optional[SceneClearance] = None,
) -> AcquisitionClearance:
    """Judge each overpass directly, rather than its granules one by one.

    A scene ID names a granule, and one satellite pass produces several:
    consecutive Landsat rows down a path, adjacent MGRS tiles of a single
    Sentinel-2 datatake.  Those siblings saw the same sky through the same
    atmosphere seconds apart, so the overpass — not the granule — is the
    unit that answers "could I have got a clear image of this ROI on date
    D", and it is what a mosaicking download would deliver.

    This runs the same partner vote as :func:`scene_clearance`, one level
    up.  Both sides of every pair are mapped to their overpass; all the
    granule pairs joining two overpasses are unioned into a single mask,
    and that counts as **one** vote from **one** partner.  Two consequences,
    both of which the granule-level vote gets wrong:

    - Evidence pools across siblings.  A pixel matched through row 114 in
      one pair and row 113 in another has been vouched for twice by this
      pass, and at ``min_partners=2`` it now survives; scoring the granules
      separately gives each of them a single vote and loses it.
    - Partners are counted once per pass.  Two granules of one partner
      overpass are nearly the same image, so treating them as two distinct
      partners overstates the independence the vote relies on.  Over the
      Pine Island cubes about 4% of scenes have such a partner.

    At ``min_partners=1`` the two levels agree exactly — one vote is enough
    either way — so the difference only appears when you ask for corroboration.

    Parameters
    ----------
    pq:
        Output of :func:`~cloudFreeImages.quality.pair_quality`.
    min_partners:
        How many distinct partner *overpasses* must match credibly at a
        pixel before it counts as clear.
    dt_bands:
        As :func:`scene_clearance`; :data:`DT_BANDS` by default.
    scenes:
        Optional :class:`SceneClearance` over the same ``pq``, used only to
        add the ``best_scene`` comparison columns — what the pass is worth
        against its best single granule.

    Returns
    -------
    AcquisitionClearance
        ``acquisitions`` carries ``platform``, ``date``, ``n_scenes``,
        ``n_pairs``, ``n_partners`` (distinct partner overpasses),
        ``match_frac``, ``clear_frac`` and its per-band versions,
        ``credibility``, and ``scene_ids`` — the granules to hand to
        :func:`~cloudFreeImages.downloader.download_scenes_mosaic`.  With
        *scenes* given it also carries ``best_scene``,
        ``best_scene_clear_frac`` and ``gain``.
    """
    bands = dict(DT_BANDS if dt_bands is None else dt_bands)

    if pq.pairs.empty:
        empty = np.zeros((0,) + pq.masks.shape[1:], bool)
        return AcquisitionClearance(pd.DataFrame(), empty,
                                    {b: empty.copy() for b in bands},
                                    pq.grid, pq.stride, min_partners)

    shape = pq.masks.shape[1:]
    n = len(pq.pairs)
    scene_1 = pq.pairs["scene_1"].to_numpy()
    scene_2 = pq.pairs["scene_2"].to_numpy()
    dt = pq.pairs["date_dt"].to_numpy(dtype="float64")
    all_rows = np.arange(n)

    parsed_of: dict[str, object] = {}
    key_1 = _acquisition_keys(scene_1, parsed_of)
    key_2 = _acquisition_keys(scene_2, parsed_of)

    # Which granules of each pass are actually present in the pair table.
    members: dict[str, set[str]] = {}
    for sid, k in list(zip(scene_1, key_1)) + list(zip(scene_2, key_2)):
        if sid:
            members.setdefault(k, set()).add(sid)

    groups = _partner_groups(key_1, key_2, all_rows)
    clear = _clear_masks_grouped(pq, groups, min_partners, shape)
    rows_of = _membership(key_1, key_2, all_rows)

    band_rows = _band_rows(dt, bands)
    band_clear, band_seen = {}, {}
    for name, rows in band_rows.items():
        band_clear[name] = _clear_masks_grouped(
            pq, _partner_groups(key_1, key_2, rows), min_partners, shape)
        band_seen[name] = set(_membership(key_1, key_2, rows))

    records, masks = [], []
    band_stacks: dict[str, list[np.ndarray]] = {b: [] for b in bands}
    blank = np.zeros(shape, dtype=bool)
    cells = blank.size

    for key, slot in groups.items():
        pos = rows_of[key]
        matched = np.zeros(shape, dtype=bool)
        for i in pos:
            matched |= pq.valid_masks[i]

        scene_ids = sorted(members.get(key, ()))
        first = parsed_of.get(scene_ids[0]) if scene_ids else None
        rec = {
            "acq_key": key,
            "platform": first.platform if first else None,
            "date": first.acquisition_date if first else pd.NaT,
            "n_scenes": len(scene_ids),
            "n_pairs": len(pos),
            "n_partners": len(slot),
            "match_frac": float(matched.sum()) / cells,
            "clear_frac": float(clear[key].sum()) / cells,
        }
        for name in bands:
            m = band_clear[name].get(key)
            band_stacks[name].append(blank if m is None else m)
            rec[f"clear_frac_{name}"] = (
                float(m.sum()) / cells if m is not None
                else (0.0 if key in band_seen[name] else np.nan))
        rec["scene_ids"] = scene_ids

        records.append(rec)
        masks.append(clear[key])

    acq = pd.DataFrame(records).set_index("acq_key")
    acq["credibility"] = (acq["clear_frac"] /
                          acq["match_frac"].replace(0, np.nan))
    acq["date"] = pd.to_datetime(acq["date"], utc=True)

    if scenes is not None and not scenes.scenes.empty:
        best = scenes.scenes.groupby("acq_key")["clear_frac"].idxmax()
        acq["best_scene"] = best.reindex(acq.index)
        acq["best_scene_clear_frac"] = [
            float(scenes.scenes.loc[s, "clear_frac"]) if isinstance(s, str)
            else np.nan for s in acq["best_scene"]]
        acq["gain"] = acq["clear_frac"] - acq["best_scene_clear_frac"]

    order = np.argsort(-acq["clear_frac"].to_numpy(), kind="stable")
    acq = acq.iloc[order]

    def stack(frames):
        return (np.stack([frames[i] for i in order]) if frames
                else np.zeros((0,) + shape, bool))

    cols = (["platform", "date", "n_scenes", "n_pairs", "n_partners",
             "match_frac", "clear_frac"] +
            [f"clear_frac_{b}" for b in bands] + ["credibility"] +
            (["best_scene_clear_frac", "gain", "best_scene"]
             if scenes is not None and not scenes.scenes.empty else []) +
            ["scene_ids"])
    logger.info("Assessed %d acquisitions (%d cut into >1 granule) from %d pairs",
                len(acq), int((acq["n_scenes"] > 1).sum()), len(pq.pairs))
    return AcquisitionClearance(
        acq[cols], stack(masks), {b: stack(band_stacks[b]) for b in bands},
        pq.grid, pq.stride, min_partners)


def dt_band_coverage(
    pq: PairQuality,
    dt_bands: Optional[Mapping[str, tuple[float, float]]] = None,
) -> BandCoverage:
    """How much of the ROI each pair-separation band can reach.

    This is the ROI-wide counterpart of the per-scene ``clear_frac_<band>``
    columns, and the direct way to ask whether short repeats and long
    intervals are covering the same ground.  They generally are not: smooth
    ice decorrelates over a long interval and is only matched on short
    repeats, so a window filtered to long pairs can be missing a coherent
    region of the ROI without any pair looking bad.

    Returns
    -------
    BandCoverage
        ``table`` carries, per band:

        ``n_pairs``
            Pairs in the band.
        ``matched_union``, ``credible_union``
            Fraction of ROI cells matched, and credibly matched, by *any*
            pair in the band.
        ``credible_only``
            Fraction credible in this band and in no other — what would be
            lost by dropping the band.
        ``credibility_med``, ``scatter_med``
            Median per-pair credibility and local scatter in the band.
            A band that covers less while scoring just as well is being
            limited by where matches exist, not by the velocity tests.
    """
    bands = dict(DT_BANDS if dt_bands is None else dt_bands)
    shape = pq.masks.shape[1:]
    blank = np.zeros(shape, dtype=bool)

    if pq.pairs.empty:
        table = pd.DataFrame(
            index=pd.Index(list(bands), name="dt_band"),
            columns=["n_pairs", "matched_union", "credible_union",
                     "credible_only", "credibility_med", "scatter_med"],
            dtype="float64")
        table["n_pairs"] = 0
        return BandCoverage(table, {b: blank.copy() for b in bands},
                            {b: blank.copy() for b in bands},
                            pq.grid, pq.stride)

    dt = pq.pairs["date_dt"].to_numpy(dtype="float64")
    rows = _band_rows(dt, bands)

    matched = {b: (pq.valid_masks[r].any(axis=0) if len(r) else blank.copy())
               for b, r in rows.items()}
    credible = {b: (pq.masks[r].any(axis=0) if len(r) else blank.copy())
                for b, r in rows.items()}

    table = pd.DataFrame(
        [{
            "dt_band": b,
            "n_pairs": len(rows[b]),
            "matched_union": float(matched[b].mean()),
            "credible_union": float(credible[b].mean()),
            "credible_only": float(_only(credible, b).mean()),
            "credibility_med": float(pq.pairs["credibility"].iloc[rows[b]].median())
            if len(rows[b]) else np.nan,
            "scatter_med": float(pq.pairs["scatter_m"].iloc[rows[b]].median())
            if len(rows[b]) else np.nan,
        } for b in bands]).set_index("dt_band")
    return BandCoverage(table, matched, credible, pq.grid, pq.stride)
