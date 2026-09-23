"""Tests for aggregating pair verdicts into per-scene verdicts."""

import numpy as np
import pandas as pd
import pytest

from cloudFreeImages.quality import PairQuality, QualityParams
from cloudFreeImages.roi import ROIGrid
from cloudFreeImages.scenes import (
    acquisition_clearance,
    dt_band_coverage,
    scene_clearance,
)

SHAPE = (10, 10)


def _scene(day, path_row="231114"):
    return f"LC08_L1GT_{path_row}_2019{day}_20191231_02_T2"


def _s2(tile="14CMB", datatake="20191024T125309"):
    return f"S2B_MSIL1C_{datatake}_N0208_R138_T{tile}_20191024T160414"


def _build(pairs_spec):
    """Assemble a PairQuality from ``(scene_1, scene_2, good, valid[, dt])``."""
    rows, good, valid = [], [], []
    for i, spec in enumerate(pairs_spec):
        s1, s2, g, v = spec[:4]
        dt = spec[4] if len(spec) > 4 else 16.0
        rows.append({
            "granule": f"g{i}", "scene_1": s1, "scene_2": s2,
            # The platform columns describe the pair, not either scene: for a
            # cross-platform pair one of them is the *partner's*.
            "platform_1": "LC08", "platform_2": "LC08",
            "date_1": pd.Timestamp("2019-10-01"), "date_2": pd.Timestamp("2019-10-17"),
            "mid_date": pd.Timestamp("2019-10-09"), "date_dt": dt, "cube": "test",
        })
        good.append(g)
        valid.append(v)
    pairs = pd.DataFrame(rows).set_index("granule")
    n = SHAPE[0] * SHAPE[1]
    pairs["match_frac"] = [v.sum() / n for v in valid]
    pairs["credible_frac"] = [g.sum() / n for g in good]
    pairs["credibility"] = pairs["credible_frac"] / pairs["match_frac"].replace(0, np.nan)
    pairs["bias_m"] = 1.0
    pairs["scatter_m"] = 1.0

    grid = ROIGrid(x=np.arange(SHAPE[1]) * 120.0,
                   y=-np.arange(SHAPE[0]) * 120.0, crs=3031)
    return PairQuality(pairs, np.stack(good), np.stack(valid), grid, 1, QualityParams())


def _half(top=True):
    m = np.zeros(SHAPE, dtype=bool)
    m[:5] if top else m[5:]
    if top:
        m[:5] = True
    else:
        m[5:] = True
    return m


def _rows(n):
    """A mask covering the top *n* of the 10 rows — fraction ``n / 10``."""
    m = np.zeros(SHAPE, dtype=bool)
    m[:n] = True
    return m


ALL = np.ones(SHAPE, dtype=bool)
NONE = np.zeros(SHAPE, dtype=bool)


def test_single_pair_credits_both_images():
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([(a, b, ALL, ALL)]))
    assert set(sc.scenes.index) == {a, b}
    assert sc.scenes.loc[a, "clear_frac"] == 1.0
    assert sc.scenes.loc[b, "clear_frac"] == 1.0


def test_clear_map_is_the_union_over_a_scenes_pairs():
    """Two partners, each clear over a different half -> the scene is fully clear."""
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    sc = scene_clearance(_build([
        (a, b, _half(True), ALL),
        (a, c, _half(False), ALL),
    ]), min_partners=1)
    assert sc.scenes.loc[a, "clear_frac"] == 1.0
    assert sc.scenes.loc[b, "clear_frac"] == 0.5
    assert sc.scenes.loc[c, "clear_frac"] == 0.5


def test_min_partners_requires_independent_agreement():
    """The same half from two partners survives; disjoint halves do not."""
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    disjoint = scene_clearance(_build([
        (a, b, _half(True), ALL),
        (a, c, _half(False), ALL),
    ]), min_partners=2)
    assert disjoint.scenes.loc[a, "clear_frac"] == 0.0

    agreeing = scene_clearance(_build([
        (a, b, _half(True), ALL),
        (a, c, _half(True), ALL),
    ]), min_partners=2)
    assert agreeing.scenes.loc[a, "clear_frac"] == 0.5


def test_repeat_pairings_with_one_partner_count_once():
    """Two pairs against the same partner are one piece of evidence."""
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([
        (a, b, ALL, ALL),
        (a, b, ALL, ALL),
    ]), min_partners=2)
    assert sc.scenes.loc[a, "n_partners"] == 1
    assert sc.scenes.loc[a, "n_pairs"] == 2
    assert sc.scenes.loc[a, "clear_frac"] == 0.0


def test_credibility_flags_covered_but_implausible_scenes():
    """Full coverage, no credible pixels -> the signature we are hunting."""
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([(a, b, NONE, ALL)]))
    assert sc.scenes.loc[a, "match_frac"] == 1.0
    assert sc.scenes.loc[a, "clear_frac"] == 0.0
    assert sc.scenes.loc[a, "credibility"] == 0.0


def test_scenes_are_ranked_by_clear_fraction():
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    sc = scene_clearance(_build([
        (a, b, _half(True), ALL),
        (a, c, ALL, ALL),
    ]), min_partners=1)
    assert sc.scenes.index[0] == a
    assert sc.scenes.clear_frac.is_monotonic_decreasing


def test_metadata_is_parsed_from_the_scene_id():
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([(a, b, ALL, ALL)]))
    row = sc.scenes.loc[a]
    assert row["platform"] == "LC08"
    assert row["path_row"] == "231/114"
    assert row["date"].strftime("%Y-%m-%d") == "2019-10-01"


def test_mask_for_matches_the_table():
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([(a, b, _half(True), ALL)]))
    np.testing.assert_array_equal(sc.mask_for(a), _half(True))


def test_empty_input():
    empty = PairQuality(pd.DataFrame(), np.zeros((0, *SHAPE), bool),
                        np.zeros((0, *SHAPE), bool),
                        ROIGrid(x=np.zeros(1), y=np.zeros(1), crs=3031),
                        1, QualityParams())
    assert scene_clearance(empty).scenes.empty
    assert acquisition_clearance(empty).acquisitions.empty
    assert (dt_band_coverage(empty).table["n_pairs"] == 0).all()


def test_a_cross_platform_pair_still_parses_both_scenes():
    """The pair's platform column is no guide to the second scene's format."""
    a, b = _scene("1001"), _s2()
    sc = scene_clearance(_build([(a, b, ALL, ALL)]))
    assert sc.scenes.loc[b, "platform"] == "S2B"
    assert sc.scenes.loc[b, "tile"] == "14CMB"
    assert not pd.isna(sc.scenes.loc[b, "date"])


# ------------------------------------------------------------------ #
# Separation bands                                                     #
# ------------------------------------------------------------------ #

def test_clear_frac_is_split_by_pair_separation():
    """Short and long pairs cover different ground; the split has to show it."""
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    sc = scene_clearance(_build([
        (a, b, _half(True), ALL, 16.0),
        (a, c, _half(False), ALL, 96.0),
    ]))
    row = sc.scenes.loc[a]
    assert row["clear_frac"] == 1.0
    assert row["clear_frac_short"] == 0.5
    assert row["clear_frac_long"] == 0.5
    np.testing.assert_array_equal(sc.mask_for(a, "short"), _half(True))
    np.testing.assert_array_equal(sc.mask_for(a, "long"), _half(False))


def test_a_band_with_no_pairs_is_nan_not_zero():
    """NaN means 'never tried at this separation'; 0.0 means 'tried, nothing'."""
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([
        (a, b, NONE, ALL, 16.0),
    ]))
    assert sc.scenes.loc[a, "clear_frac_short"] == 0.0
    assert np.isnan(sc.scenes.loc[a, "clear_frac_long"])


def test_band_masks_respect_min_partners():
    """Partner agreement is counted inside a band, not across bands."""
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    sc = scene_clearance(_build([
        (a, b, ALL, ALL, 16.0),
        (a, c, ALL, ALL, 96.0),
    ]), min_partners=2)
    assert sc.scenes.loc[a, "clear_frac"] == 1.0        # two partners overall
    assert sc.scenes.loc[a, "clear_frac_short"] == 0.0  # only one in each band
    assert sc.scenes.loc[a, "clear_frac_long"] == 0.0


def test_dt_band_coverage_reports_what_only_one_band_reaches():
    a, b, c = _scene("1001"), _scene("1017"), _scene("1102")
    cov = dt_band_coverage(_build([
        (a, b, _half(True), ALL, 16.0),
        (a, c, NONE, _half(False), 96.0),
    ]))
    assert cov.table.loc["short", "n_pairs"] == 1
    assert cov.table.loc["short", "credible_union"] == 0.5
    assert cov.table.loc["long", "credible_union"] == 0.0
    # The long band matched the other half but believed none of it.
    assert cov.table.loc["short", "credible_only"] == 0.5
    assert cov.table.loc["long", "matched_union"] == 0.5
    np.testing.assert_array_equal(cov.only("short"), _half(True))


def test_custom_bands_are_honoured():
    a, b = _scene("1001"), _scene("1017")
    sc = scene_clearance(_build([(a, b, ALL, ALL, 16.0)]),
                         dt_bands={"repeat": (0, 20), "rest": (20, 400)})
    assert sc.scenes.loc[a, "clear_frac_repeat"] == 1.0
    assert np.isnan(sc.scenes.loc[a, "clear_frac_rest"])
    assert "clear_frac_short" not in sc.scenes.columns


# ------------------------------------------------------------------ #
# Acquisitions                                                         #
# ------------------------------------------------------------------ #

def test_landsat_rows_of_one_pass_are_judged_together():
    """Adjacent rows down a path saw the same sky; their evidence adds up."""
    row114, row113 = _scene("1024"), _scene("1024", path_row="231113")
    partner = _scene("1109")
    pq = _build([
        (row114, partner, _half(True), _half(True)),
        (row113, partner, _half(False), _half(False)),
    ])
    acq = acquisition_clearance(pq, scenes=scene_clearance(pq)).acquisitions
    assert len(acq) == 2                       # the pass, and its partner
    row = acq.loc["LC08 2019-10-24 p231"]
    assert row["n_scenes"] == 2
    assert row["n_partners"] == 1               # one partner overpass
    assert row["clear_frac"] == 1.0             # 0.5 + 0.5, not capped
    assert row["best_scene_clear_frac"] == 0.5
    assert row["gain"] == 0.5
    assert set(row["scene_ids"]) == {row114, row113}


def test_sentinel2_tiles_of_one_datatake_are_judged_together():
    a, b = _s2("14CMB"), _s2("13CES")
    partner = _scene("1109")
    acq = acquisition_clearance(_build([
        (a, partner, _half(True), ALL),
        (b, partner, _half(False), ALL),
    ])).acquisitions
    assert acq.loc["S2B 20191024T125309", "n_scenes"] == 2
    assert acq.loc["S2B 20191024T125309", "clear_frac"] == 1.0


def test_different_paths_on_one_day_stay_separate():
    p231, p229 = _scene("1024"), _scene("1024", path_row="229114")
    partner = _scene("1109")
    acq = acquisition_clearance(_build([
        (p231, partner, ALL, ALL),
        (p229, partner, ALL, ALL),
    ])).acquisitions
    assert {"LC08 2019-10-24 p231", "LC08 2019-10-24 p229"} <= set(acq.index)


def test_evidence_pools_across_siblings_of_one_pass():
    """The point of judging the pass: two rows, two partners, one verdict.

    Each granule sees a single partner, so the granule-level vote can never
    reach ``min_partners=2``.  The pass saw two.
    """
    row114, row113 = _scene("1024"), _scene("1024", path_row="231113")
    spec = [
        (row114, _scene("1109"), ALL, ALL),
        (row113, _scene("1110"), ALL, ALL),
    ]
    sc = scene_clearance(_build(spec), min_partners=2)
    assert sc.scenes.loc[row114, "clear_frac"] == 0.0
    assert sc.scenes.loc[row113, "clear_frac"] == 0.0

    acq = acquisition_clearance(_build(spec), min_partners=2).acquisitions
    row = acq.loc["LC08 2019-10-24 p231"]
    assert row["n_partners"] == 2
    assert row["clear_frac"] == 1.0


def test_two_granules_of_one_partner_pass_are_one_vote():
    """The mirror case: near-identical partners must not fake independence."""
    scene = _scene("1024")
    q1, q2 = _scene("1109", path_row="229114"), _scene("1109", path_row="229113")
    spec = [(scene, q1, ALL, ALL), (scene, q2, ALL, ALL)]

    # Granule-level: two distinct partner *granules* clear the bar.
    sc = scene_clearance(_build(spec), min_partners=2)
    assert sc.scenes.loc[scene, "n_partners"] == 2
    assert sc.scenes.loc[scene, "clear_frac"] == 1.0

    # Overpass-level: both partners are the same pass, so it is one vote.
    acq = acquisition_clearance(_build(spec), min_partners=2).acquisitions
    row = acq.loc["LC08 2019-10-24 p231"]
    assert row["n_partners"] == 1
    assert row["clear_frac"] == 0.0


def test_one_partner_agrees_with_the_granule_union():
    """At min_partners=1 both levels must give the identical mask."""
    a1, a2 = _scene("1024"), _scene("1024", path_row="231113")
    pq = _build([
        (a1, _scene("1109"), _half(True), ALL),
        (a2, _scene("1110"), _rows(7), ALL),
        (a1, _scene("1110"), _rows(2), ALL),
    ])
    sc = scene_clearance(pq, min_partners=1)
    ac = acquisition_clearance(pq, min_partners=1)

    members = [sc.scenes.index.get_loc(s) for s in (a1, a2)]
    np.testing.assert_array_equal(ac.mask_for("LC08 2019-10-24 p231"),
                                  sc.masks[members].any(axis=0))
    for band in ("short", "long"):
        np.testing.assert_array_equal(
            ac.mask_for("LC08 2019-10-24 p231", band),
            sc.band_masks[band][members].any(axis=0))


def test_acquisitions_keep_the_band_split_and_are_ranked():
    a, b = _scene("1024"), _scene("1024", path_row="231113")
    partner = _scene("1109")
    ac = acquisition_clearance(_build([
        (a, partner, _half(True), ALL, 16.0),
        (b, partner, _half(False), ALL, 96.0),
    ]))
    row = ac.acquisitions.loc["LC08 2019-10-24 p231"]
    assert row["clear_frac_short"] == 0.5
    assert row["clear_frac_long"] == 0.5
    assert ac.acquisitions.clear_frac.is_monotonic_decreasing
    np.testing.assert_array_equal(ac.mask_for("LC08 2019-10-24 p231"), ALL)
    np.testing.assert_array_equal(
        ac.mask_for("LC08 2019-10-24 p231", "short"), _half(True))


def test_acquisition_masks_follow_the_ranking():
    """Sorting the table has to carry the mask stack with it.

    Two half-ROI granules of one pass beat a single 0.6 granule only once
    they are judged together, so the pass ranking differs from the granule
    one — which is what puts the mask rows out of step if they are not
    reordered too.
    """
    a1, a2 = _scene("1024"), _scene("1024", path_row="231113")
    solo = _scene("1002", path_row="229114")
    pq = _build([
        (a1, _scene("1109"), _half(True), ALL),
        (a2, _scene("1110"), _half(False), ALL),
        (solo, _scene("1111"), _rows(6), ALL),
    ])
    assert scene_clearance(pq).scenes.index[0] == solo   # best single granule

    ac = acquisition_clearance(pq)
    assert ac.acquisitions.index[0] == "LC08 2019-10-24 p231"   # best pass
    assert ac.acquisitions.clear_frac.is_monotonic_decreasing
    for key, row in ac.acquisitions.iterrows():
        assert ac.mask_for(key).mean() == row["clear_frac"]


def test_an_unparseable_scene_is_its_own_acquisition():
    weird, partner = "MYSTERY_SCENE", _scene("1109")
    pq = _build([(weird, partner, ALL, ALL)])
    assert scene_clearance(pq).scenes.loc[weird, "acq_key"] == weird
    assert weird in acquisition_clearance(pq).acquisitions.index
