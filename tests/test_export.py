"""Saving an assessment and reading it back has to change nothing."""

import numpy as np
import pandas as pd
import pytest

from cloudFreeImages.export import load_results, save_results
from cloudFreeImages.quality import PairQuality, QualityParams
from cloudFreeImages.roi import ROI, ROIGrid
from cloudFreeImages.scenes import acquisition_clearance, scene_clearance

SHAPE = (8, 6)


def _scene(day, path_row="231114"):
    return f"LC08_L1GT_{path_row}_2019{day}_20191231_02_T2"


def _pq():
    """Two granules of one pass plus a partner, with distinguishable masks."""
    rows, good, valid = [], [], []
    specs = [
        (_scene("1024"), _scene("1109"), 0, 16.0),
        (_scene("1024", "231113"), _scene("1110"), 1, 96.0),
    ]
    for i, (s1, s2, half, dt) in enumerate(specs):
        g = np.zeros(SHAPE, dtype=bool)
        g[half * 4:(half + 1) * 4] = True
        rows.append({
            "granule": f"g{i}", "scene_1": s1, "scene_2": s2,
            "platform_1": "LC08", "platform_2": "LC08",
            "date_1": pd.Timestamp("2019-10-24"), "date_2": pd.Timestamp("2019-11-09"),
            "mid_date": pd.Timestamp("2019-11-01"), "date_dt": dt, "cube": "test",
        })
        good.append(g)
        valid.append(np.ones(SHAPE, dtype=bool))

    pairs = pd.DataFrame(rows).set_index("granule")
    n = SHAPE[0] * SHAPE[1]
    pairs["match_frac"] = [v.sum() / n for v in valid]
    pairs["credible_frac"] = [g.sum() / n for g in good]
    pairs["credibility"] = pairs["credible_frac"] / pairs["match_frac"]
    pairs["bias_m"] = 1.0
    pairs["scatter_m"] = 2.0
    grid = ROIGrid(x=np.arange(SHAPE[1]) * 120.0,
                   y=-np.arange(SHAPE[0]) * 120.0, crs=3031)
    return PairQuality(pairs, np.stack(good), np.stack(valid), grid, 2,
                       QualityParams())


@pytest.fixture
def saved(tmp_path):
    pq = _pq()
    sc = scene_clearance(pq)
    ac = acquisition_clearance(pq, scenes=sc)
    roi = ROI(bbox=(-1_000.0, -2_000.0, 3_000.0, 4_000.0), crs=3031)
    path = save_results(tmp_path / "res", acquisitions=ac, scenes=sc, roi=roi,
                        start="2019-09-01", max_dt_days=96)
    return path, ac, sc, roi


def test_tables_survive_intact(saved):
    path, ac, sc, _ = saved
    res = load_results(path)
    pd.testing.assert_frame_equal(res.acquisitions.acquisitions,
                                  ac.acquisitions)
    pd.testing.assert_frame_equal(res.scenes.scenes, sc.scenes)


def test_list_and_date_columns_survive(saved):
    """scene_ids is a list column and date is tz-aware — both are fragile."""
    path, ac, _, _ = saved
    res = load_results(path)
    key = ac.acquisitions.index[0]
    assert res.acquisitions.acquisitions.loc[key, "scene_ids"] == \
        ac.acquisitions.loc[key, "scene_ids"]
    assert res.acquisitions.acquisitions["date"].dt.tz is not None


def test_masks_and_bands_survive(saved):
    path, ac, sc, _ = saved
    res = load_results(path)
    np.testing.assert_array_equal(res.acquisitions.masks, ac.masks)
    np.testing.assert_array_equal(res.scenes.masks, sc.masks)
    np.testing.assert_array_equal(res.scenes.matched_masks, sc.matched_masks)
    assert set(res.acquisitions.band_masks) == set(ac.band_masks)
    for band, m in ac.band_masks.items():
        np.testing.assert_array_equal(res.acquisitions.band_masks[band], m)


def test_the_loaded_object_still_works(saved):
    """mask_for and mask_extent need the grid and stride, not just arrays."""
    path, ac, _, _ = saved
    res = load_results(path)
    key = ac.acquisitions.index[0]
    np.testing.assert_array_equal(res.acquisitions.mask_for(key),
                                  ac.mask_for(key))
    np.testing.assert_array_equal(res.acquisitions.mask_for(key, "short"),
                                  ac.mask_for(key, "short"))
    assert res.acquisitions.mask_extent == ac.mask_extent
    assert res.acquisitions.min_partners == ac.min_partners


def test_roi_and_meta_survive(saved):
    path, _, _, roi = saved
    res = load_results(path)
    assert res.roi == roi                     # frozen dataclass, compares by value
    assert res.meta["start"] == "2019-09-01"
    assert res.meta["max_dt_days"] == 96
    assert "saved_at" in res.meta


def test_either_half_alone(tmp_path):
    pq = _pq()
    sc = scene_clearance(pq)
    res = load_results(save_results(tmp_path / "s.npz", scenes=sc))
    assert res.acquisitions is None and res.roi is None
    assert len(res.scenes.scenes) == len(sc.scenes)

    ac = acquisition_clearance(pq)
    res = load_results(save_results(tmp_path / "a.npz", acquisitions=ac))
    assert res.scenes is None
    assert len(res.acquisitions.acquisitions) == len(ac.acquisitions)


def test_saving_nothing_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="nothing to save"):
        save_results(tmp_path / "x.npz")


def test_mismatched_grids_are_rejected(tmp_path):
    pq = _pq()
    sc = scene_clearance(pq)
    ac = acquisition_clearance(pq)
    ac.grid = ROIGrid(x=np.arange(3) * 120.0, y=np.arange(3) * -120.0, crs=3031)
    with pytest.raises(ValueError, match="different grids"):
        save_results(tmp_path / "x.npz", acquisitions=ac, scenes=sc)


def test_suffix_is_added(tmp_path):
    pq = _pq()
    path = save_results(tmp_path / "noext", scenes=scene_clearance(pq))
    assert path.suffix == ".npz" and path.exists()
