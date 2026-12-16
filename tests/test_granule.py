"""Tests for the granule-direct read path.  No network: granules are built
in memory with h5py and the fetch is replaced."""

import io
import types

import h5py
import numpy as np
import pandas as pd
import pytest

from cloudFreeImages.granule import (
    _nearest_index,
    fetch_granules,
    read_granule,
    read_granules,
)
from cloudFreeImages.quality import (
    QualityParams,
    _Accumulator,
    _CubePlan,
    _score_from_cube,
    _score_from_granules,
    pair_quality,
)
from cloudFreeImages.reference import Reference
from cloudFreeImages.roi import ROI, ROIGrid

FILL = -32767
#: ITS_LIVE cell centres sit 52.5 / 67.5 m off multiples of 120 near PIG.
X0, Y0 = -1_600_027.5, -250_012.5


def make_granule(vx, vy, interp=None, x0=X0, y0=Y0, epsg=3031, three_d=True,
                 scale=None) -> bytes:
    """An in-memory granule shaped like an ITS_LIVE v2 NetCDF."""
    ny, nx = vx.shape
    buf = io.BytesIO()
    with h5py.File(buf, "w") as h:
        h["x"] = x0 + 120.0 * np.arange(nx)
        h["y"] = y0 - 120.0 * np.arange(ny)
        m = h.create_dataset("mapping", data=np.int8(-127))
        m.attrs["spatial_epsg"] = np.int64(epsg)
        for name, arr in (("vx", vx), ("vy", vy)):
            data = arr[None] if three_d else arr
            d = h.create_dataset(name, data=data.astype("int16"))
            d.attrs["_FillValue"] = np.int16(FILL)
            if scale is not None:
                d.attrs["scale_factor"] = np.float32(scale)
        if interp is not None:
            d = h.create_dataset("interp_mask",
                                 data=(interp[None] if three_d else interp).astype("uint8"))
            d.attrs["_FillValue"] = np.uint8(0)
    return buf.getvalue()


def field(ny, nx, seed=0):
    rng = np.random.default_rng(seed)
    vx = rng.integers(-3000, 3000, (ny, nx)).astype("int16")
    vy = rng.integers(-3000, 3000, (ny, nx)).astype("int16")
    return vx, vy


class TestNearestIndex:
    def test_aligned_grid_is_an_exact_shift(self):
        coords = X0 + 120.0 * np.arange(10)
        idx, off = _nearest_index(coords, coords[3:7])
        assert list(idx) == [3, 4, 5, 6]
        assert off == 0.0

    def test_sub_cell_offset_rounds_to_nearest(self):
        coords = X0 + 120.0 * np.arange(10)
        idx, off = _nearest_index(coords, coords[2:4] + 40.0)
        assert list(idx) == [2, 3]
        assert off == pytest.approx(40.0)

    def test_outside_is_minus_one(self):
        coords = X0 + 120.0 * np.arange(5)
        idx, _ = _nearest_index(coords, np.array([X0 - 240.0, X0 + 480.0, X0 + 720.0]))
        assert list(idx) == [-1, 4, -1]

    def test_descending_coordinates(self):
        coords = Y0 - 120.0 * np.arange(6)
        idx, _ = _nearest_index(coords, coords[[5, 1]])
        assert list(idx) == [5, 1]


class TestReadGranule:
    def test_values_fill_and_interp_mask(self):
        vx, vy = field(8, 9)
        vx[1, 1] = FILL
        vy[2, 2] = FILL
        interp = np.zeros((8, 9), dtype="uint8")
        interp[3, 3] = 1
        blob = make_granule(vx, vy, interp)
        x = X0 + 120.0 * np.arange(9)
        y = Y0 - 120.0 * np.arange(8)

        got = read_granule(blob, x, y, epsg=3031)
        expect = np.ones((8, 9), bool)
        expect[1, 1] = expect[2, 2] = expect[3, 3] = False
        np.testing.assert_array_equal(got["valid"], expect)
        np.testing.assert_array_equal(got["vx"][expect], vx[expect].astype("float32"))
        np.testing.assert_array_equal(got["vy"][expect], vy[expect].astype("float32"))
        assert np.isnan(got["vx"][~expect]).all()

    def test_window_is_placed_on_the_target_grid(self):
        """Targets overhang the granule: the overlap lands in the right cells."""
        vx, vy = field(6, 6, seed=1)
        blob = make_granule(vx, vy, np.zeros((6, 6)))
        x = X0 + 120.0 * np.arange(-2, 4)     # two columns west of the granule
        y = Y0 - 120.0 * np.arange(3, 9)      # three rows in, three below it
        got = read_granule(blob, x, y)
        assert not got["valid"][:, :2].any()
        assert not got["valid"][3:].any()
        np.testing.assert_array_equal(got["vx"][:3, 2:], vx[3:6, 0:4])

    def test_two_dimensional_variables(self):
        vx, vy = field(5, 5, seed=2)
        blob = make_granule(vx, vy, three_d=False)
        x = X0 + 120.0 * np.arange(5)
        y = Y0 - 120.0 * np.arange(5)
        got = read_granule(blob, x, y)
        assert got["valid"].all()
        np.testing.assert_array_equal(got["vy"], vy.astype("float32"))

    def test_scale_factor_is_applied(self):
        vx, vy = field(4, 4, seed=3)
        blob = make_granule(vx, vy, scale=0.5)
        x = X0 + 120.0 * np.arange(4)
        y = Y0 - 120.0 * np.arange(4)
        got = read_granule(blob, x, y)
        np.testing.assert_allclose(got["vx"], vx * 0.5)

    def test_other_projection_is_refused(self):
        vx, vy = field(4, 4)
        blob = make_granule(vx, vy, epsg=3413)
        x = X0 + 120.0 * np.arange(4)
        y = Y0 - 120.0 * np.arange(4)
        assert read_granule(blob, x, y, epsg=3031) is None

    def test_no_overlap_is_all_invalid(self):
        vx, vy = field(4, 4)
        blob = make_granule(vx, vy)
        x = X0 + 120.0 * np.arange(100, 104)
        y = Y0 - 120.0 * np.arange(4)
        assert not read_granule(blob, x, y)["valid"].any()


class TestReadGranules:
    def test_missing_and_undecodable_are_reported(self):
        vx, vy = field(4, 4)
        blobs = {"a": make_granule(vx, vy), "c": b"not hdf5"}
        x = X0 + 120.0 * np.arange(4)
        y = Y0 - 120.0 * np.arange(4)
        data, missing = read_granules(blobs, ["a", "b", "c"], x, y, 3031)
        assert data["valid"].shape == (3, 4, 4)
        assert missing == [1, 2]
        assert data["valid"][0].all() and not data["valid"][1:].any()


class TestFetchGranules:
    def test_failures_are_dropped_not_raised(self):
        fs = types.SimpleNamespace(
            cat=lambda paths, batch_size, on_error: {
                "b/ok.nc": b"data", "b/bad.nc": FileNotFoundError("gone")})
        assert fetch_granules(["b/ok.nc", "b/bad.nc"], fs=fs) == {"b/ok.nc": b"data"}

    def test_empty(self):
        assert fetch_granules([]) == {}


# ------------------------------------------------------------------ #
# The granule path must reproduce the cube path exactly               #
# ------------------------------------------------------------------ #

NY, NX = 20, 30          # ROI grid
SPLIT = 14               # two cubes tile the ROI: columns [0, 14) and [14, 30)
N_PAIRS = 4


def _world():
    """Two cubes tiling an ROI, sharing one granule, plus the granule files."""
    grid = ROIGrid(x=X0 + 120.0 * np.arange(NX), y=Y0 - 120.0 * np.arange(NY), crs=3031)
    rng = np.random.default_rng(7)
    ref_vx = np.full((NY, NX), 1000.0, dtype="float32")
    ref_vy = np.full((NY, NX), -500.0, dtype="float32")

    # Full-ROI truth per granule, as a granule would hold it (with margin).
    names = [f"G{k}" for k in range(N_PAIRS)]
    truth, blobs = {}, {}
    for k, g in enumerate(names):
        pad = 3
        vx = (1000 + rng.normal(0, 20, (NY + 2 * pad, NX + 2 * pad))).astype("int16")
        vy = (-500 + rng.normal(0, 20, (NY + 2 * pad, NX + 2 * pad))).astype("int16")
        vx[rng.random(vx.shape) < 0.2] = FILL
        vx[pad + 5:pad + 9, pad + 5:pad + 9] += 2000        # a clump of bad matches
        interp = (rng.random(vx.shape) < 0.1).astype("uint8")
        blobs[f"bucket/{g}"] = make_granule(vx, vy, interp,
                                            x0=X0 - pad * 120.0, y0=Y0 + pad * 120.0)
        core = (slice(pad, pad + NY), slice(pad, pad + NX))
        ok = (vx[core] != FILL) & (vy[core] != FILL) & (interp[core] != 1)
        truth[g] = {"vx": np.where(ok, vx[core], np.nan).astype("float32"),
                    "vy": np.where(ok, vy[core], np.nan).astype("float32"),
                    "valid": ok}

    class FakeCube:
        def __init__(self, name, c0, c1):
            self.ref = types.SimpleNamespace(name=name)
            self.c0 = c0

        def read_layers(self, layers, xs, ys):
            gs = [self.layer_names[i] for i in layers]
            cols = slice(self.c0 + xs.start, self.c0 + xs.stop)
            return {key: np.stack([truth[g][key][ys, cols] for g in gs])
                    for key in ("vx", "vy", "valid")}

    def table(gs, layers):
        return pd.DataFrame({
            "granule": gs,
            "granule_url": [f"https://its-live-data.s3.amazonaws.com/x/{g}" for g in gs],
            "layer": layers,
            "scene_1": gs, "scene_2": gs, "platform_1": "LC08", "platform_2": "LC08",
            "date_1": pd.Timestamp("2019-10-01"), "date_2": pd.Timestamp("2019-10-17"),
            "mid_date": pd.Timestamp("2019-10-09"), "date_dt": 16.0,
        })

    def reference(c0, c1):
        n = c1 - c0
        return Reference(
            years=np.array([2019]),
            vx=ref_vx[None, :, c0:c1], vy=ref_vy[None, :, c0:c1],
            vx0=ref_vx[:, c0:c1], vy0=ref_vy[:, c0:c1],
            v0=np.hypot(ref_vx, ref_vy)[:, c0:c1], amp=np.full((NY, n), 5.0))

    plans_spec = [("west", 0, SPLIT, names[:3]), ("east", SPLIT, NX, names[1:])]
    return grid, blobs, FakeCube, table, reference, plans_spec


def _run(source, drop=()):
    grid, blobs, FakeCube, table, reference, spec = _world()
    params = QualityParams()
    state = _Accumulator(mask_shape=(NY // 2, NX // 2), stride=2)
    plans = []
    for name, c0, c1, gs in spec:
        cube = FakeCube(name, c0, c1)
        cube.layer_names = gs
        sel = table(gs, list(range(len(gs))))
        pos = state.register(sel, name)
        plans.append(_CubePlan(cube, slice(0, c1 - c0), slice(0, NY), c0, 0,
                               sel, reference(c0, c1), pos))
    fetched = []
    if source == "cube":
        for plan in plans:
            _score_from_cube(plan, params, state, 1.5e9, progress=False)
    else:
        def fetch(paths):
            fetched.append(list(paths))
            return {p: blobs[p.replace("its-live-data/x/", "bucket/")]
                    for p in paths if p.rsplit("/", 1)[-1] not in drop}
        _score_from_granules(plans, grid, params, state, memory_budget=grid.size * 58 * 2,
                             progress=False, fetch=fetch)
    return state.finish(grid, params), fetched


class TestGranulePathMatchesCube:
    def test_identical_result(self):
        cube, _ = _run("cube")
        gran, fetched = _run("granules")
        pd.testing.assert_frame_equal(cube.pairs, gran.pairs)
        np.testing.assert_array_equal(cube.masks, gran.masks)
        np.testing.assert_array_equal(cube.valid_masks, gran.valid_masks)
        # The world is built so the tests actually bite.
        assert 0 < gran.pairs["credibility"].min() < 1
        assert gran.valid_masks.any(axis=0)[:, SPLIT // 2:].any()

    def test_shared_granule_is_fetched_once(self):
        _, fetched = _run("granules")
        names = [p.rsplit("/", 1)[-1] for batch in fetched for p in batch]
        assert sorted(names) == ["G0", "G1", "G2", "G3"]

    def test_batches_respect_the_budget(self):
        """A budget worth two granules splits the four into two fetches."""
        _, fetched = _run("granules")
        assert [len(b) for b in fetched] == [2, 2]

    def test_unfetchable_granule_falls_back_to_the_cube(self):
        cube, _ = _run("cube")
        gran, _ = _run("granules", drop={"G1"})
        pd.testing.assert_frame_equal(cube.pairs, gran.pairs)
        np.testing.assert_array_equal(cube.masks, gran.masks)


class TestGranuleBatch:
    def test_bigger_roi_means_smaller_batches(self):
        from cloudFreeImages.quality import _granule_batch
        assert _granule_batch(1_000_000, 1.5e9) < _granule_batch(10_000, 1.5e9)

    def test_bounds(self):
        from cloudFreeImages.quality import _MAX_GRANULE_BATCH, _granule_batch
        assert _granule_batch(10 ** 9, 1.5e9) == 1
        assert _granule_batch(1, 1.5e9) == _MAX_GRANULE_BATCH


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="source"):
        pair_quality(ROI(bbox=(0, 0, 1000, 1000)), source="zarr", cubes=[])
