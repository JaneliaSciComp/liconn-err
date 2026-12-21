import threading

import numpy as np
import pytest
from conftest import DETECT_CFG as CFG
from conftest import isotropic_field

from liconn_err.analyzer import patch_grid, summarize_patches, tissue_patches
from liconn_err.detect import DetectConfig
from liconn_err.qc import (
    CHANNELS,
    DISPLAY,
    READOUT_STEP,
    Grid,
    QCVolume,
    TileGeometry,
    blur_region,
    lateral_median,
    patch_blur_scores,
    patch_summaries,
    tissue_mask,
)


def test_patch_grid_covers_image_and_marks_lumen():
    rng = np.random.default_rng(0)
    img = rng.poisson(isotropic_field((256, 384), seed=1)).astype(np.float32)
    img[:128, :128] = 60  # dark, flat-ish lumen
    g = patch_grid(img, 128)
    assert g["hf"].shape == g["mean"].shape == (2, 3)
    keep = tissue_patches(g)
    assert not keep[0, 0] and keep[1:, :].all()
    s = summarize_patches(g)
    hf, frac = s["patch_hf"], s["patch_frac"]
    assert frac == pytest.approx(5 / 6)
    assert hf == pytest.approx(np.median(g["hf"][keep]))


def test_noise_alone_is_not_tissue_however_bright():
    """Noise spreads its power over every frequency (fine/coarse ratio 5-30), tissue puts it at coarse scales: a patch
    of noise as bright as the tissue beside it, or brighter, is not tissue (the fly data's background reaches the
    tissue floor)."""
    rng = np.random.default_rng(0)
    img = rng.poisson(isotropic_field((256, 384), seed=1)).astype(np.float32)
    img[128:, 256:] = rng.poisson(900, (128, 128))  # noise, at the tissue's brightest
    g = patch_grid(img, 128)
    assert g["hf"][1, 2] > 5 and np.nanmax(np.delete(g["hf"].ravel(), 5)) < 1
    keep = tissue_patches(g)
    assert not keep[1, 2] and keep.sum() == 5
    grids = {k: v[None] for k, v in g.items()}
    assert not tissue_mask(grids, floor=100)[0, 1, 2]
    assert patch_summaries(grids, floor_min=100)["tissue_cov"][0] == pytest.approx(5 / 6)


PATCH_CFG = DetectConfig(short_window=15, long_window=301)
SOFTER = {"hf": 0.35, "mf": 0.4, "dcts": 0.7}


def _patch_grids(n, rows, cols, seed):
    rng = np.random.default_rng(seed)
    return {
        "hf": 0.5 + rng.normal(0, 0.01, (n, rows, cols)),
        "mf": 2.0 + rng.normal(0, 0.04, (n, rows, cols)),
        "dcts": 0.05 + rng.normal(0, 0.0008, (n, rows, cols)),
        "mean": np.full((n, rows, cols), 500.0),
    }


def test_patch_blur_scores_flag_a_region_that_goes_soft():
    grids = _patch_grids(300, 3, 4, seed=1)
    for k, f in SOFTER.items():
        grids[k][100:140, :, 2:] *= f
    s = patch_blur_scores(grids, np.ones(300, bool), PATCH_CFG)
    assert np.nanmin(s[105:135, :, 2:]) > 4
    assert np.nanmax(s[105:135, :, :2]) < 3
    assert np.nanmax(s[:90]) < 3


def test_patch_blur_scores_ignore_one_odd_patch_unless_unpooled():
    grids = _patch_grids(300, 2, 3, seed=2)
    for k, f in SOFTER.items():
        grids[k][100:140, 1, 2] *= f
    alone = patch_blur_scores(grids, np.ones(300, bool), PATCH_CFG, radius=0)
    assert np.nanmin(alone[105:135, 1, 2]) > 4
    pooled = patch_blur_scores(grids, np.ones(300, bool), PATCH_CFG)
    assert np.nanmax(pooled[105:135]) < 3


def test_lateral_median_keeps_gaps():
    a = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    a[0, 0, 0] = np.nan
    m = lateral_median(a)
    assert np.isnan(m[0, 0, 0])
    assert m[0, 1, 1] == np.median([1, 2, 4, 5, 6, 8, 9, 10])
    assert m[0, 2, 3] == np.median([6, 7, 10, 11])
    assert lateral_median(a, radius=0) is a


def test_tissue_mask_adds_the_tile_floor_to_the_per_slice_rule():
    grids = _patch_grids(20, 3, 4, seed=3)
    grids["mean"] = np.random.default_rng(4).uniform(400, 600, (20, 3, 4))  # tissue throughout
    grids["hf"][5, 1, 1] = np.nan
    per_slice = np.stack([tissue_patches({"hf": grids["hf"][i], "mean": grids["mean"][i]}) for i in range(20)])
    np.testing.assert_array_equal(tissue_mask(grids), per_slice)
    # A tilted surface: slices 15-19 are mostly empty (background ~100). The per-slice rule, relative to each
    # slice's median, keeps their empty patches; the tile's floor does not.
    grids["mean"][15:, :, 1:] = 100.0
    per_slice = np.stack([tissue_patches({"hf": grids["hf"][i], "mean": grids["mean"][i]}) for i in range(20)])
    mask = tissue_mask(grids)
    assert per_slice[15:, :, 1:].all() and not mask[15:, :, 1:].any()
    assert mask[15:, :, 0].all()
    cov = patch_summaries(grids)["tissue_cov"]
    np.testing.assert_allclose(cov[15:], 0.25) and np.testing.assert_allclose(cov[:15], 1.0)


def test_blur_region_is_the_lit_area_around_the_worst_patch():
    s = np.zeros((5, 6))
    s[1:3, 2:5] = 3.0
    s[2, 3] = 7.0
    s[4, 0] = 2.5  # lit, but not connected
    s[0, 0] = np.nan
    (iy, ix), box = blur_region(s, 2.0)
    assert (iy, ix) == (2, 3) and box == (1, 2, 3, 5)
    (iy, ix), box = blur_region(np.where(s > 5, 1.5, 0.0), 2.0)  # nothing lit: the worst patch and its neighbours
    assert (iy, ix) == (2, 3) and box == (1, 2, 4, 5)
    assert blur_region(np.full((2, 2), np.nan), 2.0) is None


def _hand_built_volume():
    """Two tiles overlapping in x; 2x2 patches of 64 px each (tile 128x128 px), 10 slices."""
    vol = QCVolume.__new__(QCVolume)
    vol.tiles = {
        1: TileGeometry(1, (0.0, 0.0, 0.0), (128, 128), 1.0, 64.0, 0, 10),
        2: TileGeometry(2, (96.0, 0.0, 5.0), (128, 128), 1.0, 64.0, 0, 10),
    }
    vol.grid = Grid(origin=(0.0, 0.0, 0.0), cell=(1.0, 64.0, 64.0), shape=(15, 2, 4))
    blur1 = np.zeros((10, 2, 2), np.float32)
    blur1[3, 0, 1] = 5.0  # tile 1, slice 3, top-right patch
    blur2 = np.zeros((10, 2, 2), np.float32)
    blur2[0, 1, 0] = 7.0  # tile 2, slice 0 (world z 5), bottom-left patch
    jitter = {1: np.zeros(10, np.float32), 2: np.zeros(10, np.float32)}
    jitter[1][2] = 1.5
    vol._scores = {s: {"blur": b} | dict.fromkeys(CHANNELS[1:], jitter[s]) for s, b in ((1, blur1), (2, blur2))}
    vol._locks = {1: threading.Lock(), 2: threading.Lock()}
    return vol


def test_fill_places_patches_in_world_cells():
    vol = _hand_built_volume()
    full = vol.fill("blur", (0, 0, 0), (15, 2, 4))
    assert full.shape == (15, 2, 4)
    # Tile 1's patch (row 0, col 1) covers x 64-128 -> world cell x=1.
    assert full[3, 0, 1] == 5.0
    # Tile 2 starts at x 96: cell x=2 (centre 160) is its local x 64 -> col 1; cell x=1 (centre 96) is col 0.
    assert full[5, 1, 1] == 7.0
    assert full[5, 1, 2] == 0.0
    assert np.count_nonzero(full) == 2


def test_fill_broadcasts_slice_scores_and_is_box_consistent():
    vol = _hand_built_volume()
    full = vol.fill("jitter", (0, 0, 0), (15, 2, 4))
    assert (full[2, :, :2] == 1.5).all() and (full[2, :, 3] == 0).all()
    np.testing.assert_array_equal(vol.fill("jitter", (1, 1, 1), (4, 2, 3)), full[1:4, 1:2, 1:3])
    with pytest.raises(KeyError):
        vol.fill("nope", (0, 0, 0), (1, 1, 1))


def test_volume_from_analysis(analyzed):
    _, out = analyzed
    vol = QCVolume(out, CFG)
    assert vol.setups == [100, 101, 102]
    assert vol.grid.origin == (0.0, 0.0, 0.0)
    assert vol.grid.cell == (1.0, 128.0, 128.0)
    assert vol.grid.shape == (160, 1, 3)  # tiles span x 0-352 in 128 px cells
    blur = vol.fill("blur", (0, 0, 0), vol.grid.shape)
    assert (blur[65:85, 0, :] > 3).all(), "stripe in every tile"
    assert blur[122:138, 0, 2].min() > 3 and blur[122:138, 0, 0].max() < 3, "focus failure only in tile 102"
    jitter = vol.fill("jitter", (0, 0, 0), vol.grid.shape)
    # um: the 5/-4 px jump at the synthetic 0.157 um pixels is about 1 um
    assert jitter[40, 0, 0] > 0.8 and jitter[40, 0, 2] < DISPLAY["jitter"][0], (
        "other tiles stay below the display floor"
    )
    assert vol.event_box(102, 120, 139) == [224.0, 0.0, 120.0, 352.0, 128.0, 140.0]


def test_every_report_chart_has_a_volume_with_its_values_and_range(analyzed):
    from liconn_err import report as report_mod
    from liconn_err.qc import PANEL_CHANNELS

    _, out = analyzed
    assert {key for key, *_ in report_mod.PANELS} == set(PANEL_CHANNELS)
    for key, _, _, floor, cap, _ in report_mod.PANELS:
        assert PANEL_CHANNELS[key] in CHANNELS and DISPLAY[PANEL_CHANNELS[key]] == (floor, cap)
    # The cross-tile volume holds the report chart's values, slice by slice.
    rep = report_mod.prepare(out, CFG)
    vol = QCVolume(out, CFG)
    heat = rep["heat"]
    for i, s in enumerate(int(x) for x in heat["setups"]):
        g = vol.tiles[s]
        a0 = rep["z_ranges"][s][0] + rep["offsets"][s]
        want = heat["blur_cross_tile"][i][a0 : a0 + g.n]
        np.testing.assert_allclose(vol.tile_scores(s)["blur_cross"], want, rtol=1e-5, equal_nan=True)


def test_flagged_numbers_cover_footprints_and_the_lowest_wins_in_overlaps():
    vol = _hand_built_volume()  # tile 2 starts at x 96 (overlap: grid column 1) and world z 5
    ids = {1: np.zeros(10, np.uint32), 2: np.zeros(10, np.uint32)}
    ids[1][2:4] = 3
    ids[1][5] = 4
    ids[2][0:2] = 1  # world z 5-6
    full = vol.fill_ids(ids, (0, 0, 0), (15, 2, 4))
    assert full.dtype == np.uint32
    np.testing.assert_array_equal(full[2, 0], [3, 3, 0, 0])  # tile 1 only
    np.testing.assert_array_equal(full[5, 1], [4, 1, 1, 0])  # tile 1's 4 meets tile 2's 1 in the overlap
    np.testing.assert_array_equal(full[6, 0], [0, 1, 1, 0])
    assert not full[10:].any()


def test_written_volumes_match_the_served_ones(analyzed):
    import json

    import tensorstore as ts

    from liconn_err.qc import volume_path, write_volumes

    _, out = analyzed
    vol = QCVolume(out, CFG)
    written = write_volumes(vol)
    assert set(written) == set(CHANNELS)
    for channel in ("blur", "jitter", "blur_cross"):
        group = volume_path(out, channel)
        meta = json.loads((group / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
        (dataset,) = meta["datasets"]
        transforms = {t["type"]: t for t in dataset["coordinateTransformations"]}
        assert dataset["path"] == "s0" and transforms["scale"]["scale"] == list(vol.grid.cell)
        assert transforms["translation"]["translation"] == list(vol.grid.origin)
        stored = (
            ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(group / "s0")}})
            .result()
            .read()
            .result()
        )
        np.testing.assert_array_equal(stored, vol.fill(channel, (0, 0, 0), vol.grid.shape))


def test_local_summaries_find_a_region_that_stops_matching_or_moves():
    from liconn_err.qc import local_summaries

    n, rows, cols = 80, 4, 6
    rng = np.random.default_rng(0)
    g = {
        "mean": np.full((n, rows, cols), 500.0),
        "hf": 0.3 + rng.normal(0, 0.005, (n, rows, cols)),
        "nc": 0.9 + rng.normal(0, 0.01, (n, rows, cols)),
        "ly": rng.normal(0, 0.2, (n, rows, cols)),
        "lx": rng.normal(0, 0.2, (n, rows, cols)),
    }
    g["nc"][40, 1, 2:4] = 0.1  # two patches stop matching
    g["ly"][60, 2:4, 0] = 3.5  # two patches move on their own
    g["nc"][70] = 0.6  # every patch decorrelates: field-wide (a stage step)
    keep = np.ones((n, rows, cols), bool)
    s = local_summaries(g, keep)
    assert s["local_dec_patches"][40] == 2 and (s["local_dec_row"][40], s["local_dec_col"][40]) == (1, 2.5)
    assert s["local_dec_patches"][39] == 0 and s["local_dec_patches"][70] == 0, "field-wide is not local"
    assert s["local_motion_patches"][60] == 2 and s["local_motion_px"][60] == pytest.approx(3.5, abs=0.3)
    assert s["dec_field_frac"][70] > 0.9 and s["dec_field_frac"][40] < 0.2


def test_patches_too_far_off_to_measure_did_not_move_with_the_slice():
    # Fly-B stack 308: the slice's shift followed one bright object, so the tissue patches, lined up after undoing
    # that shift, were 15 px off: beyond analyzer.patch_pairs' 8 px, their own shift is NaN. They did not move with the
    # slice; counted out, the one patch left made it look like the whole image moved.
    from liconn_err.qc import local_summaries

    n, rows, cols = 20, 4, 6
    g = {"mean": np.full((n, rows, cols), 500.0), "hf": np.full((n, rows, cols), 0.3),
         "nc": np.full((n, rows, cols), 0.9), "ly": np.zeros((n, rows, cols)), "lx": np.zeros((n, rows, cols))}  # fmt: skip
    g["ly"][10], g["lx"][10] = np.nan, np.nan  # every patch too far off to measure ...
    g["ly"][10, 0, 0], g["lx"][10, 0, 0] = 0.1, 0.0  # ... but one, on the object
    g["ly"][12, :, :2] = 3.0  # a third of the patches moved on their own
    g["nc"][15] = np.nan  # no patch compared (the previous slice was flat)
    s = local_summaries(g, np.ones((n, rows, cols), bool))
    assert s["moving_frac"][10] == pytest.approx(23 / 24) and s["moving_frac"][5] == 0
    assert s["moving_frac"][12] == pytest.approx(1 / 3) and np.isnan(s["moving_frac"][15])


def test_one_sided_sharpness_ignores_empty_patches():
    # Most of the slice empty: the slice-relative test alone keeps the empty patches, whose noise reads as fine
    # detail (a fly stack's empty third came out 133x "sharper" than its tissue third).
    from liconn_err.qc import field_gradient

    mean = np.full((4, 3, 6), 500.0)
    hf = np.full((4, 3, 6), 0.1)
    mean[:, :, :4], hf[:, :, :4] = 210.0, 10.0
    g = field_gradient({"hf": hf, "mean": mean}, floor=400.0)
    assert np.isnan(g["x"]).all(), "no tissue on the left: no comparison"


def test_an_empty_stack_takes_the_datasets_tissue_floor():
    from liconn_err.qc import tile_floor, tissue_floor

    empty = np.random.default_rng(0).normal(207, 3, (50, 5, 8))  # background only, as a fly stack's
    assert tissue_floor(empty) < 150, "no brightness split: a share of its own median, under its background"
    assert tile_floor(empty, 271.0) == 271.0 and tile_floor(empty) == tissue_floor(empty)


def test_volume_values_print_short_in_the_viewer():
    vol = _hand_built_volume()
    vol._scores[1]["intensity"] = np.full(10, 0.4518925, np.float32)
    vol._scores[1]["blur_cross"] = np.full(10, 3.4076717, np.float32)
    assert set(READOUT_STEP) == set(CHANNELS)
    for channel, want in (("intensity", "0.5"), ("blur_cross", "3.5")):
        got = vol.fill(channel, (0, 0, 0), (15, 2, 4))
        assert got.dtype == np.float32
        assert repr(float(got.max())) == want  # as JavaScript prints the float32 value


def test_features_follow_the_mid_band_contrast_not_the_ratio():
    # `fs` (mid band over the noise floor) decides when a tile has it; without it the old mid/coarse ratio does.
    n, rows, cols = 3, 2, 2
    grids = {
        "z": np.arange(n), "mean": np.full((n, rows, cols), 100.0), "hf": np.full((n, rows, cols), 0.3),
        "mf": np.full((n, rows, cols), 0.05),  # the ratio says smooth
        "fs": np.full((n, rows, cols), 100.0),  # the spectrum says cells
    }
    assert np.allclose(patch_summaries(grids, floor_min=1.0)["feature_cov"], 1.0)
    del grids["fs"]
    assert np.allclose(patch_summaries(grids, floor_min=1.0)["feature_cov"], 0.0)


def test_patch_grid_tells_structure_from_a_smooth_glow():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:128, :128]
    glow = 500 + 3 * x + 2 * y + rng.normal(0, 1, (128, 128))  # a gradient with noise: nothing in the mid sizes
    cells = 500 + 60 * np.sin(2 * np.pi * 0.1 * x) * np.cos(2 * np.pi * 0.08 * y) + rng.normal(0, 1, (128, 128))
    assert patch_grid(glow.astype(np.float32), 128)["fs"][0, 0] < 10
    assert patch_grid(cells.astype(np.float32), 128)["fs"][0, 0] > 100


def test_feature_measure_survives_coarse_pixels():
    # From pixels of about 0.9 um the high band ends at 0.5 cycles/px, which left `fs` no noise band: NaN everywhere.
    from liconn_err.analyzer import AnalyzerConfig

    rng = np.random.default_rng(0)
    y, x = np.mgrid[:128, :128]
    glow = (500 + 3 * x + 2 * y + rng.normal(0, 1, (128, 128))).astype(np.float32)
    cells = (500 + 60 * np.sin(2 * np.pi * 0.1 * x) * np.cos(2 * np.pi * 0.08 * y) + rng.normal(0, 1, (128, 128))).astype(np.float32)
    for px in (0.9, 1.256):
        bands = AnalyzerConfig(pixel_size_um=px).resolved().bands
        assert patch_grid(glow, 128, bands)["fs"][0, 0] < 10
        assert patch_grid(cells, 128, bands)["fs"][0, 0] > 100
    # Where no mid band is left under the noise band the measure is NaN, and the features share falls back to `mf`.
    assert np.isnan(patch_grid(cells, 128, AnalyzerConfig(pixel_size_um=8.0).resolved().bands)["fs"]).all()
