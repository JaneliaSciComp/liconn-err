import numpy as np

from liconn_err.attribution import attribute, global_z_offsets, tile_findings
from liconn_err.detect import Event

TILES = [1, 2, 3, 4, 5]
Z_RANGES = dict.fromkeys(TILES, (0, 999))
OFFSETS = {1: 0, 2: 3, 3: 0, 4: -2, 5: 1}
NEIGHBORS = {1: [2], 2: [1, 3], 3: [2, 4], 4: [3, 5], 5: [4]}


def ev(setup, a, b, kind="blur"):
    return Event(kind, setup, a, b, (a + b) // 2, 5.0)


def test_same_depth_across_tiles_is_sample_wide_prep():
    events = [ev(s, 300 - OFFSETS[s], 400 - OFFSETS[s]) for s in (1, 2, 3, 4)]
    attribute(events, Z_RANGES, OFFSETS, NEIGHBORS)
    assert {e.scope for e in events} == {"sample-wide"}
    assert "sample preparation" in events[0].likely_source
    assert events[0].evidence["fraction_affected"] == 0.8


def test_single_tile_blur_is_a_focus_problem_hedged_by_its_effect():
    events = [ev(3, 500, 520), ev(1, 100, 110, "jitter")]
    attribute(events, Z_RANGES, OFFSETS, NEIGHBORS)
    assert events[0].scope == "tile-local"
    assert "possible focus problem" in events[0].likely_source  # effect size unknown
    for rel, words in ((0.3, "focus failure"), (0.6, "possible focus problem"), (0.9, "likely tissue content")):
        e = ev(3, 500, 520)
        e.detail = {"detail_rel": rel}
        attribute([e], Z_RANGES, OFFSETS, NEIGHBORS)
        assert words in e.likely_source


def test_single_slice_z_step_is_unconfirmed():
    e = ev(2, 700, 700, "z_step")
    e.detail = {"n_slices": 1}
    attribute([e], Z_RANGES, OFFSETS, NEIGHBORS)
    assert "unconfirmed" in e.likely_source and "frames 699 and 700" in e.likely_source


def test_connected_minority_of_tiles_is_multi_tile_prep():
    tiles = list(range(1, 11))
    ranges = dict.fromkeys(tiles, (0, 999))
    offsets = dict.fromkeys(tiles, 0)
    chain = {t: [n for n in (t - 1, t + 1) if n in ranges] for t in tiles}
    events = [ev(s, 300, 400) for s in (2, 3, 4)] + [ev(9, 300, 400)]
    attribute(events, ranges, offsets, chain)
    assert [e.scope for e in events] == ["multi-tile"] * 3 + ["tile-local"]
    assert "sample preparation" in events[0].likely_source
    assert events[0].evidence["connected_tiles"] == [2, 3, 4]


def test_neighbouring_tiles_are_regional():
    events = [ev(1, 200, 220), ev(2, 205, 215)]
    attribute(events, Z_RANGES, OFFSETS, NEIGHBORS)
    assert events[0].scope == "regional"
    assert events[0].evidence["neighbors_affected"] == [2]


def test_single_tile_analysis_is_undetermined():
    events = [ev(1, 10, 20)]
    attribute(events, {1: (0, 99)}, {1: 0}, {1: []})
    assert events[0].scope == "undetermined"


def test_global_z_offsets_relative_to_shallowest():
    assert global_z_offsets({1: 1855.6, 2: 1857.4, 3: 1850.0}) == {1: 6, 2: 7, 3: 0}
    assert global_z_offsets({1: 8.0, 2: 0.0}, z_factor=4) == {1: 2, 2: 0}


def _metrics(n, rng, hf=0.5, dz=0.55):
    return {
        "patch_hf": hf + rng.normal(0, 0.01, n),
        "patch_mf": 2.0 + rng.normal(0, 0.04, n),
        "patch_dcts": 0.05 + rng.normal(0, 0.0008, n),
        "dz_um": dz + rng.normal(0, 0.01, n),
    }


def test_tile_findings_flag_whole_tile_blur_and_z_step():
    rng = np.random.default_rng(0)
    n = 300
    metrics = {s: _metrics(n, rng) for s in TILES}
    metrics[4] = _metrics(n, rng, hf=0.2)
    metrics[4]["patch_mf"] *= 0.5
    metrics[4]["patch_dcts"] *= 0.7
    metrics[2] = _metrics(n, rng, dz=0.8)
    valid = {s: np.ones(n, bool) for s in TILES}
    ranges = dict.fromkeys(TILES, (0, n - 1))
    findings, heat = tile_findings(metrics, valid, dict.fromkeys(TILES, 0), ranges)
    got = {(f["kind"], f["setup"]) for f in findings}
    assert got == {("tile_blur", 4), ("tile_z_step", 2)}
    assert heat["blur_cross_tile"].shape == (5, n)


def test_blur_next_to_the_tissue_surface_is_labelled_as_such():
    near = ev(3, 900, 920)
    near.detail = {"to_surface_top": None, "to_surface_bottom": 50}
    far = ev(1, 500, 520)
    far.detail = {"to_surface_top": 400, "to_surface_bottom": 300}
    attribute([near, far], Z_RANGES, OFFSETS, NEIGHBORS)
    assert near.evidence["at_surface"] == "bottom" and "tissue surface" in near.likely_source
    assert "at_surface" not in far.evidence and "focus" in far.likely_source


def test_likely_source_follows_the_verdict():
    from liconn_err.attribution import verdict_source

    assert "not a stage step" in verdict_source("z_step", "tissue", "z-stage step error during this stack")
    assert "not the stage" in verdict_source("jitter", "sample", "stage jitter")
    assert verdict_source("blur", "acquisition", "this stack's optics") == "this stack's optics"
    assert verdict_source("blur", None, "this stack's optics") == "this stack's optics"


def test_blank_slices_where_no_stack_has_tissue_are_still_sample_wide():
    # Five stacks each start with a blank slice in empty space: no stack has tissue there, yet all five show it.
    events = [ev(s, 0, 0, "dropped_frame") for s in TILES]
    tissue = {s: np.r_[np.zeros(50, dtype=bool), np.ones(950, dtype=bool)] for s in TILES}
    attribute(events, Z_RANGES, dict.fromkeys(TILES, 0), NEIGHBORS, tissue=tissue)
    assert {e.scope for e in events} == {"sample-wide"}
    assert events[0].evidence["tiles_covering"] == 5 and events[0].evidence["fraction_affected"] == 1.0


def test_a_problem_measured_on_a_mostly_empty_or_hazy_slice_is_faint():
    from liconn_err.attribution import thin, tier

    assert thin("blur", 1.0, 0.9) is None and thin("blur", None, None) is None
    assert "20% of the slice is tissue" in thin("blur", 0.2, 0.9)
    assert "7% of the slice has structure" in thin("jitter", 1.0, 0.07)
    # Bad slices are wrong whatever they show, and seams have no such figure.
    assert thin("unrelated_frame", 0.1, 0.0) is None and thin("seam", 0.1, 0.0) is None
    assert tier("blur", 0.9, 500)[0] == "major"
    assert tier("blur", 0.9, 500, thin=thin("blur", 0.2, 0.9)) == ("unjudged", thin("blur", 0.2, 0.9))
