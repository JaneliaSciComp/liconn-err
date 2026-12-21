import numpy as np
import pytest
from scipy import ndimage as ndi

from liconn_err.evidence import EvidenceConfig, expected_edges, sharpest_edges, verdict

CFG = EvidenceConfig()


def test_expected_edges_and_sharpest_edges():
    assert expected_edges(1.0) == 1.0 and expected_edges(0.35) == pytest.approx(0.56)
    assert expected_edges(0.5) == pytest.approx(0.645, abs=0.01)
    img = ndi.gaussian_filter(np.random.default_rng(0).standard_normal((256, 256)), 1.5) * 100 + 500
    assert sharpest_edges(ndi.gaussian_filter(img, 3)) < 0.6 * sharpest_edges(img)


def _blur(scope="tile-local", detail_rel=0.4):
    return {"kind": "blur", "scope": scope, "detail": {"detail_rel": detail_rel}}


def test_blur_verdicts():
    intact = {"edges": {"edge_rel": 1.1, "expected": 0.6}}
    assert verdict(_blur(), intact, CFG)[0] == "tissue"
    real = {"edges": {"edge_rel": 0.55, "expected": 0.6}}
    assert verdict(_blur(), real, CFG)[0] == "acquisition"
    worse = {"overlap": [{"tile": 2, "this": 0.3, "neighbour": 0.9}, {"tile": 3, "this": 0.4, "neighbour": 0.95}]}
    assert verdict(_blur(), worse, CFG)[0] == "acquisition"
    both = {"overlap": [{"tile": 2, "this": 0.5, "neighbour": 0.5}], "edges": {"edge_rel": 0.55, "expected": 0.6}}
    assert verdict(_blur(), both, CFG)[0] == "depth"
    # Across tiles with one-sided blur, "worse than the neighbour" is the field position: both soft is the sample.
    sided = {"overlap": [{"tile": 2, "this": 0.1, "neighbour": 0.4}], "edges": {"edge_rel": 0.5, "expected": 0.5}}
    assert verdict(_blur("sample-wide"), sided, CFG)[0] == "depth"
    assert verdict(_blur(), {}, CFG) is None


def test_z_step_and_jitter_verdicts():
    z = {"kind": "z_step", "detail": {}}
    assert verdict(z, {"overlap": [{"tile": 2, "this": 1.02, "neighbour": 1.0}]}, CFG)[0] == "tissue"
    assert verdict({"kind": "z_step", "detail": {"field_frac": 0.9}}, {}, CFG)[0] == "acquisition"
    assert verdict({"kind": "z_step", "detail": {"field_frac": 0.1}}, {}, CFG)[0] == "tissue"
    # The slice's shift was not its tissue's (Fly-B stack 308): every patch, compared misaligned, decorrelates.
    v = verdict({"kind": "z_step", "detail": {"field_frac": 0.92, "misaligned": True}}, {}, CFG)
    assert v[0] == "unclear" and "not its tissue's" in v[1]
    assert verdict({"kind": "jitter", "detail": {"moving_frac": 0.02}}, {}, CFG)[0] == "acquisition"
    assert verdict({"kind": "jitter", "detail": {"moving_frac": 0.5}}, {}, CFG)[0] == "sample"


def test_mirrored_frame_verdict():
    m = {"neighbour_z": 1, "as_is": 0.02, "neighbours": 0.94,
         "flipped": {"left-right": 0.93, "up-down": 0.01, "rotated 180°": 0.0}}  # fmt: skip
    v = verdict({"kind": "unrelated_frame"}, {"mirror": m}, CFG)
    assert v[0] == "acquisition" and "left-right" in v[1]
    # A symmetric illumination or a smooth field correlates flipped too, but no better than as recorded.
    smooth = {**m, "as_is": 0.85, "flipped": {"left-right": 0.79, "up-down": 0.1, "rotated 180°": 0.0}}
    # Not mirrored: still a frame that matches neither neighbour, so the imaging.
    v = verdict({"kind": "unrelated_frame"}, {"mirror": smooth}, CFG)
    assert v[0] == "acquisition" and "neither" in v[1]
    assert verdict({"kind": "unrelated_frame"}, {}, CFG) is None


def test_overlap_strips_stay_inside_the_tile_under_affine_registrations(tmp_path):
    # A registration that scales by slightly under 1 (with shear, as BigStitcher's affine step can give) puts the
    # translation-based offset past the bounding box's edge: the strip must still start at pixel 0, not before it.
    from pathlib import Path

    from liconn_err.dataset import Dataset, Tile
    from liconn_err.evidence import _strip

    def tile(s, x, scale):
        m = np.eye(4)
        m[0, 0] = m[1, 1] = scale
        m[0, 1], m[0, 3], m[1, 3] = 0.004, x, 0.0
        return Tile(s, str(s), (400, 300, 50), (0.157, 0.157, 1.0), m, "bdv.n5", Path("/x"))

    ds = Dataset(tmp_path / "dataset.xml", {1: tile(1, 1000.0, 0.997), 2: tile(2, 1300.0, 1.0)})
    y0, y1, x0, x1 = _strip(ds, 1, 2, 4.0)
    assert 0 <= y0 < y1 <= 300 / 4 and 0 <= x0 < x1 <= 400 / 4
    assert _strip(ds, 2, 1, 4.0)[2] == 0


def test_budget_reaches_every_problem_before_deepening_any():
    from liconn_err.evidence import EvidenceConfig, pick_events

    events = [{"kind": "blur", "effect": 0.9 - 0.1 * i} for i in range(6)]
    issues = [
        {"kind": "blur", "events": [0, 1, 2], "tiles": [1, 2, 3]},  # across stacks: its worst first, the rest later
        {"kind": "blur", "events": [3, 4], "tiles": [7]},  # one stack: one check
        {"kind": "blur", "events": [5], "tiles": [8]},
    ]
    cfg = EvidenceConfig(events_per_issue=3, max_events=4)
    assert pick_events(issues, events, cfg) == [0, 3, 5, 1], "one per problem in rank order, then the stripe's next"
    assert pick_events(issues, events, EvidenceConfig(max_events=2)) == [0, 3]


def test_without_a_like_for_like_slice_blur_is_inconclusive():
    # Soft in both stacks on the same tissue fits blur and soft tissue alike; only the sharpest edges against the
    # same kind of tissue at normal sharpness can tell, and there is none.
    cfg = EvidenceConfig()
    e = {"kind": "blur", "scope": "multi-tile", "detail": {"detail_rel": 0.4}}
    both = [{"this": 0.4, "neighbour": 0.42}] * 3
    v = verdict(e, {"overlap": both, "edges": {"no_match": True}}, cfg)
    assert v[0] == "unclear" and "no similar tissue" in v[1]
    # Worse than the neighbour on the same tissue needs no reference: still the imaging.
    worse = [{"this": 0.4, "neighbour": 0.95}] * 3
    assert (
        verdict({**e, "scope": "tile-local"}, {"overlap": worse, "edges": {"no_match": True}}, cfg)[0] == "acquisition"
    )


def test_tissue_match_survives_blur_but_not_a_change_of_tissue():
    from scipy.ndimage import gaussian_filter

    from liconn_err.preview import coarse_profile, tissue_distance

    px = 0.63
    rng = np.random.default_rng(1)
    cells = 200 + 400 * gaussian_filter(rng.random((256, 256)), 6 / px) ** 2 * 40  # round cells, no direction
    y, x = np.mgrid[0:256, 0:256]
    tract = 200 + 300 * (1 + np.sin(2 * np.pi * (x + 0.4 * y) * px / 25)) + 20 * rng.random((256, 256))  # fibres
    here = coarse_profile(cells, px)
    assert tissue_distance(here, coarse_profile(gaussian_filter(cells, 2.5 / px), px)) <= 1, "blur: same tissue"
    assert tissue_distance(here, coarse_profile(tract, px)) > 1, "a tract is other tissue"


def test_a_range_detected_again_is_checked_again():
    from liconn_err.evidence import _key

    e = {"kind": "blur", "setup": 3, "z_start": 100, "z_stop": 140, "peak_z": 120, "focus_xy": [10.0, 20.0]}
    assert _key(e) == _key(dict(e))
    for change in ({"z_stop": 150}, {"peak_z": 130}, {"focus_xy": [300.0, 20.0]}):
        assert _key(e | change) != _key(e), change
    assert _key({"kind": "z_step", "setup": 3, "z_start": 5, "z_stop": 5, "peak_z": 5})  # no worst spot
