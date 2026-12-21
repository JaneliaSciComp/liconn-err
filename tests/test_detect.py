from dataclasses import replace

import numpy as np
import pytest

from liconn_err.detect import EVENT_KINDS, DetectConfig, detect, runs

CFG = DetectConfig(short_window=15, long_window=81, min_sustained=8)


def baseline(n=200, seed=0):
    rng = np.random.default_rng(seed)
    noise = lambda s: rng.normal(0, s, n)  # noqa: E731
    return {
        "z": np.arange(n, dtype=float),
        "mean": 450 + noise(3),
        "std": 100 + noise(1),
        "zero_frac": np.zeros(n),
        "sat_frac": np.zeros(n),
        "fg_frac": 0.5 + noise(0.01),
        "hf_ratio": 0.1 + noise(0.003),
        "mf_ratio": 0.4 + noise(0.01),
        "frc_cutoff": 0.12 + noise(0.002),
        "dcts": 0.013 + noise(0.0002),
        "patch_hf": 0.5 + noise(0.01),
        "patch_mf": 2.0 + noise(0.04),
        "patch_dcts": 0.05 + noise(0.0008),
        "shift_y": noise(0.03),
        "shift_x": noise(0.03),
        "ncc1_mid": 0.94 + noise(0.003),
        "ncc1_all": 0.93 + noise(0.003),
        "ncc1_high": 0.7 + noise(0.01),
        "dz_um": 0.55 + noise(0.01),
        "patch_sx": 1.2 + noise(0.02),
        "patch_sy": 0.9 + noise(0.02),
        "patch_an": 0.8 + noise(0.01),
    }


def kinds(events):
    return {e.kind for e in events}


def test_clean_series_has_no_events():
    events, _ = detect(1, baseline(), CFG)
    assert events == []


def test_sustained_blur_stripe():
    m = baseline()
    for k, f in (("patch_hf", 0.35), ("patch_mf", 0.4), ("patch_dcts", 0.7)):
        m[k][80:120] *= f
    events, _ = detect(1, m, CFG)
    blur = [e for e in events if e.kind == "blur"]
    assert len(blur) == 1
    assert blur[0].z_start <= 82 and blur[0].z_stop >= 117
    assert blur[0].detail["sustained"]
    # Blur explains the correlation change; it must not also be reported as discontinuity or z-step.
    assert "discontinuity" not in kinds(events) and "z_step" not in kinds(events)


def test_fine_detail_is_against_the_unflagged_slices():
    from liconn_err.detect import scores

    m = baseline()
    for k, f in (("patch_hf", 0.35), ("patch_mf", 0.4), ("patch_dcts", 0.7)):
        m[k][80:120] *= f
    s = scores(m, CFG)
    rel = s["fine_detail_rel"]
    # Half of the long window around the stripe's middle is blurred: with those slices in its median, the usual
    # level would be the blurred one. Left out, the stripe reads as the 35% it is.
    np.testing.assert_allclose(np.median(rel[90:110]), 0.35, atol=0.03)
    np.testing.assert_allclose(np.median(rel[:70]), 1.0, atol=0.03)
    with np.errstate(divide="ignore", invalid="ignore"):  # no tissue: no usual level for any score
        assert np.isnan(scores(m | {"fg_frac": np.zeros(200)}, CFG)["fine_detail_rel"]).all()


def test_blur_needs_a_visible_loss_of_fine_detail():
    from liconn_err.detect import scores

    m = baseline()
    for k, f in (("patch_hf", 0.88), ("patch_mf", 0.88), ("patch_dcts", 0.97)):
        m[k][100:103] *= f
    # This stack varies by about 2% from slice to slice, so a 12% dip scores over the threshold ...
    assert scores(m, CFG)["blur_short"][100:103].max() > CFG.threshold
    unchecked, _ = detect(1, m, replace(CFG, blur_min_loss=0))
    (dip,) = [e for e in unchecked if e.kind == "blur"]
    assert 0.85 < dip.detail["detail_rel"] < 0.9
    assert 0.85 < dip.detail["mid_rel"] < 0.9  # the mid-size detail the same way: here it fell as much (not blur-like)
    # ... but 88% of the usual fine detail is too little to see: not flagged, and not left out of other scores.
    events, s = detect(1, m, CFG)
    assert "blur" not in kinds(events) and not s["is_blur"].any()


def test_jitter_spike():
    m = baseline()
    m["shift_y"][100], m["shift_y"][101] = 3.0, -3.0
    events, _ = detect(1, m, CFG)
    (j,) = [e for e in events if e.kind == "jitter"]
    assert (j.z_start, j.z_stop) == (100, 101)
    assert j.detail["max_shift_px"] > 2.5


def test_a_shift_the_tissue_did_not_follow_is_not_jitter():
    # The slice's shift followed something else (one bright object in sparse tissue): most tissue patches stayed.
    m = baseline()
    m["shift_y"][100], m["shift_y"][101] = 3.0, -3.0
    m["moving_frac"] = np.zeros(len(m["z"]))
    m["moving_frac"][100] = 0.9
    events, _ = detect(1, m, CFG)
    assert [(e.z_start, e.z_stop) for e in events if e.kind == "jitter"] == [(101, 101)]
    m["moving_frac"][101] = np.nan  # not measured: the shift alone decides
    events, _ = detect(1, m, CFG)
    assert [(e.z_start, e.z_stop) for e in events if e.kind == "jitter"] == [(101, 101)]
    m["moving_frac"][100] = CFG.jitter_max_moving  # half the tissue moved with it: still a shift
    events, _ = detect(1, m, CFG)
    assert [(e.z_start, e.z_stop) for e in events if e.kind == "jitter"] == [(100, 101)]


def test_slices_of_mostly_noise_are_not_measured_between():
    # A few slices of mostly noise or empty space in an otherwise good stack: a shift, a correlation or a spacing
    # between two slices measures the noise there, unless both have at least `min_usable_cov` of their patches tissue.
    def with_event(kind):
        m = baseline()
        if kind == "jitter":
            m["shift_y"][100], m["shift_y"][101] = 3.0, -3.0
        elif kind == "discontinuity":
            m["ncc1_mid"][100] = 0.6
        else:
            m["dz_um"][100] = 1.2
            m["ncc1_mid"][100] = 0.9
        return m

    for kind in ("jitter", "discontinuity", "z_step"):
        m = with_event(kind)
        m["tissue_cov"] = np.ones(200)
        assert kind in kinds(detect(1, m, CFG)[0])  # in a slice of tissue
        m["tissue_cov"][99:103] = CFG.min_usable_cov  # exactly enough
        assert kind in kinds(detect(1, m, CFG)[0])
        m["tissue_cov"][99:103] = 0.2  # mostly noise
        events, s = detect(1, m, CFG)
        assert kind not in kinds(events)
        assert s["valid"][100:103].all()  # still in the stack's tissue, for the scores that are not between slices
        del m["tissue_cov"]  # not measured: the slice-level rules alone decide
        assert kind in kinds(detect(1, m, CFG)[0])
    # Their noise stays out of the baselines too: noisy shifts in 30 slices do not hide a real one.
    m = with_event("jitter")
    m["tissue_cov"] = np.ones(200)
    m["tissue_cov"][130:160] = 0.1
    m["shift_y"][130:160] = np.random.default_rng(1).normal(0, 1.0, 30)
    assert [(e.z_start, e.z_stop) for e in detect(1, m, CFG)[0] if e.kind == "jitter"] == [(100, 101)]


def test_z_step_gap():
    m = baseline()
    m["dz_um"][150] = 1.2
    m["ncc1_mid"][150] = 0.9
    events, _ = detect(1, m, CFG)
    (s,) = [e for e in events if e.kind == "z_step"]
    assert s.peak_z == 150 and s.detail["dz_rel"] > 2


def test_discontinuity_without_blur():
    m = baseline()
    m["ncc1_mid"][60] = 0.6
    events, _ = detect(1, m, CFG)
    assert [e.peak_z for e in events if e.kind == "discontinuity"] == [60]


def test_intensity_drop_and_dropped_frame():
    m = baseline()
    m["mean"][40:43] *= 0.6
    m["std"][170] = 0
    m["zero_frac"][170] = 1
    events, _ = detect(1, m, CFG)
    assert {"intensity", "dropped_frame"} <= kinds(events)


def test_no_tissue_slices_are_ignored():
    m = baseline()
    m["fg_frac"][:30] = 0
    m["patch_hf"][:30] = 0.05
    events, s = detect(1, m, CFG)
    assert not s["valid"][:30].any()
    assert "blur" not in kinds(events)


def test_slices_with_one_or_two_tissue_patches_are_not_scored():
    """With 2 of 40 patches tissue, the patch measures are what those two hold (here aligned fibres): not scored, and
    the slices next to them are a surface (edge_margin). From 4 of 40 a slice is scored."""
    m = baseline(300)
    m["tissue_cov"] = np.ones(300)
    m["tissue_cov"][140:145] = 2 / 40
    m["patch_an"][140:145] = 0.3
    events, s = detect(1, m, CFG)
    assert not s["valid"][100:185].any() and s["valid"][:99].all()
    assert "directional_blur" not in kinds(events)
    m["tissue_cov"][140:145] = 4 / 40
    events, s = detect(1, m, replace(CFG, min_usable_cov=0))
    assert s["valid"].all() and "directional_blur" in kinds(events)
    # ... but a balance of fine detail taken over 4 patches of 40 is not used by default (`min_usable_cov`).
    events, s = detect(1, m, CFG)
    assert s["valid"].all() and "directional_blur" not in kinds(events)


def test_event_kinds_are_known():
    m = baseline()
    m["shift_x"][50] = 5
    events, _ = detect(1, m, CFG)
    assert kinds(events) <= set(EVENT_KINDS)


def test_runs_merges_small_gaps():
    mask = np.zeros(30, bool)
    mask[[2, 3, 6, 20]] = True
    assert runs(mask, merge_gap=2) == [(2, 6), (20, 20)]
    assert runs(mask, merge_gap=0, min_len=2) == [(2, 3)]


def test_tissue_surface_is_masked():
    m = baseline(300)
    m["fg_frac"][250:] = np.linspace(0.5, 0.0, 50)
    m["patch_hf"][255:] *= 0.3
    events, s = detect(1, m, CFG)
    assert not s["valid"][255:].any()
    assert s["valid"][:200].all()
    assert "blur" not in kinds(events)


def test_dropped_frame_does_not_blank_its_neighbourhood():
    m = baseline()
    m["std"][100] = 0
    _, s = detect(1, m, CFG)
    assert not s["valid"][100]
    assert s["valid"][95:100].all() and s["valid"][101:106].all()


def test_small_correlation_dip_is_not_a_discontinuity():
    m = baseline()
    m["ncc1_mid"][60] = 0.92
    events, _ = detect(1, m, CFG)
    assert "discontinuity" not in kinds(events)


def test_low_contrast_stripe_is_not_mistaken_for_missing_tissue():
    m = baseline(300)
    m["fg_frac"][100:160] = 0.22
    for k, f in (("patch_hf", 0.35), ("patch_mf", 0.4), ("patch_dcts", 0.7)):
        m[k][100:160] *= f
    events, s = detect(1, m, DetectConfig(short_window=15, long_window=301, min_sustained=8))
    assert s["valid"][100:160].all()
    assert any(e.kind == "blur" and e.z_start <= 102 and e.z_stop >= 157 for e in events)


def test_unrelated_first_frame_and_mid_stack_frame():
    m = baseline()
    m["ncc1_all"][1] = 0.05  # slice 0 matches nothing: a stale first frame
    m["ncc1_all"][100] = m["ncc1_all"][101] = 0.1  # slice 100 matches neither neighbour
    m["shift_y"][1] = 120.0  # phase correlation on unrelated content returns nonsense
    m["ncc1_mid"][1] = m["ncc1_mid"][100] = m["ncc1_mid"][101] = 0.1
    events, _ = detect(1, m, CFG)
    frames = sorted((e.z_start, e.detail.get("stack_end")) for e in events if e.kind == "unrelated_frame")
    assert frames == [(0, "first"), (100, None)]
    # The unrelated frames explain the shift and correlation drops next to them.
    assert not kinds(events) & {"jitter", "discontinuity", "z_step"}


def test_one_sided_correlation_drop_is_not_an_unrelated_frame():
    m = baseline()
    m["ncc1_all"][100] = 0.1  # the content changes between slices 99 and 100 and stays changed
    events, _ = detect(1, m, CFG)
    assert "unrelated_frame" not in kinds(events)


def test_last_slice_can_stand_out():
    # With the short baseline padded by repeating the end value, the last slice was its own baseline.
    m = baseline()
    m["shift_y"][-1] = 3.0
    events, _ = detect(1, m, CFG)
    (j,) = [e for e in events if e.kind == "jitter"]
    assert j.z_stop == 199


def test_surface_distance_counts_slices_to_where_the_tissue_ends():
    from liconn_err.detect import surface_distance

    m = baseline()
    m["fg_frac"][:20] = 0.0  # no tissue above slice 20
    d = surface_distance(m, 50, 60, CFG)
    assert d == {"to_surface_top": 31, "to_surface_bottom": None}


def test_stripes_and_directional_blur():
    m = baseline()
    m["patch_sx"][60:66] *= 3.0  # a shadow cast along x over six slices
    m["patch_an"][140:146] *= 0.4  # fine detail along x lost: blur along x
    assert "stripes" not in kinds(detect(1, m, CFG)[0]), "off by default: vessel walls do the same"
    events, _ = detect(1, m, replace(CFG, detect_stripes=True))
    (stripes,) = [e for e in events if e.kind == "stripes"]
    assert (stripes.z_start, stripes.z_stop) == (60, 65) and stripes.detail["axis"] == "x"
    assert stripes.detail["rel_change"] > 2.5
    (directional,) = [e for e in events if e.kind == "directional_blur"]
    assert directional.z_start == 140 and directional.detail["softer_along"] == "x"
    assert kinds(events) == {"stripes", "directional_blur"}


def test_ordinary_blur_is_not_directional():
    m = baseline()
    for k, f in (("patch_hf", 0.35), ("patch_mf", 0.4), ("patch_dcts", 0.7)):
        m[k][80:120] *= f
    m["patch_an"][80:120] = 1.0  # strong blur: noise evens out the x/y balance
    events, _ = detect(1, m, CFG)
    assert "directional_blur" not in kinds(events) and "blur" in kinds(events)


def test_local_discontinuity_and_motion_from_patch_columns():
    m = baseline()
    n = m["z"].size
    for k in ("local_dec_patches", "local_motion_patches", "local_dec_row", "local_dec_col", "local_motion_row",
              "local_motion_col", "local_motion_px", "dec_field_frac", "moving_frac"):  # fmt: skip
        m[k] = np.zeros(n)
    m["local_dec_patches"][70] = 3
    m["local_motion_patches"][130] = 2
    m["local_motion_px"][130] = 3.0
    events, _ = detect(1, m, CFG)
    (dec,) = [e for e in events if e.kind == "local_discontinuity"]
    (mov,) = [e for e in events if e.kind == "local_motion"]
    assert dec.z_start == 70 and dec.detail["patches"] == 3
    assert mov.z_start == 130 and mov.detail["shift_px"] == 3.0


def test_unrelated_frames_need_to_be_unusual_for_the_stack():
    from liconn_err.detect import unrelated_frames

    good = np.full(100, 0.92)
    good[40] = good[41] = 0.05  # slice 40 matches neither neighbour
    v = np.ones(100, dtype=bool)
    assert np.flatnonzero(unrelated_frames(good, v, 0.3)).tolist() == [40]
    noise = np.full(100, 0.15)  # dim, noisy slices: every neighbour pair correlates weakly
    noise[40] = noise[41] = 0.13
    assert not unrelated_frames(noise, v, 0.3).any()


def test_events_say_how_much_of_their_slice_was_tissue():
    # `detail.tissue` (the report's tissue filter): the share of patches that were tissue at the worst slice, and
    # for a check between two slices the lower of the two.
    m = baseline()
    m["shift_y"][100], m["shift_y"][101] = 3.0, -3.0
    m["tissue_cov"] = np.ones(200)
    m["tissue_cov"][99:102] = [0.9, 0.8, 0.7]
    jitter = [e for e in detect(1, m, CFG)[0] if e.kind == "jitter"][0]
    assert jitter.detail["tissue"] == pytest.approx(min(m["tissue_cov"][jitter.peak_z - 1 : jitter.peak_z + 1]), abs=1e-3)
    m["feature_cov"] = np.full(200, 0.3)
    assert [e for e in detect(1, m, CFG)[0] if e.kind == "jitter"][0].detail["features"] == pytest.approx(0.3)  # patches with features
    del m["tissue_cov"], m["feature_cov"]
    assert "tissue" not in [e for e in detect(1, m, CFG)[0] if e.kind == "jitter"][0].detail


def test_a_stack_without_the_optional_columns_is_still_detected():
    # One slice, or an analysis without lag correlations, has no ncc1_*, dz_um or sat_frac.
    optional = ("sat_frac", "ncc1_mid", "ncc1_all", "ncc1_high", "dz_um", "patch_sx", "patch_sy", "patch_an")
    m = {k: v for k, v in baseline().items() if k not in optional}
    m["patch_hf"][100:140] *= 0.4
    with np.errstate(all="raise"):
        events, _ = detect(0, m, CFG)
    assert kinds(events) == {"blur"}
