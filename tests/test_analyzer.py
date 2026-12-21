from dataclasses import replace

import numpy as np
import pytest
from conftest import SYNTH_ANALYZER, isotropic_field, noisy
from scipy import ndimage as ndi

from liconn_err.analyzer import AnalyzerConfig, SliceAnalyzer, otsu_threshold


@pytest.fixture(scope="module")
def vol():
    return isotropic_field((60, 192, 192), seed=2)


def run(stack, **kw):
    # Pixel-defined test fields at 1 um per pixel, with the level-2 pixel settings (conftest.SYNTH_ANALYZER).
    a = SliceAnalyzer(replace(SYNTH_ANALYZER, **{"pixel_size_um": 1.0, **kw}))
    return {k: np.array([row[k] for row in rows]) for rows in [[a.update(s) for s in stack]] for k in rows[0]}


def test_every_metric_is_reported(vol):
    cfg = AnalyzerConfig()
    out = run(noisy(vol[:4]))
    assert list(out) == cfg.metric_names()
    assert np.isnan(out["ncc1_all"][0]) and np.isfinite(out["ncc1_all"][1])
    assert np.isnan(out["ncc2_all"][1]) and np.isfinite(out["ncc2_all"][2])


def test_blur_lowers_sharpness_but_not_broadband_correlation(vol):
    sharp = run(noisy(vol))
    blurred = run(noisy(ndi.gaussian_filter(vol, (0, 3, 3))))
    for name in ("hf_ratio", "mf_ratio", "dcts", "frc_cutoff"):
        assert np.nanmedian(blurred[name]) < np.nanmedian(sharp[name]), name
    # Blurry neighbours still look alike in the broadband correlation; the high band exposes them.
    assert np.nanmedian(blurred["ncc1_all"]) > 0.5
    assert np.nanmedian(blurred["ncc1_high"]) < 0.5 * np.nanmedian(sharp["ncc1_high"])


def test_jitter_is_measured_and_compensated(vol):
    stack = noisy(vol).astype(np.float32)
    stack[30] = ndi.shift(stack[30], (4.0, 2.5), mode="wrap")
    out = run(stack)
    assert out["shift_y"][30] == pytest.approx(4.0, abs=0.3)
    assert out["shift_x"][30] == pytest.approx(2.5, abs=0.3)
    assert out["shift_y"][31] == pytest.approx(-4.0, abs=0.3)
    assert out["ncc1_mid"][30] > 0.8 * np.nanmedian(out["ncc1_mid"])


def test_z_step_estimate_tracks_spacing(vol):
    one = run(noisy(vol), z_step_um=1.0)
    two = run(noisy(vol[::2]), z_step_um=1.0)
    assert np.nanmedian(one["dz_um"]) == pytest.approx(1.0, rel=0.2)
    assert np.nanmedian(two["dz_um"]) == pytest.approx(2.0, rel=0.2)


def test_pixel_size_scales_z_step(vol):
    out = run(noisy(vol[:10]), pixel_size_um=0.5)
    assert np.nanmedian(out["dz_um"]) == pytest.approx(0.5, rel=0.25)


def test_intensity_saturation_and_dropped_frames(vol):
    stack = noisy(vol)
    stack[5] = 0
    stack[6, :10, :10] = 65535
    out = run(stack, saturation=65535, foreground_threshold=600)
    assert out["zero_frac"][5] == 1.0 and out["std"][5] == 0
    assert out["sat_frac"][6] > 0
    assert 0 < np.nanmedian(out["fg_frac"]) < 1


def test_duplicate_frame_has_perfect_high_band_correlation(vol):
    stack = noisy(vol)
    stack[20] = stack[19]
    out = run(stack)
    assert out["ncc1_high"][20] > 0.99
    assert np.nanmedian(out["ncc1_high"]) < 0.9


def test_shape_change_is_rejected(vol):
    a = SliceAnalyzer()
    a.update(vol[0])
    with pytest.raises(ValueError, match="shape"):
        a.update(vol[0, :100])


def test_otsu_separates_two_populations():
    rng = np.random.default_rng(0)
    values = np.r_[rng.normal(300, 20, 5000), rng.normal(700, 30, 5000)]
    assert 400 < otsu_threshold(values) < 600


def test_patch_pairs_tell_motion_from_new_content():
    from scipy import ndimage as ndi

    from liconn_err.analyzer import AnalyzerConfig, SliceAnalyzer

    rng = np.random.default_rng(1)
    vol = ndi.gaussian_filter(rng.standard_normal((4, 512, 768)), (0, 2, 2)) * 100 + 500
    a = vol[0]

    def last_grid(seq):
        an = SliceAnalyzer(AnalyzerConfig())
        for img in seq:
            an.update(rng.poisson(np.clip(img, 0, None)).astype(np.float32))
        return an.patch_grid

    g = last_grid([a, ndi.shift(a, (3, 2), order=1)])  # the whole field moved: undone
    assert np.nanmax(np.hypot(g["ly"], g["lx"])) < 1.5 and np.nanmin(g["nc"]) > 0.6
    moved = a.copy()
    moved[128:256, 256:384] = ndi.shift(a, (4, -3), order=1)[128:256, 256:384]
    g = last_grid([a, moved])  # one region moved on its own: its own shift, still matching
    assert np.hypot(g["ly"][1, 2], g["lx"][1, 2]) == pytest.approx(5, abs=0.5) and g["nc"][1, 2] > 0.6
    new = a.copy()
    new[256:384, 0:256] = vol[3][256:384, 0:256]
    g = last_grid([a, new])  # new content in one region: it stops matching, the rest does not
    assert g["nc"][2, 0] < 0.2 and g["nc"][2, 1] < 0.2 and np.nanmedian(g["nc"]) > 0.6


def test_settings_are_physical_and_level_2_is_unchanged():
    from liconn_err.analyzer import DEFAULT_BANDS, REFERENCE_PIXEL_UM

    at2 = AnalyzerConfig(pixel_size_um=REFERENCE_PIXEL_UM).resolved()
    assert at2.patch_size == 128 and at2.phase_max_freq == pytest.approx(0.3) and at2.dcts_support == pytest.approx(0.5)
    assert all(at2.bands[k] == pytest.approx(v) for k, v in DEFAULT_BANDS.items())
    at0 = AnalyzerConfig(pixel_size_um=REFERENCE_PIXEL_UM / 4).resolved()  # full resolution: the same um
    assert at0.patch_size == 512 and at0.bands["high"] == pytest.approx((0.0375, 0.0875))
    assert AnalyzerConfig(pixel_size_um=0.2, patch_size=64).resolved().patch_size == 64, "explicit pixels are kept"
