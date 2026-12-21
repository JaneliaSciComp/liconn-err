import numpy as np
import pytest
from conftest import isotropic_field, noisy
from scipy import ndimage as ndi

from liconn_err import spectral


@pytest.fixture(scope="module")
def vol():
    return isotropic_field((40, 256, 256), seed=1).astype(np.float32)


def test_phase_correlation_recovers_subpixel_shift(vol):
    prev = vol[10]
    cur = ndi.shift(prev, (2.4, -3.6), mode="wrap")
    r = spectral.rings(prev.shape)
    dy, dx, peak = spectral.phase_correlation(spectral.windowed_fft(cur), spectral.windowed_fft(prev), r)
    assert dy == pytest.approx(2.4, abs=0.15)
    assert dx == pytest.approx(-3.6, abs=0.15)
    assert 0 < peak <= 1


def test_shift_spectrum_aligns_images(vol):
    prev = vol[10]
    cur = np.roll(prev, (3, -2), axis=(0, 1))
    r = spectral.rings(prev.shape)
    Fc, Fp = spectral.windowed_fft(cur), spectral.windowed_fft(prev)
    mid = r.band(0.05, 0.15)
    before = spectral.band_ncc(*spectral.ring_correlation(Fc, Fp, r), mid)
    after = spectral.band_ncc(*spectral.ring_correlation(Fc, spectral.shift_spectrum(Fp, r, 3, -2), r), mid)
    assert after > 0.9 > before


def test_checkerboard_frc_aligns_the_sub_lattices():
    # A smooth, noiseless image: the two half-images hold the same structure, so their FRC is about 1. Misaligned by
    # a pixel diagonally, it fell to about 0.4 at 0.2 cycles per sub-lattice pixel and crossed 1/7 below 0.25.
    img = ndi.gaussian_filter(np.random.default_rng(0).normal(size=(512, 512)), 1.0).astype(np.float32)
    curve, r = spectral.checkerboard_frc(img)
    assert np.all(curve[(r.centers > 0.02) & (r.centers < 0.3)] > 0.95)
    assert spectral.frc_cutoff(curve, r.centers) > 0.45


def test_checkerboard_frc_cutoff_drops_with_blur(vol):
    img = noisy(vol[5]).astype(np.float32)
    blurred = noisy(ndi.gaussian_filter(vol[5], 3)).astype(np.float32)
    c_sharp, r = spectral.checkerboard_frc(img)
    c_blur, _ = spectral.checkerboard_frc(blurred)
    assert spectral.frc_cutoff(c_blur, r.centers) < spectral.frc_cutoff(c_sharp, r.centers)


@pytest.mark.parametrize("step", [1, 2, 3])
def test_lateral_matching_recovers_axial_spacing(vol, step):
    r = spectral.rings(vol.shape[1:])
    allm = np.arange(r.n) >= 1
    est = []
    for z in range(5, 30, 5):
        Fa, Fb = spectral.windowed_fft(vol[z]), spectral.windowed_fft(vol[z + step])
        cross, p1, p2 = spectral.ring_correlation(Fa, Fb, r)
        ncc = spectral.band_ncc(cross, p1, p2, allm)
        est.append(spectral.lateral_distance_for_decorrelation((p1 + p2) / 2, allm, -np.log(ncc), 40))
    assert np.median(est) == pytest.approx(step, rel=0.15)


def test_frc_cutoff_nyquist_when_never_below_threshold():
    centers = np.linspace(0.01, 0.5, 20)
    assert spectral.frc_cutoff(np.ones(20), centers) == pytest.approx(centers[-1])
