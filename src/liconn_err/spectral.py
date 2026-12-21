"""Fourier-domain helpers shared by the slice metrics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy import fft as sfft
from scipy.signal.windows import tukey
from scipy.special import j0

FRC_THRESHOLD = 1 / 7


@lru_cache(maxsize=16)
def apodization(shape: tuple[int, int], alpha: float = 0.2) -> np.ndarray:
    return np.outer(tukey(shape[0], alpha), tukey(shape[1], alpha)).astype(np.float32)


@dataclass(frozen=True)
class Rings:
    """Ring binning of an rfft2 spectrum; ring `i` spans radii [i, i+1) * 0.5 / n cycles/px."""

    shape: tuple[int, int]
    n: int
    fy: np.ndarray
    fx: np.ndarray
    index: np.ndarray
    weight: np.ndarray

    @property
    def centers(self) -> np.ndarray:
        return (np.arange(self.n) + 0.5) * 0.5 / self.n

    @cached_property
    def radius(self) -> np.ndarray:
        return np.hypot(self.fy[:, None], self.fx[None, :])

    @cached_property
    def counts(self) -> np.ndarray:
        return self.sum(np.ones(self.index.shape, dtype=np.float32))

    def band(self, lo: float, hi: float) -> np.ndarray:
        c = self.centers
        return (c >= lo) & (c < hi)

    def sum(self, values: np.ndarray) -> np.ndarray:
        """Sum real `values` (rfft2 layout) per ring, counting conjugate-symmetric bins twice."""
        return np.bincount(self.index.ravel(), weights=(values * self.weight).ravel(), minlength=self.n + 1)[: self.n]


@lru_cache(maxsize=16)
def rings(shape: tuple[int, int], n: int = 64) -> Rings:
    fy = sfft.fftfreq(shape[0]).astype(np.float32)
    fx = sfft.rfftfreq(shape[1]).astype(np.float32)
    r = np.hypot(fy[:, None], fx[None, :])
    index = np.minimum((r / 0.5 * n).astype(np.int64), n)
    weight = np.full(r.shape, 2.0, dtype=np.float32)
    weight[:, 0] = 1.0
    if shape[1] % 2 == 0:
        weight[:, -1] = 1.0
    return Rings(shape, n, fy, fx, index, weight)


def windowed_fft(img: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    a = img.astype(np.float32, copy=False)
    a = (a - a.mean()) * apodization(a.shape, alpha)
    return sfft.rfft2(a)


def shift_spectrum(F: np.ndarray, r: Rings, dy: float, dx: float) -> np.ndarray:
    """Fourier-shift the image behind `F` by (+dy, +dx) pixels."""
    if dy == 0 and dx == 0:
        return F
    phase = np.exp(-2j * np.pi * (r.fy[:, None] * dy + r.fx[None, :] * dx)).astype(np.complex64)
    return F * phase


def ring_correlation(F1: np.ndarray, F2: np.ndarray, r: Rings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-ring cross power Re(F1 F2*) and the two auto powers."""
    cross = r.sum(np.real(F1 * np.conj(F2)))
    p1 = r.sum(np.abs(F1) ** 2)
    p2 = r.sum(np.abs(F2) ** 2)
    return cross, p1, p2


def band_ncc(cross: np.ndarray, p1: np.ndarray, p2: np.ndarray, mask: np.ndarray) -> float:
    denom = np.sqrt(p1[mask].sum() * p2[mask].sum())
    return float(cross[mask].sum() / denom) if denom > 0 else float("nan")


def frc_curve(cross: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return cross / np.sqrt(p1 * p2)


def frc_cutoff(curve: np.ndarray, centers: np.ndarray, threshold: float = FRC_THRESHOLD, skip: int = 2) -> float:
    """Frequency where the (3-ring smoothed) FRC first drops below `threshold`; Nyquist if it never does."""
    smooth = np.convolve(np.nan_to_num(curve, nan=0.0), np.ones(3) / 3, mode="same")
    below = np.nonzero(smooth[skip:] < threshold)[0]
    if below.size == 0:
        return float(centers[-1])
    i = below[0] + skip
    if i == 0:
        return float(centers[0])
    f0, f1, c0, c1 = centers[i - 1], centers[i], smooth[i - 1], smooth[i]
    return float(f0 + (c0 - threshold) * (f1 - f0) / (c0 - c1)) if c0 != c1 else float(f1)


def checkerboard_frc(img: np.ndarray, n_rings: int = 32, alpha: float = 0.2) -> tuple[np.ndarray, Rings]:
    """One-image FRC between (even, even) and (odd, odd) sub-lattices; frequencies are per sub-lattice pixel."""
    ny, nx = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    a, b = img[0:ny:2, 0:nx:2], img[1:ny:2, 1:nx:2]
    r = rings(a.shape, n_rings)
    Fa, Fb = windowed_fft(a, alpha), windowed_fft(b, alpha)
    # b[i, j] is the image at (i + 1/2, j + 1/2) sub-lattice pixels: shifting it by +1/2 puts it on a's grid.
    Fb = shift_spectrum(Fb, r, 0.5, 0.5)
    return frc_curve(*ring_correlation(Fa, Fb, r)), r


def phase_correlation(
    F_cur: np.ndarray, F_prev: np.ndarray, r: Rings, max_freq: float = 0.3
) -> tuple[float, float, float]:
    """Shift (dy, dx) of the current image relative to the previous one, plus normalized peak height."""
    R = F_cur * np.conj(F_prev)
    R /= np.abs(R) + 1e-12
    mask = r.radius <= max_freq
    R *= mask
    corr = sfft.irfft2(R, s=r.shape)
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    ny, nx = r.shape

    def subpixel(cm: float, c0: float, cp: float) -> float:
        d = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / d if d != 0 else 0.0

    dy = iy + subpixel(corr[iy - 1, ix], corr[iy, ix], corr[(iy + 1) % ny, ix])
    dx = ix + subpixel(corr[iy, ix - 1], corr[iy, ix], corr[iy, (ix + 1) % nx])
    dy = dy - ny if dy > ny / 2 else dy
    dx = dx - nx if dx > nx / 2 else dx
    peak = float(corr[iy, ix] * ny * nx / (r.weight * mask).sum())
    return float(dy), float(dx), peak


@lru_cache(maxsize=16)
def _hankel_kernel(n_rings: int, d_max: float, n_d: int) -> tuple[np.ndarray, np.ndarray]:
    d = np.linspace(0, d_max, n_d)
    f = (np.arange(n_rings) + 0.5) * 0.5 / n_rings
    return d, j0(2 * np.pi * f[:, None] * d[None, :])


def lateral_distance_for_decorrelation(
    power: np.ndarray, mask: np.ndarray, decorrelation: float, d_max: float, n_d: int = 400
) -> float:
    """Lateral distance (px) where the band-limited isotropic autocorrelation of `power` hits exp(-decorrelation)."""
    if not np.isfinite(decorrelation):
        return float("nan")
    if decorrelation <= 0:
        return 0.0
    d, kernel = _hankel_kernel(power.size, float(d_max), n_d)
    p = np.where(mask, power, 0.0)
    total = p.sum()
    if total <= 0:
        return float("nan")
    ac = (p @ kernel) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        dec = -np.log(ac)
    # Only the initial monotonic rise of the decorrelation curve is usable.
    bad = ~np.isfinite(dec)
    bad[1:] |= np.diff(dec) < 0
    stop = int(np.argmax(bad)) if bad.any() else d.size
    hit = np.nonzero(dec[:stop] >= decorrelation)[0]
    if hit.size == 0:
        return float("nan")
    i = hit[0]
    if i == 0:
        return 0.0
    return float(d[i - 1] + (decorrelation - dec[i - 1]) * (d[i] - d[i - 1]) / (dec[i] - dec[i - 1]))
