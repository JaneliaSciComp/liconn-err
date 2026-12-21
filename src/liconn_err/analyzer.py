"""Per-slice quality metrics: feed z-slices in order, get one metric row per slice (with a short history)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy import fft as sfft

from . import spectral

DEFAULT_BANDS = {"low": (0.01, 0.05), "mid": (0.05, 0.15), "high": (0.15, 0.35)}
"""The bands in cycles per pixel at REFERENCE_PIXEL_UM (DEFAULT_BANDS_UM is what the analysis uses)."""

REFERENCE_PIXEL_UM = 0.628
"""The analysis pixel size the defaults were tuned at: level 2 of the 0.157 um tiles. Settings are kept
in physical units (`AnalyzerConfig.bands_um`, `patch_um`, ...) and turned into pixels for each tile's own pixel size
(`AnalyzerConfig.resolved`), so every level measures the same thing, and level 2 of that data computes what it did
when the settings were in pixels."""


def _um(v: float) -> float:
    return v / REFERENCE_PIXEL_UM


DEFAULT_BANDS_UM = {k: (_um(lo), _um(hi)) for k, (lo, hi) in DEFAULT_BANDS.items()}
"""Frequency bands, cycles per um: low 0.016-0.080, mid 0.080-0.239, high 0.239-0.557 (periods 63-12.6, 12.6-4.2
and 4.2-1.8 um)."""


@dataclass(frozen=True)
class AnalyzerConfig:
    pixel_size_um: float = REFERENCE_PIXEL_UM
    z_step_um: float = 1.0
    bands_um: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_BANDS_UM))
    """Frequency bands, cycles per um."""
    patch_um: float = 128 * REFERENCE_PIXEL_UM
    """Patch side, um (80 um: 128 px at level 2)."""
    phase_max_freq_um: float = _um(0.3)
    """Frequencies used for shift estimation, cycles per um."""
    dcts_support_um: float = _um(0.25)
    """DCT entropy over frequencies up to this, cycles per um (the DCT support of 0.5 at level 2)."""
    direction_band_um: tuple[float, float] = (_um(0.02), _um(0.35))
    """Radii (cycles per um) of the stripe and directional measures."""
    slope_band_um: tuple[float, float] = (_um(0.02), _um(0.3))
    """Radii (cycles per um) of the spectral slope fit."""
    max_lag: int = 2
    n_rings: int = 64
    window_alpha: float = 0.2
    saturation: float | None = None
    foreground_threshold: float | None = None
    # The same settings in pixels, for `pixel_size_um` (`resolved`); given explicitly, they are kept as given.
    bands: dict[str, tuple[float, float]] | None = None
    patch_size: int | None = None
    phase_max_freq: float | None = None
    dcts_support: float | None = None
    direction_band: tuple[float, float] | None = None
    slope_band: tuple[float, float] | None = None

    def resolved(self) -> AnalyzerConfig:
        """The pixel settings for `pixel_size_um`, from the physical ones (each one given explicitly is kept)."""
        px = self.pixel_size_um
        cyc = lambda lo_hi: (lo_hi[0] * px, lo_hi[1] * px)  # noqa: E731  cycles/um -> cycles/px
        return replace(
            self,
            bands=self.bands if self.bands is not None else {k: cyc(v) for k, v in self.bands_um.items()},
            patch_size=self.patch_size if self.patch_size is not None else max(16, int(round(self.patch_um / px))),
            phase_max_freq=self.phase_max_freq if self.phase_max_freq is not None else self.phase_max_freq_um * px,
            dcts_support=self.dcts_support
            if self.dcts_support is not None
            else min(1.0, 2 * self.dcts_support_um * px),
            direction_band=self.direction_band if self.direction_band is not None else cyc(self.direction_band_um),
            slope_band=self.slope_band if self.slope_band is not None else cyc(self.slope_band_um),
        )

    def metric_names(self) -> list[str]:
        names = [
            "mean", "std", "p01", "p50", "p99", "sat_frac", "zero_frac", "fg_frac",
            "hf_ratio", "mf_ratio", "spectral_slope", "dcts", "frc_cutoff", "frc_mid",
            "patch_hf", "patch_mf", "patch_dcts", "patch_frac", "patch_sx", "patch_sy", "patch_an",
            "shift_y", "shift_x", "pc_peak",
        ]  # fmt: skip
        for k in range(1, self.max_lag + 1):
            names += [f"ncc{k}_all"] + [
                f"ncc{k}_{b}" for b in (self.bands if self.bands is not None else self.bands_um)
            ]
        names.append("dz_um")
        return names


@lru_cache(maxsize=8)
def _dcts_mask(shape: tuple[int, int], support: float) -> np.ndarray:
    u = np.arange(shape[0])[:, None] / shape[0]
    v = np.arange(shape[1])[None, :] / shape[1]
    return (u + v) < support


def dcts(img: np.ndarray, support: float = 0.5) -> float:
    """Normalized DCT Shannon entropy (Royer et al. 2016), a light-sheet autofocus sharpness measure."""
    c = sfft.dctn(img - img.mean(), norm="ortho")
    norm = np.sqrt(np.sum(c * c))
    if norm == 0:
        return float("nan")
    p = np.abs(c[_dcts_mask(c.shape, support)]) / norm
    p = p[p > 0]
    return float(-2.0 / support**2 * np.sum(p * np.log2(p)) / c.size)


def patches(img: np.ndarray, size: int) -> np.ndarray:
    """Non-overlapping (n, size, size) patches covering as much of `img` as fits."""
    ny, nx = img.shape[0] // size, img.shape[1] // size
    return img[: ny * size, : nx * size].reshape(ny, size, nx, size).swapaxes(1, 2).reshape(-1, size, size)


PATCH_FIELDS = ("hf", "mf", "dcts", "mean", "sx", "sy", "an", "nc", "ly", "lx", "fs")
# Fields an older analysis may lack (the report falls back to what it has): not needed for a saved tile to be current.
OPTIONAL_PATCH_FIELDS = ("fs",)
# Pair fields (`patch_pairs`): each patch against the same patch of the previous slice.
PAIR_FIELDS = ("nc", "ly", "lx")
# Direction within a patch's spectrum: the radii at level 2 (cycles/px; AnalyzerConfig.direction_band_um) and, for
# `an`, the angle around an axis.
DIRECTION_BAND = (0.02, 0.35)
SECTOR_DEG = 30.0


@lru_cache(maxsize=8)
def _direction_masks(size: int, band: tuple[float, float] = DIRECTION_BAND) -> tuple[np.ndarray, ...]:
    """(fx = 0 line, fy = 0 line, sector around fx, sector around fy) in a (size, size) rfft2 layout, between radii
    `band` (cycles/px; the sectors to its upper half)."""
    r = spectral.rings((size, size), size // 4)
    lo, hi = band
    band = (r.radius >= lo) & (r.radius < hi)
    line_x = np.zeros(band.shape, bool)
    line_x[:, :2] = True  # fx = 0 and the bin beside it: structure elongated along x (finite length)
    line_y = np.zeros(band.shape, bool)
    line_y[[0, 1, -1], :] = True
    angle = np.degrees(np.arctan2(np.abs(r.fy)[:, None], r.fx[None, :]))  # 0 on the fx axis, 90 on the fy axis
    high = band & (r.radius >= (lo + hi) / 2)
    return band & line_x, band & line_y, high & (angle < SECTOR_DEG), high & (angle > 90 - SECTOR_DEG)


NOISE_BAND_FROM = 0.4
"""The noise band of `_feature_snr` starts no higher than this (cycles/px), so it is never empty: at the reference
pixel it starts where the high band ends (0.35), and from pixels of about 0.72 um that would pass this."""


@lru_cache(maxsize=8)
def _trend_design(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(design (size**2, 6), its pseudo-inverse) of a quadratic surface over a patch: brightness trends and glows."""
    y, x = np.mgrid[:size, :size] / (size / 2) - 1
    a = np.stack([np.ones(size * size), x.ravel(), y.ravel(), (x * x).ravel(), (x * y).ravel(), (y * y).ravel()], 1)
    return a, np.linalg.pinv(a)


def _feature_snr(p: np.ndarray, mid: tuple[float, float], noise_from: float, alpha: float) -> np.ndarray:
    """Per patch (n, size, size): the mean power per frequency bin in the mid band over the mean power in the
    highest sizes (`noise_from` to 0.5 cycles/px, where the noise is), after fitting out a quadratic surface. A smooth
    glow, gradient or edge of haze has nothing in the mid band above the noise (about 1 to 10); tissue, however bright
    or blurred, has tens to hundreds. Ratio of the patch's own spectrum, so it does not depend on brightness."""
    size = p.shape[-1]
    a, pinv = _trend_design(size)
    flat = p.reshape(len(p), -1).astype(np.float64)
    resid = (flat - (flat @ pinv.T) @ a.T).reshape(p.shape).astype(np.float32)
    power = np.abs(sfft.rfft2(resid * spectral.apodization((size, size), alpha), axes=(1, 2))) ** 2
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
    # At coarse pixels the high band ends at or past 0.5 cycles/px and would leave no noise band: keep its top fifth,
    # and the mid band below it. With no mid band left under the noise band (pixels of 2 um and up) there is no measure.
    noise_from = min(noise_from, NOISE_BAND_FROM)
    band, top = (f >= mid[0]) & (f < min(mid[1], noise_from)), (f >= noise_from) & (f < 0.5)
    if not band.any():
        return np.full(len(p), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(power[:, top].mean(axis=1) > 0, power[:, band].mean(axis=1) / power[:, top].mean(axis=1), np.nan)


def patch_grid(
    img: np.ndarray,
    size: int = 128,
    bands: dict[str, tuple[float, float]] | None = None,
    support: float = 0.5,
    alpha: float = 0.2,
    spectra: list | None = None,
    direction_band: tuple[float, float] = DIRECTION_BAND,
) -> dict[str, np.ndarray]:
    """Per-patch sharpness on a (rows, cols) grid of `size` px patches: high/low and mid/low band power
    ratios, DCTS, and mean intensity, ``fs`` (the mid band's power over the noise floor, after taking out the patch's
    smooth brightness trend: whether there is detail at the mid sizes, 4 to 13 um across), plus direction in each patch's spectrum:

    - ``sx``, ``sy``: power on the spectrum's axis line (fx = 0 for structure elongated along image x, fy = 0 for
      along y) over the mean power at the same radii, median over rings. Stripes and shadows cast along the light
      sheet put their power there; isotropic tissue gives about 1. Per patch, inside tissue, because a straight
      tissue edge across a whole slice does the same.
    - ``an``: high-frequency power within SECTOR_DEG of the fx axis over that around the fy axis. Blur along x
      (motion, astigmatism) removes high fx first and lowers it; blur along y raises it.

    Flat (zero-variance) patches are NaN. Given a list as `spectra`, appends the (n, size, size // 2 + 1) windowed
    patch spectra (zero for flat patches), for `patch_pairs` with the next slice."""
    bands = bands or DEFAULT_BANDS
    ny, nx = img.shape[0] // size, img.shape[1] // size
    p = patches(img.astype(np.float32, copy=False), size)
    means = p.mean(axis=(1, 2))
    ok = p.std(axis=(1, 2)) > 0
    out = {k: np.full(ny * nx, np.nan, dtype=np.float32) for k in ("hf", "mf", "dcts", "sx", "sy", "an", "fs")}
    out["mean"] = means.astype(np.float32)
    if spectra is not None:
        spectra.append(np.zeros((ny * nx, size, size // 2 + 1), dtype=np.complex64))
    if ok.any():
        q = p[ok] - means[ok, None, None]
        r = spectral.rings((size, size), size // 4)
        F = sfft.rfft2(q * spectral.apodization((size, size), alpha), axes=(1, 2))
        if spectra is not None:
            spectra[-1][ok] = F
        power = np.abs(F) ** 2
        n = r.n + 1
        flat = (r.index[None] + n * np.arange(q.shape[0])[:, None, None]).ravel()
        ring_power = np.bincount(flat, weights=(power * r.weight[None]).ravel(), minlength=n * q.shape[0])
        ring_power = ring_power.reshape(q.shape[0], n)[:, : r.n]
        low, mid, high = (ring_power[:, r.band(*bands[b])].sum(axis=1) for b in ("low", "mid", "high"))
        with np.errstate(divide="ignore", invalid="ignore"):
            out["hf"][ok] = np.where(low > 0, high / low, np.nan)
            out["mf"][ok] = np.where(low > 0, mid / low, np.nan)
        out["fs"][ok] = _feature_snr(p[ok], bands["mid"], bands["high"][1], alpha)
        line_x, line_y, sec_x, sec_y = _direction_masks(size, tuple(direction_band))
        wp = power * r.weight[None]
        ring_count = np.bincount(r.index.ravel(), weights=r.weight.ravel(), minlength=n)[: r.n]
        for name, line in (("sx", line_x), ("sy", line_y)):
            lp = np.bincount(flat, weights=(wp * line[None]).ravel(), minlength=n * q.shape[0]).reshape(-1, n)
            lc = np.bincount(r.index[line], weights=r.weight[line], minlength=n)[: r.n]
            use = lc > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (lp[:, : r.n][:, use] / lc[use]) / (ring_power[:, use] / ring_count[use])
                out[name][ok] = np.nanmedian(np.where(np.isfinite(ratio), ratio, np.nan), axis=1)
        px, py = (wp[:, s].sum(axis=1) for s in (sec_x, sec_y))
        with np.errstate(divide="ignore", invalid="ignore"):
            out["an"][ok] = np.where(py > 0, px / py, np.nan)
        c = sfft.dctn(q, axes=(1, 2), norm="ortho")
        norm = np.sqrt(np.sum(c * c, axis=(1, 2)))
        prob = np.abs(c[:, _dcts_mask((size, size), support)]) / np.where(norm > 0, norm, np.nan)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(np.where(prob > 0, prob * np.log2(prob), 0.0), axis=1)
        out["dcts"][ok] = 2.0 / support**2 * ent / (size * size)
    return {k: v.reshape(ny, nx) for k, v in out.items()}


def patch_pairs(
    cur: np.ndarray,
    prev: np.ndarray,
    shift: tuple[float, float],
    size: int,
    bands: dict[str, tuple[float, float]] | None = None,
    max_freq: float = 0.3,
    max_local: float = 8.0,
) -> dict[str, np.ndarray]:
    """Each patch against the same patch of the previous slice, from their windowed spectra (`patch_grid`), after
    undoing the slice's global shift (`shift`, the current slice relative to the previous, px):

    - ``ly``, ``lx``: the patch's own shift beyond the global one (phase correlation, sub-pixel): zero when the
      whole field moved together (stage), non-zero where part of the sample moved. NaN beyond `max_local` px,
      where the content changed and the peak means nothing.
    - ``nc``: mid-band correlation (a coarse FRC) after undoing that local shift too, so a region that only moved
      still matches and one whose content changed does not. Each patch counts on its own, so a bright or flat
      region cannot outweigh the rest the way it does in the whole-slice correlation. The mid band is less
      inflated by blur than all frequencies together.

    NaN where either patch is flat. Returns flat (n,) arrays in `patches` order."""
    bands = bands or DEFAULT_BANDS
    r = spectral.rings((size, size), size // 4)
    n = cur.shape[0]
    out = {k: np.full(n, np.nan, dtype=np.float32) for k in PAIR_FIELDS}
    ok = np.any(cur != 0, axis=(1, 2)) & np.any(prev != 0, axis=(1, 2))
    if not ok.any():
        return out
    dy, dx = shift
    phase = np.exp(-2j * np.pi * (r.fy[:, None] * dy + r.fx[None, :] * dx)).astype(np.complex64)
    a, b = cur[ok], prev[ok] * phase[None]
    R = a * np.conj(b)
    R /= np.abs(R) + 1e-12
    R *= r.radius <= max_freq
    corr = sfft.irfft2(R, s=(size, size), axes=(1, 2))
    flat = corr.reshape(corr.shape[0], -1)
    iy, ix = np.unravel_index(np.argmax(flat, axis=1), (size, size))
    k = np.arange(corr.shape[0])

    def sub(cm: np.ndarray, c0: np.ndarray, cp: np.ndarray) -> np.ndarray:
        d = cm - 2 * c0 + cp
        return np.where(d != 0, 0.5 * (cm - cp) / np.where(d != 0, d, 1), 0.0)

    c0 = corr[k, iy, ix]
    sy = iy + sub(corr[k, iy - 1, ix], c0, corr[k, (iy + 1) % size, ix])
    sx = ix + sub(corr[k, iy, ix - 1], c0, corr[k, iy, (ix + 1) % size])
    sy, sx = np.where(sy > size / 2, sy - size, sy), np.where(sx > size / 2, sx - size, sx)
    real = np.hypot(sy, sx) <= max_local
    out["ly"][ok] = np.where(real, sy, np.nan)
    out["lx"][ok] = np.where(real, sx, np.nan)
    ly, lx = np.where(real, sy, 0.0), np.where(real, sx, 0.0)
    b = b * np.exp(-2j * np.pi * (r.fy[None, :, None] * ly[:, None, None] + r.fx[None, None, :] * lx[:, None, None]))
    w = r.weight[None]
    mid = (r.radius >= bands["mid"][0]) & (r.radius < bands["mid"][1])
    cross = (np.real(a * np.conj(b)) * w)[:, mid].sum(axis=1)
    p1, p2 = ((np.abs(x) ** 2 * w)[:, mid].sum(axis=1) for x in (a, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        out["nc"][ok] = np.where((p1 > 0) & (p2 > 0), cross / np.sqrt(p1 * p2), np.nan)
    return out


FEATURE_MIN_FS = 10.0
"""A patch has features, not just glow, when its mid-band power is at least this many times the noise floor (`fs`:
`_feature_snr`). Of 1,700 patches of Fly-A's deep slices viewed by their `fs`: 0-5 were gradients, noise and
glow, none with cells; from 5 to 10 a mix of very soft cells and the sloping edges of glows; from 10 up cells and their edges,
softer and softer the lower (a blurred cell still counts); sharp tissue has 50 and above (5th percentile of random slices: Fly-A 85, Mouse-A 81, Mouse-B 67, Fly-B 51).
The sharp edge of a glow and the corner of a field reach 10-40. Used for the report's `features` figure and filter, not for detection."""

FEATURE_MIN_MF = 0.2
"""The same test for analyses made before `fs` existed: the mid/coarse power ratio (`mf`) at least this. A weaker
measure: a bright blob in a patch drowns real cell detail (it called three clear tissue patches smooth) and flat
noise-like patches pass it. Smooth haze keeps 0.06-0.09; tissue 0.3-1.5 (medians)."""

TISSUE_MAX_HF = 2.0
"""A tissue patch's fine/coarse power ratio (`hf`) is under this. Noise spreads its power over every frequency, so a
patch of noise alone has a ratio of 5-30 however bright it is; tissue has 0.02-1 (the 1st-99th percentiles of the
mouse datasets' and Fly-A's tissue patches), and less when blurred, so the test does not move with blur. In
the fly data the empty background reaches the tissue floor, and brightness alone counted it as tissue
(docs/metrics.md, Tissue patches)."""


def tissue_patches(grid: dict[str, np.ndarray], min_rel_mean: float = 0.6) -> np.ndarray:
    """Patches used for sharpness: non-flat, with structure (`TISSUE_MAX_HF`: not noise alone) and at least
    `min_rel_mean` x the median patch mean (skips lumen and empty space)."""
    means = grid["mean"]
    if means.size == 0:
        return np.zeros(means.shape, dtype=bool)
    return np.isfinite(grid["hf"]) & (grid["hf"] < TISSUE_MAX_HF) & (means >= min_rel_mean * np.median(means))


STRIPE_PERCENTILE = 90
"""Stripe measures (`sx`, `sy`) summarize a slice by this percentile over its tissue patches, not the median: a
shadow cast behind one object covers a band of the field, not most of it."""


def summarize_patches(grid: dict[str, np.ndarray], min_rel_mean: float = 0.6, keep: np.ndarray | None = None) -> dict:
    """Per-slice patch metrics over tissue patches (`keep`, default `tissue_patches`): medians of `hf`, `mf`,
    `dcts` and `an`, the STRIPE_PERCENTILE of `sx` and `sy`, and the share of patches used."""
    keep = tissue_patches(grid, min_rel_mean) if keep is None else keep
    names = ("patch_hf", "patch_mf", "patch_dcts", "patch_sx", "patch_sy", "patch_an")
    out = dict.fromkeys(names, float("nan"))
    out["patch_frac"] = float(keep.mean()) if keep.size else 0.0
    if not keep.any():
        return out
    for f in ("hf", "mf", "dcts", "an"):
        if f in grid:
            out[f"patch_{f}"] = float(np.nanmedian(grid[f][keep]))
    for f in ("sx", "sy"):
        if f in grid and np.isfinite(grid[f][keep]).any():
            out[f"patch_{f}"] = float(np.nanpercentile(grid[f][keep], STRIPE_PERCENTILE))
    return out


def otsu_threshold(values: np.ndarray, bins: int = 1024) -> float:
    lo, hi = np.percentile(values, [0.1, 99.9])
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - (m0[-1] - m0) / w1) ** 2
    # Well-separated classes give a plateau of equal scores across the gap; take its middle.
    best = np.flatnonzero(between >= np.nanmax(between) * (1 - 1e-9))
    return float((centers[best[0]] + centers[best[-1]]) / 2)


class SliceAnalyzer:
    """Compute metrics for each slice as it arrives, using a short history of previous slices."""

    def __init__(self, config: AnalyzerConfig | None = None):
        self.config = (config or AnalyzerConfig()).resolved()
        self._history: deque[tuple[np.ndarray, tuple[float, float]]] = deque(maxlen=self.config.max_lag)
        self._shape: tuple[int, int] | None = None
        #: per-patch grid of the most recent slice (see `patch_grid`); empty dict if bands lack low/mid/high
        self.patch_grid: dict[str, np.ndarray] = {}
        self._patch_prev: np.ndarray | None = None  # the previous slice's patch spectra, for `patch_pairs`

    def update(self, img: np.ndarray) -> dict[str, float]:
        cfg = self.config
        if self._shape is not None and img.shape != self._shape:
            raise ValueError(f"slice shape changed from {self._shape} to {img.shape}")
        self._shape = img.shape
        r = spectral.rings(img.shape, cfg.n_rings)
        masks = {name: r.band(*band) for name, band in cfg.bands.items()}
        out = dict.fromkeys(cfg.metric_names(), float("nan"))

        a = img.astype(np.float32, copy=False)
        out.update(self._intensity(a))
        with_patches = {"low", "mid", "high"} <= cfg.bands.keys()
        if out["std"] == 0:
            if with_patches:
                shape = (a.shape[0] // cfg.patch_size, a.shape[1] // cfg.patch_size)
                self.patch_grid = {k: np.full(shape, np.nan, dtype=np.float32) for k in PATCH_FIELDS}
            self._patch_prev = None
            self._history.appendleft((spectral.windowed_fft(a, cfg.window_alpha), (0.0, 0.0)))
            return out

        F = spectral.windowed_fft(a, cfg.window_alpha)
        power = r.sum(np.abs(F) ** 2)
        out.update(self._spectrum(power, r, masks))
        out["dcts"] = dcts(a, cfg.dcts_support)
        spectra: list = []
        if with_patches:
            self.patch_grid = patch_grid(
                a, cfg.patch_size, cfg.bands, cfg.dcts_support, cfg.window_alpha, spectra, cfg.direction_band
            )
            out.update(summarize_patches(self.patch_grid))
        curve, cb = spectral.checkerboard_frc(a, n_rings=cfg.n_rings // 2, alpha=cfg.window_alpha)
        out["frc_cutoff"] = spectral.frc_cutoff(curve, cb.centers) / 2
        if "mid" in cfg.bands:
            lo, hi = cfg.bands["mid"]
            out["frc_mid"] = float(np.nanmean(curve[cb.band(2 * lo, 2 * hi)]))

        shift = (0.0, 0.0)
        if self._history:
            dy, dx, peak = spectral.phase_correlation(F, self._history[0][0], r, cfg.phase_max_freq)
            out.update(shift_y=dy, shift_x=dx, pc_peak=peak)
            shift = (dy, dx)
            cum_y, cum_x = 0.0, 0.0
            prev_shift = shift
            all_mask = np.arange(r.n) >= 1
            for k, (F_prev, shift_of_prev) in enumerate(self._history, start=1):
                cum_y, cum_x = cum_y + prev_shift[0], cum_x + prev_shift[1]
                prev_shift = shift_of_prev
                aligned = spectral.shift_spectrum(F_prev, r, cum_y, cum_x)
                cross, p1, p2 = spectral.ring_correlation(F, aligned, r)
                out[f"ncc{k}_all"] = spectral.band_ncc(cross, p1, p2, all_mask)
                for name, m in masks.items():
                    out[f"ncc{k}_{name}"] = spectral.band_ncc(cross, p1, p2, m)
                if k == 1:
                    out["dz_um"] = self._thickness(out["ncc1_all"], (p1 + p2) / 2, all_mask)
        if with_patches:
            shape = self.patch_grid["hf"].shape
            if self._patch_prev is not None and self._patch_prev.shape == spectra[0].shape:
                pairs = patch_pairs(spectra[0], self._patch_prev, shift, cfg.patch_size, cfg.bands, cfg.phase_max_freq)
            else:
                pairs = {k: np.full(shape[0] * shape[1], np.nan, dtype=np.float32) for k in PAIR_FIELDS}
            self.patch_grid.update({k: v.reshape(shape) for k, v in pairs.items()})
            self._patch_prev = spectra[0]
        self._history.appendleft((F, shift))
        return out

    def _intensity(self, a: np.ndarray) -> dict[str, float]:
        cfg = self.config
        sample = a[::2, ::2]
        p01, p50, p99 = np.percentile(sample, [1, 50, 99])
        sat = cfg.saturation
        return {
            "mean": float(a.mean()),
            "std": float(a.std()),
            "p01": float(p01),
            "p50": float(p50),
            "p99": float(p99),
            "sat_frac": float(np.mean(a >= sat)) if sat is not None else float("nan"),
            "zero_frac": float(np.mean(a == 0)),
            "fg_frac": float(np.mean(sample > cfg.foreground_threshold))
            if cfg.foreground_threshold is not None
            else float("nan"),
        }

    def _spectrum(self, power: np.ndarray, r: spectral.Rings, masks: dict[str, np.ndarray]) -> dict[str, float]:
        out = {}
        band_power = {name: power[m].sum() for name, m in masks.items()}
        if {"low", "mid", "high"} <= band_power.keys() and band_power["low"] > 0:
            out["hf_ratio"] = float(band_power["high"] / band_power["low"])
            out["mf_ratio"] = float(band_power["mid"] / band_power["low"])
        counts = r.counts
        lo, hi = self.config.slope_band
        fit = (r.centers >= lo) & (r.centers <= hi) & (power > 0) & (counts > 0)
        if fit.sum() >= 3:
            out["spectral_slope"] = float(np.polyfit(np.log(r.centers[fit]), np.log(power[fit] / counts[fit]), 1)[0])
        return out

    def _thickness(self, ncc: float, power: np.ndarray, mask: np.ndarray) -> float:
        # Isotropic structure: axial correlation at dz equals lateral autocorrelation at distance dz.
        cfg = self.config
        decorrelation = -np.log(ncc) if 0 < ncc <= 1 else float("nan")
        d_max = 10 * cfg.z_step_um / cfg.pixel_size_um
        return spectral.lateral_distance_for_decorrelation(power, mask, decorrelation, d_max) * cfg.pixel_size_um
