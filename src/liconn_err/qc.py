"""Error volumes for viewing: per-patch and per-slice scores of every tile, stitched on one world grid.

`QCVolume.fill` computes any box of a score volume from a finished analysis directory
(per-slice metrics and per-patch grids), so a server can hand chunks to a viewer on request; `write_volumes` and `write_flagged` save them to disk.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import detect
from .analyzer import (
    FEATURE_MIN_FS,
    FEATURE_MIN_MF,
    REFERENCE_PIXEL_UM,
    STRIPE_PERCENTILE,
    TISSUE_MAX_HF,
    otsu_threshold,
)
from .attribution import global_z_offsets, tile_findings
from .dataset import Dataset
from .detect import BLUR_METRICS, DetectConfig, blur_series, robust_z, scores
from .links import CATEGORICAL
from .run import load_metrics, load_patches, meta_path, metrics_path, patches_path

# Served volume name -> per-slice score column (from `detect.scores`), broadcast over the tile's footprint.
SLICE_CHANNELS = {
    "slice_blur": "blur_max",
    "detail_loss": "detail_loss_pct",
    "jitter": "jitter_um",
    "decorrelation": "decorrelation_ratio",
    "z_step": "dz_dev_pct",
    "intensity": "intensity_pct",
}
# "blur" is per patch: each patch position scored against its own baseline along z. "blur_cross" is per slice, each
# tile against the other tiles at the same global depth (the report's cross-tile chart; needs every tile).
CROSS_CHANNEL = "blur_cross"
CHANNELS = ("blur", *SLICE_CHANNELS, CROSS_CHANNEL)

# Display range per volume: values at or below the floor are transparent. The local-blur floor keeps clean
# slices of the reference datasets nearly clear (see docs/validation.md). The per-slice volumes use the ranges of
# the report charts that show the same values (PANEL_CHANNELS), so what is bright in a chart is bright in the viewer.
DISPLAY = {
    "blur": (2.0, 8.0),
    "slice_blur": (1.5, 8.0),
    "detail_loss": (30.0, 90.0),  # % of the usual fine detail lost; 50 = the report's "obvious"
    "jitter": (0.16, 1.26),  # um (0.25-2 px at level 2)
    "decorrelation": (1.2, 3.0),
    "z_step": (10.0, 50.0),
    "intensity": (5.0, 30.0),
    "blur_cross": (1.5, 6.0),
}
# Each volume's values are rounded to a step of 1/2^k, which float32 holds exactly: Neuroglancer's readout prints the
# stored value in full, so 0.45 would read 0.44999998807907104, while 0.5 or 0.4375 read as written (k decimals at most).
READOUT_STEP = {
    "blur": 1 / 4,
    "slice_blur": 1 / 4,
    "detail_loss": 1.0,  # whole percent
    "jitter": 1 / 16,  # um
    "decorrelation": 1 / 8,
    "z_step": 1.0,  # whole percent
    "intensity": 1 / 4,  # percent
    "blur_cross": 1 / 4,
}
# The volume with each report chart's own values (keys: report.PANELS); a click on a chart turns it on.
PANEL_CHANNELS = {
    "blur": "slice_blur",
    "detail_loss": "detail_loss",
    "blur_cross": "blur_cross",
    "jitter": "jitter",
    "discontinuity": "decorrelation",
    "z_step": "z_step",
    "intensity": "intensity",
}
# Volumes switched on when the viewer jumps to an event of a kind (a blur event shows where in the tile it is
# blurry); kinds not listed (frame problems) show no volume, only their event boxes. Chart clicks use PANEL_CHANNELS.
FOCUS_CHANNELS = {
    "blur": ("blur",),
    "jitter": ("jitter",),
    "discontinuity": ("decorrelation",),
    "z_step": ("z_step",),
    "intensity": ("intensity",),
}
_PATCH_TO_METRIC = {"hf": "patch_hf", "mf": "patch_mf", "dcts": "patch_dcts"}
# Viewer layer name and colour (fixed categorical slot) per volume.
LABELS = {
    "blur": "QC: less fine detail, by patch",
    "slice_blur": "QC: less fine detail, by slice",
    "detail_loss": "QC: fine detail lost (%)",
    "jitter": "QC: sideways shift (um)",
    "decorrelation": "QC: change between slices (×)",
    "z_step": "QC: spacing off (%)",
    "intensity": "QC: brightness change (%)",
    "blur_cross": "QC: less fine detail than other stacks",
}
COLORS = {"blur": CATEGORICAL[1], "slice_blur": CATEGORICAL[7], "detail_loss": CATEGORICAL[5], "jitter": CATEGORICAL[0], "decorrelation": CATEGORICAL[6], "z_step": CATEGORICAL[2], "intensity": CATEGORICAL[3], "blur_cross": CATEGORICAL[4]}  # fmt: skip
# Written volumes: <analysis dir>/volumes/<channel>.ome.zarr (see write_volumes).
VOLUMES_DIR = "volumes"
# The flagged-range volume (`write_flagged`): each cell holds the number of the flagged range there, as the report
# numbers them (its table's #, worst-looking first; `report.step_order`), 0 where nothing is flagged. A viewer reads
# it out on hover, with each number's label from its segment properties.
FLAGGED = "flagged"
FLAGGED_LABEL = "QC: flagged range"
FLAGGED_PROPERTIES = "flagged_properties"


def depth_samples(shape: tuple[int, ...]) -> int:
    """3D samples per ray for a volume of `shape` cells: the next power of two at or above its longest side, so
    a ray along it samples every cell (the most the volume resolves; more only costs rendering time)."""
    return 2 ** math.ceil(math.log2(max(2, *shape)))


@dataclass(frozen=True)
class TileGeometry:
    setup: int
    offset: tuple[float, float, float]
    """World (x, y, z) of the tile's voxel 0, in level-0 voxels."""
    size: tuple[int, int]
    """Level-0 (width, height) in px."""
    z_factor: float
    """Level-0 slices per analyzed slice."""
    patch_px: float
    """Level-0 px per patch side."""
    z0: int
    """First analyzed slice, in analysis-level slices."""
    n: int
    """Number of analyzed slices."""


@dataclass(frozen=True)
class Grid:
    """World grid of the stitched volumes, (z, y, x) order, in level-0 voxels."""

    origin: tuple[float, float, float]
    cell: tuple[float, float, float]
    shape: tuple[int, int, int]

    def centers(self, start: tuple[int, ...], stop: tuple[int, ...]) -> list[np.ndarray]:
        return [o + (np.arange(a, b) + 0.5) * c for o, c, a, b in zip(self.origin, self.cell, start, stop, strict=True)]


def lateral_median(a: np.ndarray, radius: int = 1) -> np.ndarray:
    """nanmedian of (n, rows, cols) over each cell's (2r+1)² neighbourhood in its own slice; NaN cells stay NaN."""
    if radius <= 0:
        return a
    n, rows, cols = a.shape
    padded = np.pad(a, ((0, 0), (radius, radius), (radius, radius)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1,) * 2, axis=(1, 2))
    ordered = np.sort(windows.reshape(n, rows, cols, -1), axis=-1)  # NaNs sort last
    k = np.isfinite(ordered).sum(axis=-1, keepdims=True)
    lo = np.take_along_axis(ordered, np.maximum(k - 1, 0) // 2, axis=-1)[..., 0]
    hi = np.take_along_axis(ordered, k // 2, axis=-1)[..., 0]
    return np.where(np.isnan(a), np.nan, (lo + hi) / 2)


def field_gradient(
    grids: dict[str, np.ndarray], min_rel_mean: float = 0.6, floor: float | None = None
) -> dict[str, np.ndarray]:
    """One-sided sharpness across the field of view, per slice: log of fine-detail power (`hf`) in the left third
    of the tile over the right third (``x``; positive = left sharper), and top third over bottom third (``y``).
    Medians over tissue patches (`tissue_mask`, at `floor` if given); NaN where a side has no tissue. A light
    sheet degrading as it crosses the field, or a focus tilt, makes one side softer. Empty patches must not count:
    their noise reads as fine detail (an empty third came out 133x "sharper" than a tissue one)."""
    hf = np.asarray(grids["hf"], dtype=float)
    n, rows, cols = hf.shape
    keep = tissue_mask(grids, min_rel_mean, floor) if n else np.zeros(hf.shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        logs = np.where(keep & (hf > 0), np.log(np.where(hf > 0, hf, 1)), np.nan)
        cx, cy = max(1, cols // 3), max(1, rows // 3)
        side = lambda a: np.nanmedian(a.reshape(n, -1), axis=1) if a.size else np.full(n, np.nan)  # noqa: E731
        return {
            "x": side(logs[:, :, :cx]) - side(logs[:, :, cols - cx :]),
            "y": side(logs[:, :cy, :]) - side(logs[:, rows - cy :, :]),
        }


def tissue_floor(means: np.ndarray, min_contrast: float = 1.5, min_rel_mean: float = 0.6) -> float:
    """A tile's tissue brightness floor from all its patch means (n, rows, cols): the Otsu split of their logs,
    when it separates two populations (empty space and tissue, means at least `min_contrast` apart); else, for a
    tile that is tissue throughout, `min_rel_mean` x the median patch mean. A patch's mean is the same blurred or
    sharp, so unlike `fg_frac` this does not move with blur."""
    v = np.log(np.clip(means[np.isfinite(means)], 1e-3, None))
    if v.size == 0:
        return float("inf")
    if np.ptp(v) < 1e-6:  # all patches alike: nothing to split
        return float(min_rel_mean * np.exp(v[0]))
    t = otsu_threshold(v)
    lo, hi = v[v < t], v[v >= t]
    if lo.size and hi.size and np.exp(hi.mean() - lo.mean()) >= min_contrast:
        return float(np.exp(t))
    return float(min_rel_mean * np.exp(np.median(v)))


DATASET_FLOOR_FRAC = 0.75
"""A stack's tissue floor is at least this share of the dataset's median floor (`dataset_floor`)."""


def dataset_floor(out: Path, setups: list[int]) -> float | None:
    """The lowest tissue floor a stack may use: DATASET_FLOOR_FRAC x the median of the stacks' own floors
    (`tissue_floor`). A stack of empty background has no brightness split, and its fallback floor (a share of its
    own median) sits below that background, so every patch counted as tissue and noise read as fine detail and
    blur (fly data: such a stack's patches are all 200-214, its own floor 127, the dataset's 361). None without
    patch grids."""
    floors = []
    for s in setups:
        path = patches_path(out, s)
        if path.exists():
            with np.load(path) as data:
                floors.append(tissue_floor(np.asarray(data["mean"], dtype=float)))
    floors = [f for f in floors if np.isfinite(f)]
    return DATASET_FLOOR_FRAC * float(np.median(floors)) if floors else None


def tile_floor(means: np.ndarray, minimum: float | None = None) -> float:
    """A tile's tissue floor (`tissue_floor`), raised to the dataset's `minimum` (`dataset_floor`) when given."""
    own = tissue_floor(means)
    return own if minimum is None else max(own, minimum)


def structured(grids: dict[str, np.ndarray]) -> np.ndarray:
    """Patches with structure, not noise alone (`analyzer.TISSUE_MAX_HF`); NaN (flat) patches have none."""
    hf = np.asarray(grids["hf"])
    return np.isfinite(hf) & (hf < TISSUE_MAX_HF)


def tissue_mask(grids: dict[str, np.ndarray], min_rel_mean: float = 0.6, floor: float | None = None) -> np.ndarray:
    """Tissue patches of (n, rows, cols) grids: with structure (`structured`), at least the tile's `tissue_floor`
    (computed from these grids unless given), and at least `min_rel_mean` x their slice's median patch mean (skips
    lumen inside the tissue). The slice-relative test alone (`analyzer.tissue_patches`, all a streaming pass can do)
    lets empty patches through once a slice is more than half empty, at a tilted tissue surface."""
    means = np.asarray(grids["mean"])
    if means.size == 0:
        return np.zeros(means.shape, dtype=bool)
    floor = tissue_floor(means) if floor is None else floor
    med = np.median(means.reshape(means.shape[0], -1), axis=1)[:, None, None]
    return structured(grids) & (means >= floor) & (means >= min_rel_mean * med)


LOCAL_MOTION_UM = 1.256  # a patch's own shift for local motion, um (2 px at level 2)
LOCAL_WINDOW = 31  # slices: each patch's own baseline for the local measures (as the short detection baseline)


def _own_baseline(x: np.ndarray, keep: np.ndarray, window: int = LOCAL_WINDOW) -> np.ndarray:
    """Per patch position, the rolling median of (n, rows, cols) `x` over its tissue slices."""
    out = np.full(x.shape, np.nan)
    v = np.where(keep, x, np.nan)
    for iy in range(x.shape[1]):
        for ix in range(x.shape[2]):
            col = v[:, iy, ix]
            if np.isfinite(col).sum() >= 3:
                out[:, iy, ix] = detect.rolling_median(col, window, "mirror")
    return out


def _largest_cluster(mask: np.ndarray, value: np.ndarray | None = None) -> tuple[int, float, float, float]:
    """(size, centre row, centre col, max `value`) of the largest 4-connected cluster in a (rows, cols) mask."""
    lab, n = ndi.label(mask)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    rr, cc = np.nonzero(lab == k)
    peak = float(np.nanmax(value[lab == k])) if value is not None else np.nan
    return int(sizes[k - 1]), float(rr.mean()), float(cc.mean()), peak


def local_summaries(
    grids: dict[str, np.ndarray], keep: np.ndarray, px_um: float = REFERENCE_PIXEL_UM, min_um: float = LOCAL_MOTION_UM
) -> dict[str, np.ndarray]:
    """Per slice, from each tissue patch against the same patch of the previous slice (`analyzer.patch_pairs`),
    each patch judged against its own history (`LOCAL_WINDOW`) and against the rest of its slice:

    - ``local_dec_patches`` (+ ``_row``, ``_col``): the largest connected group of patches whose content stopped
      matching: decorrelation (1 - ``nc``) at least 3x both its own baseline and the slice's median, ``nc`` under
      0.5, and fine detail not halved (blur also decorrelates, and is scored as blur).
    - ``local_motion_patches`` (+ ``_row``, ``_col``, ``local_motion_px``): the largest group that shifted by
      `min_um` (1.26 um, 2 px at level 2) or more beyond the whole slice's shift, and 4x their own baseline: part of
      the sample moved, not the stage.
    - ``dec_field_frac``: the share of tissue patches decorrelating 1.5x their baseline. A stage step lowers the
      correlation everywhere; a region that fools the spacing estimate does not.
    - ``moving_frac``: the share of tissue patches that did not move with the slice: shifted 2 px or more beyond
      its shift, or too far to measure (beyond `analyzer.patch_pairs`' 8 px: the content moved further, or changed).
      About 0 when the whole field moved together (stage jitter); most of the tissue when the slice's shift followed
      something else (one bright object in sparse tissue). NaN where no tissue patch was compared."""
    n = keep.shape[0]
    nc = np.asarray(grids["nc"], dtype=float)
    d = 1 - nc
    use = keep & np.isfinite(d)
    base = _own_baseline(d, use)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        field = np.nanmedian(np.where(use, d, np.nan).reshape(n, -1), axis=1)[:, None, None]
        hf = np.asarray(grids["hf"], dtype=float)
        hf_rel = hf / _own_baseline(hf, keep & np.isfinite(hf))
        dec = use & (d >= 3 * base) & (d >= 3 * field) & (nc < 0.5) & ~(hf_rel < 0.5)
        m = np.hypot(np.asarray(grids["ly"], dtype=float), np.asarray(grids["lx"], dtype=float))
        muse = keep & np.isfinite(m)
        mbase = _own_baseline(m, muse)
        step = min_um / px_um  # the motion threshold in this tile's pixels
        mov = muse & (m >= step) & (m >= 4 * mbase)
        compared = use.reshape(n, -1).sum(axis=1)
        tissue = np.maximum(compared, 1)
        apart = use & ~(m < step)  # NaN shift: too far to measure, so not with the slice either
        out = {
            # NaN, not 0, where no patch was compared: "none of the field changed" would read as tissue.
            "dec_field_frac": np.where(compared > 0, (use & (d >= 1.5 * base)).reshape(n, -1).sum(axis=1) / tissue, np.nan),
            "moving_frac": np.where(compared > 0, apart.reshape(n, -1).sum(axis=1) / tissue, np.nan),
        }
    cl = np.array([_largest_cluster(dec[i]) for i in range(n)], dtype=float)
    out["local_dec_patches"], out["local_dec_row"], out["local_dec_col"] = cl[:, 0], cl[:, 1], cl[:, 2]
    cm = np.array([_largest_cluster(mov[i], m[i]) for i in range(n)], dtype=float)
    out["local_motion_patches"], out["local_motion_row"], out["local_motion_col"] = cm[:, 0], cm[:, 1], cm[:, 2]
    out["local_motion_px"] = cm[:, 3]
    return out


def _pixel_um(out: Path, setup: int) -> float:
    """The pixel size (um) a tile was analyzed at, from its metadata (the reference size for older analyses)."""
    try:
        return float(json.loads(meta_path(out, setup).read_text())["analyzer"]["pixel_size_um"])
    except (OSError, KeyError, ValueError, TypeError):
        return REFERENCE_PIXEL_UM


def tile_metrics(out: Path, setup: int, floor_min: float | None = None) -> dict[str, np.ndarray]:
    """A tile's per-slice metrics, with the patch metrics recomputed from its saved patch grids over the tile's
    tissue patches (`patch_summaries`, floor at least `floor_min`, the `dataset_floor`), when the grids exist.
    Everything that detects or scores reads these."""
    metrics = load_metrics(metrics_path(out, setup))
    path = patches_path(out, setup)
    if path.exists():
        grids = load_patches(path)
        if np.array_equal(grids["z"], metrics["z"]):
            metrics.update(patch_summaries(grids, _pixel_um(out, setup), floor_min))
    return metrics


def patch_summaries(
    grids: dict[str, np.ndarray], px_um: float = REFERENCE_PIXEL_UM, floor_min: float | None = None
) -> dict[str, np.ndarray]:
    """Per-slice patch metrics recomputed over `tissue_mask` (the analyzer's own use the slice-relative test only),
    as `analyzer.summarize_patches`: `patch_hf`, `patch_mf`, `patch_dcts`, `patch_an` (medians over tissue patches),
    `patch_sx`, `patch_sy` (their STRIPE_PERCENTILE), when the grids have them, `patch_frac` (their share) and
    `tissue_cov`, the share of patches with structure at or above the tile's tissue floor: how much of the slice is
    tissue, and `feature_cov`, the share of them with features (`analyzer.FEATURE_MIN_FS`, or `FEATURE_MIN_MF` in analyses without `fs`)."""
    means = np.asarray(grids["mean"])
    n = means.shape[0]
    floor = tile_floor(means, floor_min)
    keep = tissue_mask(grids, floor=floor)
    flat = lambda f: np.where(keep, grids[f], np.nan).reshape(n, -1)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # slices without tissue patches
        out = {f"patch_{f}": np.nanmedian(flat(f), axis=1) for f in ("hf", "mf", "dcts", "an") if f in grids}
        out |= {f"patch_{f}": np.nanpercentile(flat(f), STRIPE_PERCENTILE, axis=1) for f in ("sx", "sy") if f in grids}
    out["patch_frac"] = keep.reshape(n, -1).mean(axis=1)
    if "nc" in grids and np.isfinite(grids["nc"]).any():
        out.update(local_summaries(grids, keep, px_um))
    out["tissue_cov"] = (structured(grids) & (means >= floor)).reshape(n, -1).mean(axis=1)
    if "fs" in grids or "mf" in grids:  # of the patches too, those with features, not smooth haze
        if "fs" in grids and np.isfinite(grids["fs"]).any():  # the mid band over the noise floor (analyzer.FEATURE_MIN_FS); older analyses: mid/coarse power
            has = np.nan_to_num(np.asarray(grids["fs"], dtype=float), nan=0.0) >= FEATURE_MIN_FS
        else:
            has = np.nan_to_num(np.asarray(grids["mf"], dtype=float), nan=0.0) >= FEATURE_MIN_MF
        out["feature_cov"] = (structured(grids) & (means >= floor) & has).reshape(n, -1).mean(axis=1)
    return out


def blur_region(scores: np.ndarray, floor: float) -> tuple[tuple[int, int], tuple[int, int, int, int]] | None:
    """The blurriest patch of one slice's (rows, cols) local-blur scores and the patch bounds [r0, c0, r1, c1)
    of the connected region at or above `floor` around it (just that patch and its neighbours if it is below)."""
    if not np.isfinite(scores).any():
        return None
    iy, ix = np.unravel_index(int(np.nanargmax(scores)), scores.shape)
    lit, _ = ndi.label(np.nan_to_num(scores, nan=-np.inf) >= floor)
    if lit[iy, ix]:
        rr, cc = np.nonzero(lit == lit[iy, ix])
        box = (int(rr.min()), int(cc.min()), int(rr.max()) + 1, int(cc.max()) + 1)
    else:
        rows, cols = scores.shape
        box = (max(0, iy - 1), max(0, ix - 1), min(rows, iy + 2), min(cols, ix + 2))
    return (int(iy), int(ix)), box


def patch_blur_scores(
    grids: dict[str, np.ndarray], valid: np.ndarray, cfg: DetectConfig, radius: int = 1, floor_min: float | None = None
) -> np.ndarray:
    """(n, rows, cols) blur score, positive = blurrier than this patch position's own short/long baseline.

    Each tissue patch's metrics are first replaced by their median over its (2r+1)² neighbourhood, then
    combined exactly like the per-slice blur score (mean of oriented robust z-scores per baseline, the
    larger of the short and long versions), and the scores get the same neighbourhood median. Noise in
    single patches does not line up with its neighbours, a stripe or a defocused tile does, so pooling
    removes most of the speckle and keeps the real blur. Patches outside tissue are NaN.
    """
    hf = grids["hf"]
    n, rows, cols = hf.shape
    keep = tissue_mask(grids, floor=tile_floor(np.asarray(grids["mean"]), floor_min)) if n else np.zeros(hf.shape, bool)
    keep &= np.asarray(valid, dtype=bool)[:, None, None]
    pooled = {f: lateral_median(np.where(keep, grids[f], np.nan), radius) for f in _PATCH_TO_METRIC}
    out = np.full(hf.shape, np.nan, dtype=np.float32)
    for iy in range(rows):
        for ix in range(cols):
            v = keep[:, iy, ix]
            if v.sum() < 10:
                continue
            columns = {_PATCH_TO_METRIC[f]: pooled[f][:, iy, ix] for f in _PATCH_TO_METRIC}
            short, long = [], []
            for name, sign in BLUR_METRICS.items():
                if name not in columns:
                    continue
                x = blur_series(columns, name)
                short.append(sign * robust_z(x, cfg.short_window, v & np.isfinite(x)))
                long.append(sign * robust_z(x, cfg.long_window, v & np.isfinite(x)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                score = np.fmax(np.nanmean(short, axis=0), np.nanmean(long, axis=0))
            out[:, iy, ix] = np.where(v, score, np.nan)
    return lateral_median(out, radius)


class QCVolume:
    """Stitched score volumes for one analysis directory, computed lazily per tile and per requested box."""

    def __init__(self, out: str | Path, detect_config: DetectConfig | None = None):
        self.out = Path(out)
        self.detect_config = detect_config or DetectConfig()
        run = json.loads((self.out / "run.json").read_text())
        self.dataset = Dataset.from_xml(run["xml"])
        self.level = run["run"]["level"]
        self.setups = [
            s for s in run["setups"] if metrics_path(self.out, s).exists() and patches_path(self.out, s).exists()
        ]
        if not self.setups:
            raise FileNotFoundError(f"no stacks with metrics and patch grids under {self.out / 'metrics'}")
        self.tiles = {s: self._geometry(s) for s in self.setups}
        self.floor_min = dataset_floor(self.out, self.setups)
        self.grid = self._grid()
        self._scores: dict[int, dict[str, np.ndarray]] = {}
        self._locks: dict[int, threading.Lock] = {s: threading.Lock() for s in self.setups}
        self._cross: dict[int, np.ndarray] | None = None
        self._cross_lock = threading.Lock()

    def _geometry(self, setup: int) -> TileGeometry:
        tile = self.dataset.tiles[setup]
        meta = json.loads((self.out / "metrics" / f"tile_{setup}.json").read_text())
        dz, dy, _ = self.dataset.downsampling(setup, self.level)
        z0, z1 = meta["z_range"]
        return TileGeometry(
            setup=setup,
            offset=tuple(float(v) for v in tile.offset_vox),
            size=(int(tile.size_xyz[0]), int(tile.size_xyz[1])),
            z_factor=float(dz),
            patch_px=float(meta["analyzer"]["patch_size"]) * float(dy),
            z0=int(z0),
            n=int(z1 - z0),
        )

    def _grid(self) -> Grid:
        geoms = list(self.tiles.values())
        cell_xy = min(g.patch_px for g in geoms)
        cell_z = min(g.z_factor for g in geoms)
        x0 = min(g.offset[0] for g in geoms)
        y0 = min(g.offset[1] for g in geoms)
        z0 = min(g.offset[2] + g.z0 * g.z_factor for g in geoms)
        x1 = max(g.offset[0] + g.size[0] for g in geoms)
        y1 = max(g.offset[1] + g.size[1] for g in geoms)
        z1 = max(g.offset[2] + (g.z0 + g.n) * g.z_factor for g in geoms)
        shape = (math.ceil((z1 - z0) / cell_z), math.ceil((y1 - y0) / cell_xy), math.ceil((x1 - x0) / cell_xy))
        return Grid(origin=(z0, y0, x0), cell=(cell_z, cell_xy, cell_xy), shape=shape)

    def tile_scores(self, setup: int) -> dict[str, np.ndarray]:
        """Score arrays of one tile: ``blur`` (n, rows, cols) plus one (n,) array per slice channel."""
        hit = self._scores.get(setup)
        if hit is not None:
            return hit
        with self._locks[setup]:
            hit = self._scores.get(setup)
            if hit is not None:
                return hit
            metrics = tile_metrics(self.out, setup, self.floor_min)
            s = scores(metrics, self.detect_config, self.dataset.pixel_size_um(setup, self.level)[0])
            s["blur_max"] = np.fmax(s["blur_short"], s["blur_long"])
            s["detail_loss_pct"] = 100 * (1 - s["fine_detail_rel"])
            s["intensity_pct"] = 100 * np.abs(s["intensity_rel"])
            s["dz_dev_pct"] = 100 * np.abs(s["dz_rel"] - 1)
            valid = np.asarray(s["valid"], dtype=bool)
            grids = load_patches(patches_path(self.out, setup))
            result = {"blur": patch_blur_scores(grids, valid, self.detect_config, floor_min=self.floor_min)}
            for channel, column in SLICE_CHANNELS.items():
                result[channel] = np.where(valid, s[column], np.nan).astype(np.float32)
            result[CROSS_CHANNEL] = self._cross_tile()[setup]
            self._scores[setup] = result
            return result

    def _cross_tile(self) -> dict[int, np.ndarray]:
        """Per tile, the (n,) blur score against the other tiles at the same global depth, as in the report's
        cross-tile chart (`attribution.tile_findings`). Computed once, from every tile's metrics."""
        with self._cross_lock:
            if self._cross is not None:
                return self._cross
            metrics = {s: tile_metrics(self.out, s, self.floor_min) for s in self.setups}
            valid = {s: detect.tissue_mask(m, self.detect_config) for s, m in metrics.items()}
            z_factor = self.dataset.downsampling(self.setups[0], self.level)[0]
            offsets = global_z_offsets({s: self.dataset.tiles[s].offset_vox[2] for s in self.setups}, z_factor)
            z_ranges = {s: (int(m["z"][0]), int(m["z"][-1])) for s, m in metrics.items()}
            _, heat = tile_findings(metrics, valid, offsets, z_ranges)
            order = [int(s) for s in heat["setups"]] if heat else []
            out = {}
            for s in self.setups:
                g = self.tiles[s]
                arr = np.full(g.n, np.nan, dtype=np.float32)
                if s in order:
                    z = np.asarray(metrics[s]["z"], dtype=np.int64)
                    a0 = z_ranges[s][0] + offsets[s]  # global index of the tile's first analyzed slice
                    vals = heat["blur_cross_tile"][order.index(s)][a0 : a0 + z.size]
                    idx = z[: vals.size] - g.z0
                    ok = (idx >= 0) & (idx < g.n)
                    arr[idx[ok]] = vals[ok]
                out[s] = arr
            self._cross = out
            return out

    def fill(self, channel: str, start: tuple[int, int, int], stop: tuple[int, int, int]) -> np.ndarray:
        """Values of `channel` for grid cells [start, stop); 0 where no tile has a (positive) score.

        Where tiles overlap, the larger (worse) value wins. Values are rounded to the channel's `READOUT_STEP`.
        """
        if channel not in CHANNELS:
            raise KeyError(f"unknown channel {channel!r}; known: {CHANNELS}")
        zc, yc, xc = self.grid.centers(start, stop)
        out = np.zeros((zc.size, yc.size, xc.size), dtype=np.float32)
        for setup, g in self.tiles.items():
            xl, yl, zt, in_x, in_y, in_z = _cover(g, zc, yc, xc)
            if not (in_x.any() and in_y.any() and in_z.any()):
                continue
            data = self.tile_scores(setup)[channel]
            zi = np.flatnonzero(in_z)
            if channel == "blur":
                rows, cols = data.shape[1:]
                gy = np.floor(yl / g.patch_px).astype(np.int64)
                gx = np.floor(xl / g.patch_px).astype(np.int64)
                yi = np.flatnonzero(in_y & (gy < rows))
                xi = np.flatnonzero(in_x & (gx < cols))
                if not (yi.size and xi.size):
                    continue
                vals = data[np.ix_(zt[zi], gy[yi], gx[xi])]
            else:
                yi, xi = np.flatnonzero(in_y), np.flatnonzero(in_x)
                vals = np.broadcast_to(data[zt[zi]][:, None, None], (zi.size, yi.size, xi.size))
            sub = out[np.ix_(zi, yi, xi)]
            out[np.ix_(zi, yi, xi)] = np.fmax(sub, vals)
        np.nan_to_num(out, copy=False, nan=0.0)
        np.maximum(out, 0, out=out)
        step = READOUT_STEP[channel]
        return np.round(out / step) * np.float32(step)

    def fill_ids(
        self, ids: dict[int, np.ndarray], start: tuple[int, int, int], stop: tuple[int, int, int]
    ) -> np.ndarray:
        """Per-slice numbers over each tile's footprint for grid cells [start, stop): `ids` maps a tile to one
        number per analyzed slice (0 = none). Where tiles overlap, the lowest non-zero number wins."""
        zc, yc, xc = self.grid.centers(start, stop)
        out = np.zeros((zc.size, yc.size, xc.size), dtype=np.uint32)
        for setup, row in ids.items():
            if setup not in self.tiles:
                continue
            _, _, zt, in_x, in_y, in_z = _cover(self.tiles[setup], zc, yc, xc)
            zi, yi, xi = np.flatnonzero(in_z), np.flatnonzero(in_y), np.flatnonzero(in_x)
            if not (zi.size and yi.size and xi.size):
                continue
            vals = np.asarray(row, dtype=np.uint32)[zt[zi]][:, None, None]
            sub = out[np.ix_(zi, yi, xi)]
            out[np.ix_(zi, yi, xi)] = np.where((sub == 0) | ((vals > 0) & (vals < sub)), vals, sub)
        return out

    def event_box(self, setup: int, z_start: int, z_stop: int) -> list[float]:
        """World box [x0, y0, z0, x1, y1, z1] (level-0 voxels) of a tile's footprint over slices z_start..z_stop."""
        g = self.tiles[setup]
        ox, oy, oz = g.offset
        return [ox, oy, oz + z_start * g.z_factor, ox + g.size[0], oy + g.size[1], oz + (z_stop + 1) * g.z_factor]


def _cover(g: TileGeometry, zc: np.ndarray, yc: np.ndarray, xc: np.ndarray) -> tuple[np.ndarray, ...]:
    """Where tile `g` covers grid cell centres: x and y offsets into the tile, the tile slice per z centre (0 at its
    first analyzed slice), and the masks of the centres inside it along x, y and z."""
    xl, yl = xc - g.offset[0], yc - g.offset[1]
    zt = np.floor((zc - g.offset[2]) / g.z_factor).astype(np.int64) - g.z0
    return xl, yl, zt, (xl >= 0) & (xl < g.size[0]), (yl >= 0) & (yl < g.size[1]), (zt >= 0) & (zt < g.n)


def volume_path(out: str | Path, channel: str) -> Path:
    return Path(out) / VOLUMES_DIR / f"{channel}.ome.zarr"


def write_volumes(volume: QCVolume, chunk_z: int = 64) -> dict[str, Path]:
    """Write every score volume under ``<out>/volumes/<channel>.ome.zarr``, in the layout `serve` publishes: a
    single-scale OME-Zarr v0.5 group whose array ``s0`` holds the whole grid (float32, gzip, chunks of `chunk_z`
    slices by the full xy grid; chunks without a score are not stored). A static file server such as Fileglancer
    can then serve the overlays; nothing needs to run. Returns the group path per channel."""
    return {
        channel: _write_grid(volume, channel, "float32", lambda a, b, c=channel: volume.fill(c, a, b), chunk_z)
        for channel in CHANNELS
    }


def write_flagged(
    volume: QCVolume, ids: dict[int, np.ndarray], labels: list[str], descriptions: list[str], chunk_z: int = 64
) -> Path:
    """Write the flagged-range volume ``<out>/volumes/flagged.ome.zarr``: the per-slice range numbers `ids` over
    each tile's footprint (`QCVolume.fill_ids`), uint32 in the layout of `write_volumes`. Next to it, under
    ``flagged_properties/info``, Neuroglancer segment properties give number k its `labels[k - 1]` (shown on hover)
    and `descriptions[k - 1]`. Returns the group path."""
    group = _write_grid(volume, FLAGGED, "uint32", lambda a, b: volume.fill_ids(ids, a, b), chunk_z)
    props = flagged_properties_path(volume.out)
    props.mkdir(parents=True, exist_ok=True)
    info = {"@type": "neuroglancer_segment_properties", "inline": {
        "ids": [str(k) for k in range(1, len(labels) + 1)],
        "properties": [{"id": "label", "type": "label", "values": list(labels)},
                       {"id": "description", "type": "description", "values": list(descriptions)}],
    }}  # fmt: skip
    (props / "info").write_text(json.dumps(info, separators=(",", ":")))
    return group


def flagged_properties_path(out: str | Path) -> Path:
    return Path(out) / VOLUMES_DIR / FLAGGED_PROPERTIES


def _write_grid(
    volume: QCVolume, name: str, dtype: str, fill: Callable[[tuple, tuple], np.ndarray], chunk_z: int
) -> Path:
    """One volume on `volume`'s grid as ``<out>/volumes/<name>.ome.zarr`` (see `write_volumes`), filled a chunk row
    at a time by `fill(start, stop)`."""
    import tensorstore as ts

    g = volume.grid
    context = ts.Context({"data_copy_concurrency": {"limit": 2}, "file_io_concurrency": {"limit": 4}})
    group = volume_path(volume.out, name)
    if group.exists():
        shutil.rmtree(group)
    (group / "s0").mkdir(parents=True)
    ome = {"version": "0.5", "multiscales": [{
        "version": "0.5", "name": name,
        "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in ("z", "y", "x")],
        "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": [float(c) for c in g.cell]},
            {"type": "translation", "translation": [float(o) for o in g.origin]}]}],
    }]}  # fmt: skip
    (group / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}, indent=1)
    )
    spec = {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": str(group / "s0")},
        "metadata": {
            "shape": list(g.shape),
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [min(chunk_z, g.shape[0]), *g.shape[1:]]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "gzip", "configuration": {"level": 5}}],
            "fill_value": 0,
            "dimension_names": ["z", "y", "x"],
        },
        "create": True,
        "delete_existing": True,
    }  # fmt: skip
    arr = ts.open(spec, context=context).result()
    for z0 in range(0, g.shape[0], chunk_z):  # one chunk row at a time: bounded memory
        z1 = min(g.shape[0], z0 + chunk_z)
        arr[z0:z1].write(fill((z0, 0, 0), (z1, *g.shape[1:]))).result()
    return group
