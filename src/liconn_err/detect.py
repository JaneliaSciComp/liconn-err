"""Turn per-slice metrics of one tile into anomaly scores and events."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .analyzer import REFERENCE_PIXEL_UM

# Metric -> orientation; -1 means lower values indicate blur. Patch-based metrics only compare fine scales
# locally, so large objects (vessels) don't read as blur the way whole-slice power ratios do.
BLUR_METRICS = {"patch_hf": -1, "patch_mf": -1, "patch_dcts": -1}
# Power ratios change multiplicatively with both blur and content, so score them in log space.
LOG_METRICS = {"hf_ratio", "mf_ratio", "patch_hf", "patch_mf"}


def blur_series(m: dict[str, np.ndarray], name: str) -> np.ndarray:
    x = np.asarray(m[name], dtype=float)
    if name in LOG_METRICS:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, np.log(x), np.nan)
    return x


# Problems of single frames (camera / acquisition software), as opposed to the optics or the sample.
FRAME_KINDS = ("dropped_frame", "duplicate_frame", "unrelated_frame")
# Bad slices no other measure is judged on: the adjacent-slice ones (sideways shift, sudden change, spacing, local
# changes) skip them and the slice after them, and a mismatched slice is left out of every other score. The report's
# charts grey them out. A repeated slice still measures normally.
UNJUDGED_FRAMES = ("dropped_frame", "unrelated_frame")

STACK_KINDS = (
    "dropped_frame",
    "duplicate_frame",
    "saturation",
    "intensity",
    "blur",
    "jitter",
    "discontinuity",
    "z_step",
    "unrelated_frame",  # new kinds last: earlier kinds keep their colour slots
    "stripes",
    "directional_blur",
    "local_discontinuity",
    "local_motion",
)
"""Kinds flagged from one stack's own slices (`detect`)."""
PAIR_KINDS = ("seam",)
"""Kinds flagged between two neighbouring stacks, from their overlap (seams.seam_events)."""
EVENT_KINDS = STACK_KINDS + PAIR_KINDS  # new kinds last: earlier kinds keep their colour slots


@dataclass(frozen=True)
class DetectConfig:
    short_window: int = 31
    long_window: int = 801
    threshold: float = 4.0
    sustained_threshold: float = 3.0
    min_sustained: int = 15
    blur_min_loss: float = 0.15
    """Blur: at least this share of the fine detail gone at a range's worst slice (`detail_rel` at most 1 - this), as
    every other kind needs a minimum size: in a very steady stack a dip too small to see scores over the threshold."""
    merge_gap: int = 5
    min_fg_frac: float = 0.05
    min_tissue_cov: float = 0.1
    """Slices with less of their patches tissue (`tissue_cov`) are not scored: 4 of the 40 patches of 80 um in a
    slice. On one or two patches the patch measures are what those patches hold (aligned fibres read as directional
    blur), not how the slice was imaged."""
    min_usable_cov: float = 0.5
    """A shift, a correlation with the slice before, a spacing and the local changes compare two slices, and are
    taken only where both have at least this share of their patches tissue (`tissue_cov`); the x/y balance of fine
    detail (directional blur) needs it of its own slice. A slice that is mostly noise or empty space inside an
    otherwise good stack is skipped, and stays out of the baselines of those measures: there they measure the noise
    (Fly-B: 29 of 36 flagged shifts were under 0.45 um, 22 in slices under 20% foreground)."""
    edge_margin: int = 40
    jitter_min_um: float = 0.314
    """Jitter: the shift beyond its rolling median, um (half a pixel at level 2) ..."""
    jitter_max_moving: float = 0.5
    """... with at most this share of the tissue patches not moving with it (`moving_frac`): the whole image moved,
    not one bright object the slice's shift followed (Fly-B stack 308: on its worst slices 12 to 16 of its 13-17
    tissue patches stayed where they were)."""
    discontinuity_min_ratio: float = 1.8
    intensity_min_rel: float = 0.15
    step_min_rel: float = 0.3
    saturation_frac: float = 1e-3
    duplicate_ncc: float = 0.98
    unrelated_ncc: float = 0.3
    unrelated_rel: float = 0.5
    """...and under this fraction of the stack's usual neighbour correlation there (noise correlates weakly too)."""
    stripe_min_rel: float = 0.5
    """Stripes: the axis-line measure (`patch_sx` / `patch_sy`) at least this much above its long baseline."""
    local_min_patches: int = 2
    """Local discontinuity / motion: at least this many connected patches (qc.local_summaries)."""
    detect_stripes: bool = False
    """Off until calibrated: on the reference data every flagged slice was a straight vessel wall or tissue edge
    along an image axis, which puts power on the same spectral line (docs/validation.md). The scores are kept."""
    aniso_min_rel: float = 0.5
    """Directional blur: the x/y balance of high frequencies (`patch_an`) this much off its long baseline, either way."""
    seam_min_um: float = 1.5
    """Seam: neighbouring stacks' overlap lines up only after a sideways shift of at least this (um; 10 px at full
    resolution) ..."""
    seam_min_dz: int = 3
    """... or a depth offset of at least this many slices ..."""
    seam_min_gain: float = 0.2
    """... which raises the match (normalised cross-correlation of fine detail) by at least this ..."""
    seam_min_match: float = 0.4
    """... or nothing matches this well within the search (seams.SeamConfig: 10 um, 6 slices)."""
    seam_window: int = 5
    """Seam: a pair's offsets are judged as running medians over this many consecutive samples (seams.SeamConfig.every
    apart): the best-matching depth of a single sample is noisy (slices 1 um apart look alike), a registration error
    is a steady offset."""
    seam_min_samples: int = 2
    """Seam: at least this many consecutive samples off."""


@dataclass
class Event:
    kind: str
    setup: int
    z_start: int
    z_stop: int
    peak_z: int
    severity: float
    detail: dict = field(default_factory=dict)
    scope: str | None = None
    likely_source: str | None = None
    evidence: dict = field(default_factory=dict)
    links: dict = field(default_factory=dict)
    box: list[float] | None = None
    """World box [x0, y0, z0, x1, y1, z1] in level-0 voxels: the tile's footprint over the event's slices."""
    focus_xy: list[float] | None = None
    """World (x, y), level-0 voxels, of the worst spot at the peak slice (blur: the blurriest patch), if known."""
    focus_box: list[float] | None = None
    """World [x0, y0, x1, y1], level-0 voxels, of the blurry region around `focus_xy` at the peak slice (blur only)."""
    view_xy: list[float] | None = None
    """Without a worst spot (a change of the whole slice): world (x, y), level-0 voxels, of the middle of the stack's
    tissue at the peak slice, where the report's jump looks (report._tissue_centre)."""
    effect: float | None = None
    """How bad it looks, 0-1 (attribution.effect): unlike `severity`, comparable across tiles and kinds."""

    def to_dict(self) -> dict:
        return asdict(self)


def fill_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.all():
        return x
    if not ok.any():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    return np.interp(idx, idx[ok], x[ok])


def rolling_median(x: np.ndarray, window: int, mode: str = "nearest") -> np.ndarray:
    """Centred running median. The short window uses ``mode="mirror"``: with ``"nearest"`` an odd first or last
    slice repeats into its own baseline and cannot stand out. The long window keeps ``"nearest"``, as mirroring
    hundreds of slices would move the onset of a stripe near a stack end."""
    window = max(1, min(window, x.size))
    return ndi.median_filter(fill_nan(x), size=window, mode=mode)


def robust_scale(r: np.ndarray, valid: np.ndarray, clip: float = 3.5, iterations: int = 3) -> float:
    """MAD-based sigma, iteratively clipped so long anomalous runs don't inflate it."""
    v = r[valid & np.isfinite(r)]
    if v.size == 0:
        return 1.0
    scale = 0.0
    for _ in range(iterations):
        center = np.median(v)
        scale = 1.4826 * np.median(np.abs(v - center))
        if scale <= 0:
            break
        kept = v[np.abs(v - center) <= clip * scale]
        if kept.size == v.size or kept.size < 10:
            break
        v = kept
    return float(scale) if scale > 0 else float(np.std(v)) or 1.0


def robust_z(
    x: np.ndarray, window: int, valid: np.ndarray, mode: str = "nearest", valid_baseline: bool = False
) -> np.ndarray:
    """Residual from the rolling median over `window` slices, in robust sigmas of the `valid` slices. With
    `valid_baseline`, invalid slices (outside tissue) are left out of the median too, and bridged by
    interpolation."""
    base = rolling_median(np.where(valid, x, np.nan) if valid_baseline else x, window, mode)
    r = np.asarray(x, dtype=float) - base
    return r / robust_scale(r, valid)


def runs(mask: np.ndarray, merge_gap: int = 0, min_len: int = 1) -> list[tuple[int, int]]:
    """Inclusive (start, stop) index runs of True, merging runs separated by <= merge_gap."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > merge_gap + 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    stops = np.r_[idx[breaks], idx[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True) if b - a + 1 >= min_len]


def _dilate_forward(mask: np.ndarray, n: int = 1) -> np.ndarray:
    out = mask.copy()
    for k in range(1, n + 1):
        out[k:] |= mask[:-k]
    return out


def tissue_mask(m: dict[str, np.ndarray], cfg: DetectConfig) -> np.ndarray:
    """Slices inside tissue, away from its surfaces (where the axial PSF smears the edge and mimics blur)."""
    # Blur lowers contrast and so fg_frac; only an absolute floor is safe, or stripes get masked.
    fg = m.get("fg_frac", np.full(m["mean"].size, np.nan))
    inside = ~(np.isfinite(fg) & (fg < cfg.min_fg_frac))
    if "tissue_cov" in m:  # share of patches of tissue, by brightness and structure (qc.patch_summaries): blur-proof
        cov = np.asarray(m["tissue_cov"], dtype=float)
        inside &= ~(np.isfinite(cov) & (cov < cfg.min_tissue_cov))
    if cfg.edge_margin > 0 and inside.any() and not inside.all():
        inside = ndi.binary_erosion(inside, np.ones(2 * cfg.edge_margin + 1, bool), border_value=1)
    return inside & (m["std"] > 0)


def unrelated_frames(
    ncc: np.ndarray, valid: np.ndarray, threshold: float, relative: float = 0.5, window: int = 31
) -> np.ndarray:
    """Slices whose content does not match their neighbours': adjacent-slice correlation (``ncc1_all[k]``, slices
    k-1 and k) below `threshold` on both sides, or on the only side at the first or last slice. A step change in
    content (the sample moved) lowers one pair only, and is a discontinuity instead. Both slices of each pair must
    be in tissue; ordinary neighbours correlate at about 0.9.
    The correlation must also be under `relative` times the stack's usual one there (rolling median over `window`
    pairs): where little but noise is imaged, every pair of neighbours correlates weakly (about 0.15 in the dim
    parts of the fly data), and none of them is an unrelated frame."""
    ncc = np.asarray(ncc, dtype=float)
    v = np.asarray(valid, dtype=bool)
    n = ncc.size
    if n < 2:
        return np.zeros(n, dtype=bool)
    pair_ok = np.zeros(n, dtype=bool)
    pair_ok[1:] = v[:-1] & v[1:]
    usual = rolling_median(np.where(pair_ok, ncc, np.nan), window, "mirror") if pair_ok.any() else np.ones(n)
    low = np.zeros(n + 1, dtype=bool)  # low[k]: pair (k-1, k) is unrelated; low[0] and low[n] do not exist
    c = np.nan_to_num(ncc[1:], nan=1.0)
    low[1:n] = (c < threshold) & (c < relative * np.nan_to_num(usual[1:], nan=1.0))
    low[1:n] &= v[:-1] & v[1:]
    exists = np.zeros(n + 1, dtype=bool)
    exists[1:n] = True
    before, after = low[:n], low[1:]  # pairs (k-1, k) and (k, k+1)
    return v & (before | ~exists[:n]) & (after | ~exists[1:]) & (before | after)


def scores(
    metrics: dict[str, np.ndarray], cfg: DetectConfig, px_um: float = REFERENCE_PIXEL_UM
) -> dict[str, np.ndarray]:
    """Per-slice anomaly scores (positive = worse) and boolean masks per event kind."""
    m = {k: np.asarray(v, dtype=float) for k, v in metrics.items()}
    n = m["mean"].size
    nan = np.full(n, np.nan)
    valid = tissue_mask(m, cfg)
    out: dict[str, np.ndarray] = {"valid": valid}
    short = cfg.short_window
    # Baselines over tissue slices only: empty slices beyond the tissue (patch_hf ~14 there vs ~0.2 in tissue)
    # would otherwise pull the median near the surfaces.
    rz = lambda x, w, mode="nearest": robust_z(x, w, valid, mode, valid_baseline=True)  # noqa: E731
    rm = lambda x, w, mode="nearest": rolling_median(np.where(valid, x, np.nan), w, mode)  # noqa: E731
    # Measures between a slice and the one before it need both mostly tissue (`min_usable_cov`), the x/y balance its
    # own slice: slices of mostly noise or empty space in an otherwise good stack are left out of them and of their
    # baselines.
    cov = np.asarray(m.get("tissue_cov", nan), dtype=float)
    enough = ~(np.isfinite(cov) & (cov < cfg.min_usable_cov))
    use = valid & enough
    pair = valid & enough
    pair[1:] &= enough[:-1]
    rzp = lambda x, w, mode="nearest": robust_z(x, w, pair, mode, valid_baseline=True)  # noqa: E731
    rmp = lambda x, w, mode="nearest": rolling_median(np.where(pair, x, np.nan), w, mode)  # noqa: E731
    rzu = lambda x, w, mode="nearest": robust_z(x, w, use, mode, valid_baseline=True)  # noqa: E731
    rmu = lambda x, w, mode="nearest": rolling_median(np.where(use, x, np.nan), w, mode)  # noqa: E731

    blur_short, blur_long = [], []
    for name, sign in BLUR_METRICS.items():
        if name in m and np.isfinite(m[name]).any():
            x = blur_series(m, name)
            blur_short.append(sign * rz(x, short, "mirror"))
            blur_long.append(sign * rz(x, cfg.long_window))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # slices without tissue patches have no patch metrics
        out["blur_short"] = np.nanmean(blur_short, axis=0) if blur_short else nan
        out["blur_long"] = np.nanmean(blur_long, axis=0) if blur_long else nan

    base_mean = rm(m["mean"], short, "mirror")
    out["intensity_rel"] = m["mean"] / np.where(base_mean == 0, np.nan, base_mean) - 1
    out["intensity_z"] = rz(m["mean"], short, "mirror")

    sy, sx = fill_nan(m["shift_y"]), fill_nan(m["shift_x"])
    resid = np.hypot(sy - rmp(sy, short, "mirror"), sx - rmp(sx, short, "mirror"))
    resid[~np.isfinite(m["shift_y"])] = 0
    out["jitter_px"] = resid
    out["jitter_um"] = resid * px_um
    out["jitter_score"] = resid / robust_scale(resid, pair)

    if "ncc1_mid" in m:
        out["discontinuity_score"] = -rzp(m["ncc1_mid"], short, "mirror")
        base_dec = 1 - rmp(m["ncc1_mid"], short, "mirror")
        out["decorrelation_ratio"] = (1 - m["ncc1_mid"]) / np.where(base_dec > 0, base_dec, np.nan)
    else:
        out["discontinuity_score"] = out["decorrelation_ratio"] = nan

    dz = m.get("dz_um", nan)
    with np.errstate(divide="ignore", invalid="ignore"):  # a stack with no usable pair has no normal spacing
        out["dz_rel"] = dz / rmp(dz, cfg.long_window)
    out["z_step_score"] = np.abs(rzp(dz, short, "mirror"))

    # Stripes and shadows along either image axis; directional blur from the x/y balance of fine detail.
    stripe_z, stripe_rel = [], []
    for axis in ("x", "y"):
        v = m.get(f"patch_s{axis}", nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            stripe_z.append(rz(np.where(v > 0, np.log(v), np.nan), short, "mirror"))
            stripe_rel.append(v / rm(v, cfg.long_window))
    out["stripe_x_score"], out["stripe_y_score"] = stripe_z
    out["stripe_x_rel"], out["stripe_y_rel"] = stripe_rel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["stripe_score"] = np.fmax(*stripe_z)
    out["stripe_rel"] = np.where(np.nan_to_num(stripe_z[0], nan=-np.inf) >= np.nan_to_num(stripe_z[1], nan=-np.inf),
                                 stripe_rel[0], stripe_rel[1])  # fmt: skip
    an = m.get("patch_an", nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["aniso_score"] = np.abs(rzu(np.where(an > 0, np.log(an), np.nan), short, "mirror"))
        out["aniso_rel"] = an / rmu(an, cfg.long_window)

    thr = cfg.threshold
    masks = {
        "dropped_frame": (m["zero_frac"] > 0.5) | (m["std"] == 0),
        "saturation": np.nan_to_num(m.get("sat_frac", nan)) > cfg.saturation_frac,
        "duplicate_frame": np.nan_to_num(m.get("ncc1_high", nan)) > cfg.duplicate_ncc,
        "unrelated_frame": unrelated_frames(m.get("ncc1_all", nan), valid, cfg.unrelated_ncc, cfg.unrelated_rel),
    }
    # An unrelated frame explains every other score on it; jitter and the like on the next slice are handled below.
    valid = valid & ~masks["unrelated_frame"]
    pair = pair & ~masks["unrelated_frame"]
    use = use & ~masks["unrelated_frame"]
    masks["intensity"] = (
        valid & (np.abs(out["intensity_z"]) > thr) & (np.abs(out["intensity_rel"]) > cfg.intensity_min_rel)
    )
    sustained = np.zeros(n, dtype=bool)
    for a, b in runs(np.nan_to_num(out["blur_long"]) > cfg.sustained_threshold, cfg.merge_gap, cfg.min_sustained):
        sustained[a : b + 1] = True
    masks["blur"] = valid & ((np.nan_to_num(out["blur_short"]) > thr) | sustained)
    # The minimum size, per flagged range at its worst-scoring slice, as `detect` measures it (`detail_rel`); applied
    # here so every mask that leaves out blurry slices leaves out the same ones. Unmeasured ranges stay.
    if cfg.blur_min_loss > 0:
        sev = np.nan_to_num(np.fmax(out["blur_short"], out["blur_long"]))
        for a, b in runs(masks["blur"], cfg.merge_gap):
            peak = a + int(np.argmax(sev[a : b + 1]))
            rel = detail_rel(m, out["valid"], a, b, peak, cfg.long_window)
            if rel is not None and rel > 1 - cfg.blur_min_loss:
                masks["blur"][a : b + 1] = False
    # Fine detail in plain terms, per slice (a readout, not a rule): as `detail_rel`, over this stack's valid slices
    # within the long window, but leaving out every flagged blur slice, so a long blur does not lower its own level.
    fine = next((k for k in ("patch_hf", "hf_ratio") if k in m and np.isfinite(m[k]).any()), None)
    if fine is None:
        out["fine_detail_rel"] = nan
    else:
        usual = rolling_median(np.where(valid & ~masks["blur"], m[fine], np.nan), cfg.long_window)
        out["fine_detail_rel"] = np.where(valid, m[fine] / np.where(usual > 0, usual, np.nan), np.nan)
    # Blurry, dim or empty slices make shift and correlation estimates unreliable.
    confounded = _dilate_forward(
        masks["blur"] | masks["intensity"] | np.logical_or.reduce([masks[k] for k in UNJUDGED_FRAMES])
    )
    # The tissue moved with the shift (a stage move), measured where patch grids were saved.
    with_tissue = ~(m.get("moving_frac", nan) > cfg.jitter_max_moving)
    masks["jitter"] = (
        pair & ~confounded & with_tissue & (out["jitter_score"] > thr) & (resid * px_um > cfg.jitter_min_um)
    )
    masks["discontinuity"] = (
        pair
        & ~confounded
        & (np.nan_to_num(out["discontinuity_score"]) > thr)
        & (np.nan_to_num(out["decorrelation_ratio"]) > cfg.discontinuity_min_ratio)
    )
    masks["z_step"] = (
        pair
        & ~confounded
        & (np.nan_to_num(out["z_step_score"]) > thr)
        & (np.abs(np.nan_to_num(out["dz_rel"], nan=1.0) - 1) > cfg.step_min_rel)
    )
    masks["stripes"] = (
        valid
        & (np.nan_to_num(out["stripe_score"]) > thr)
        & (np.nan_to_num(out["stripe_rel"]) >= 1 + cfg.stripe_min_rel)
    )
    if not cfg.detect_stripes:
        masks["stripes"] = np.zeros(n, dtype=bool)
    off = np.abs(np.log(np.where(out["aniso_rel"] > 0, out["aniso_rel"], 1.0)))
    # Strong blur leaves mostly isotropic noise in the high band, which moves the balance toward 1 on its own.
    masks["directional_blur"] = (
        use & ~masks["blur"] & (np.nan_to_num(out["aniso_score"]) > thr) & (off >= np.log(1 + cfg.aniso_min_rel))
    )
    # Part of the field stops matching, or moves on its own (per-patch measures, qc.local_summaries).
    lp = cfg.local_min_patches
    masks["local_discontinuity"] = (
        pair & ~confounded & ~masks["discontinuity"] & (np.nan_to_num(m.get("local_dec_patches", nan)) >= lp)
    )
    masks["local_motion"] = pair & ~confounded & (np.nan_to_num(m.get("local_motion_patches", nan)) >= lp)
    for kind, mask in masks.items():
        out[f"is_{kind}"] = mask
    return out


def _num(v: float) -> float | None:
    return round(float(v), 3) if np.isfinite(v) else None


def surface_distance(m: dict[str, np.ndarray], a: int, b: int, cfg: DetectConfig, peak: int | None = None) -> dict:
    """Slices from event slices a..b (indices) to the nearest no-tissue slice (`fg_frac` under the floor) above
    (``to_surface_top``) and below (``to_surface_bottom``); None where the stack ends inside tissue. A tilted
    tissue surface leaves partly empty slices that read as blur next to it (attribution: `surface_slices`).
    With `tissue_cov`, also ``coverage_rel``: the share of the `peak` slice that is tissue, relative to the
    tile's median over its tissue slices; near 1 means the slice is full, so its blur is not the surface's."""
    fg = np.asarray(m.get("fg_frac", np.full(np.asarray(m["mean"]).size, np.nan)), dtype=float)
    empty = np.isfinite(fg) & (fg < cfg.min_fg_frac)
    above, below = np.flatnonzero(empty[:a]), np.flatnonzero(empty[b + 1 :])
    out = {
        "to_surface_top": int(a - above[-1]) if above.size else None,
        "to_surface_bottom": int(below[0] + 1) if below.size else None,
    }
    cov = m.get("tissue_cov")
    if cov is not None and peak is not None:
        cov = np.asarray(cov, dtype=float)
        ref = np.nanmedian(np.where(~empty, cov, np.nan)) if (~empty).any() else np.nan
        if np.isfinite(ref) and ref > 0 and np.isfinite(cov[peak]):
            out["coverage_rel"] = round(float(cov[peak] / ref), 3)
    return out


def detail_rel(
    m: dict, valid: np.ndarray, a: int, b: int, peak: int, window: int, columns: tuple[str, ...] = ("patch_hf", "hf_ratio")
) -> float | None:
    """Blur effect size in plain terms: fine-detail power (`patch_hf`, else `hf_ratio`) at `peak` divided by its
    median over this tile's other valid slices within ±window/2 (the event's own slices a..b excluded). With
    `columns` ("patch_mf", "mf_ratio") the same for the mid-size detail."""
    fine = next((k for k in columns if k in m and np.isfinite(m[k]).any()), None)
    if fine is None:
        return None
    x = np.asarray(m[fine], dtype=float)
    ref = np.zeros(x.size, dtype=bool)
    ref[max(0, peak - window // 2) : peak + window // 2 + 1] = True
    ref[a : b + 1] = False
    v = x[ref & np.asarray(valid, dtype=bool) & np.isfinite(x)]
    if v.size < 10 or not np.isfinite(x[peak]) or np.median(v) <= 0:
        return None
    return float(x[peak] / np.median(v))


_SEVERITY = {
    "dropped_frame": lambda s, m: np.ones_like(m["mean"]),
    "duplicate_frame": lambda s, m: m.get("ncc1_high", np.zeros_like(m["mean"])),
    "saturation": lambda s, m: m.get("sat_frac", np.zeros_like(m["mean"])),
    "intensity": lambda s, m: np.abs(s["intensity_z"]),
    "blur": lambda s, m: np.fmax(s["blur_short"], s["blur_long"]),
    # Its flagged slices only: a range merges them across gaps, where a shift the tissue did not follow may be larger.
    "jitter": lambda s, m: np.where(s["is_jitter"], s["jitter_score"], 0),
    "discontinuity": lambda s, m: s["discontinuity_score"],
    "z_step": lambda s, m: s["z_step_score"],
    "unrelated_frame": lambda s, m: 1 - _neighbour_ncc(m.get("ncc1_all", np.ones_like(m["mean"]))),
    "stripes": lambda s, m: s["stripe_score"],
    "directional_blur": lambda s, m: s["aniso_score"],
    "local_discontinuity": lambda s, m: m.get("local_dec_patches", np.zeros_like(m["mean"])),
    "local_motion": lambda s, m: m.get("local_motion_px", np.zeros_like(m["mean"])),
}


def _neighbour_ncc(ncc: np.ndarray) -> np.ndarray:
    """Per slice, the lower correlation with its previous and next slice."""
    c = np.asarray(ncc, dtype=float)
    prev = c.copy()
    prev[0] = np.nan
    nxt = np.r_[c[1:], np.nan]
    return np.fmin(prev, nxt)


_PAIR_KINDS = ("jitter", "discontinuity", "z_step", "local_discontinuity", "local_motion", "dropped_frame",
               "duplicate_frame", "unrelated_frame")  # fmt: skip
"""Kinds measured between a slice and the one before it: their `detail.tissue` is the lower of the two."""


def detect(
    setup: int, metrics: dict[str, np.ndarray], cfg: DetectConfig | None = None, px_um: float = REFERENCE_PIXEL_UM
) -> tuple[list[Event], dict]:
    """Events of one tile from its per-slice metrics, analyzed at pixel size `px_um` (thresholds are in um)."""
    cfg = cfg or DetectConfig()
    s = scores(metrics, cfg, px_um)
    z = np.asarray(metrics["z"], dtype=int)
    m = {k: np.asarray(v, dtype=float) for k, v in metrics.items()}
    events = []
    for kind in STACK_KINDS:
        sev = np.nan_to_num(_SEVERITY[kind](s, m))
        for a, b in runs(s[f"is_{kind}"], cfg.merge_gap):
            peak = a + int(np.argmax(sev[a : b + 1]))
            detail = {"n_slices": int(b - a + 1)}
            if kind in FRAME_KINDS and (a == 0 or b == z.size - 1):
                detail["stack_end"] = "first" if a == 0 else "last"  # grouped by position, not depth (report)
            if kind == "jitter":
                detail["max_shift_px"] = float(s["jitter_px"][a : b + 1][s["is_jitter"][a : b + 1]].max())
                if "moving_frac" in m:  # about 0 when the whole field moved together (stage)
                    detail["moving_frac"] = _num(m["moving_frac"][peak])
            elif kind == "intensity":
                detail["rel_change"] = float(s["intensity_rel"][peak])
            elif kind == "z_step":
                detail["dz_rel"] = float(s["dz_rel"][peak])
                detail["dz_um"] = float(m["dz_um"][peak])
                if "dec_field_frac" in m:  # a stage step decorrelates every patch
                    detail["field_frac"] = _num(m["dec_field_frac"][peak])
                if "moving_frac" in m and m["moving_frac"][peak] > cfg.jitter_max_moving:
                    # The slice's shift was not its tissue's: its patches were compared misaligned, and all decorrelate.
                    detail["misaligned"] = True
            elif kind in ("local_discontinuity", "local_motion"):
                key = "local_dec" if kind == "local_discontinuity" else "local_motion"
                detail["patches"] = int(m[f"{key}_patches"][peak])
                detail["patch_row"], detail["patch_col"] = _num(m[f"{key}_row"][peak]), _num(m[f"{key}_col"][peak])
                if kind == "local_motion":
                    detail["shift_px"] = _num(m["local_motion_px"][peak])
            elif kind == "stripes":
                axis = "x" if np.nan_to_num(s["stripe_x_score"][peak], nan=-np.inf) >= np.nan_to_num(
                    s["stripe_y_score"][peak], nan=-np.inf) else "y"  # fmt: skip
                detail["axis"] = axis
                detail["rel_change"] = float(s[f"stripe_{axis}_rel"][peak])
            elif kind == "directional_blur":
                rel = float(s["aniso_rel"][peak])
                detail["aniso_rel"] = rel
                detail["softer_along"] = "x" if rel < 1 else "y"
            elif kind == "unrelated_frame":
                c = m["ncc1_all"]
                detail["ncc_prev"] = float(c[peak]) if peak > 0 else None
                detail["ncc_next"] = float(c[peak + 1]) if peak + 1 < c.size else None
            elif kind == "blur":
                detail.update(surface_distance(m, a, b, cfg, peak))
                detail["sustained"] = bool(np.nan_to_num(s["blur_long"][a : b + 1]).max() > cfg.sustained_threshold)
                detail["detail_rel"] = detail_rel(m, s["valid"], a, b, peak, cfg.long_window)
                # Mid-size detail the same way: blur takes the fine detail first, other tissue changes both alike.
                detail["mid_rel"] = detail_rel(m, s["valid"], a, b, peak, cfg.long_window, ("patch_mf", "mf_ratio"))
            for key, name in (("tissue_cov", "tissue"), ("feature_cov", "features")):
                if key in m:  # the share of tissue patches (with features) where it was measured: both slices of a pair check
                    near = m[key][max(0, peak - 1) : peak + 1] if kind in _PAIR_KINDS else m[key][peak : peak + 1]
                    if np.isfinite(near).any():
                        detail[name] = round(float(np.nanmin(near)), 3)
            events.append(Event(kind, setup, int(z[a]), int(z[b]), int(z[peak]), float(sev[peak]), detail))
    return events, s
