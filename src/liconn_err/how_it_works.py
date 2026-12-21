"""The output root's how-it-works page: every check from one line to its math, with the numbers filled in from the
code's defaults when the page is written (`write_index` writes it next to the index), so they cannot drift from what
the reports use."""

from __future__ import annotations

import html
import inspect
import math
import re
from datetime import date
from importlib import resources
from pathlib import Path

from . import qc
from .analyzer import DEFAULT_BANDS_UM, DIRECTION_BAND, REFERENCE_PIXEL_UM, TISSUE_MAX_HF, AnalyzerConfig, patch_pairs
from .attribution import MAJOR_SLICES, OBVIOUS, OBVIOUS_AT, VISIBLE, AttributionConfig
from .config import write_text_atomic
from .detect import DetectConfig
from .evidence import EDGE_CALIBRATION, SOFT_STRIP, EvidenceConfig
from .seams import SeamConfig, usable_rows

PAGE = "how-it-works.html"


def _g(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}g}"


def _pct(x: float) -> str:
    return f"{100 * x:g}%"


def _default(func, name: str):
    return inspect.signature(func).parameters[name].default


def _band(lo_hi: tuple[float, float]) -> tuple[str, str]:
    lo, hi = lo_hi
    return f"{lo:.3f}–{hi:.3f}", f"{1 / hi:.1f}–{1 / lo:.1f}" if lo > 0 else f"{1 / hi:.1f}+"


def _effect_rows() -> str:
    """How bad: each kind's measurement where it is visible up close (effect VISIBLE) and obvious (OBVIOUS_AT)."""
    v = VISIBLE / OBVIOUS  # the measurement at "visible up close", as a share of the obvious one

    def blur(m: float) -> str:
        return f"{_pct(round(1 - m, 2))} left"

    def spacing(m: float) -> str:
        return f"{1 + m:g}× (or {max(0, 1 - m):g}×) the usual" if m < 1 else f"{1 + m:g}× the usual (a skipped plane)"

    rows = [
        ("blur", "fine detail left", blur),
        ("sideways shift", "shift", lambda m: f"{m:g} µm"),
        ("brightness jump", "change", _pct),
        ("spacing jump", "spacing", spacing),
        ("saturation", "saturated pixels", lambda m: _pct(round(m, 4))),
        ("blur along one axis", "x/y balance off its usual", lambda m: f"{math.exp(m):.2g}× either way"),
        ("local change", "touching patches that stop matching", lambda m: f"{math.ceil(m - 1e-9):g}"),
        ("local motion", "the region's own shift", lambda m: f"{m:g} µm"),
        ("seam", "offset from lining up", lambda m: f"{m:g} µm"),
    ]
    keys = ("blur", "jitter", "intensity", "z_step", "saturation", "directional_blur", "local_discontinuity",
            "local_motion", "seam")  # fmt: skip
    out = []
    for key, (name, measure, fmt) in zip(keys, rows, strict=True):
        m = OBVIOUS_AT[key]
        out.append(f"<tr><td>{name}</td><td>{measure}</td><td>{fmt(round(v * m, 4))}</td><td>{fmt(m)}</td></tr>")
    out.append("<tr><td>bad slices</td><td></td><td></td><td>always: a whole slice is wrong</td></tr>")
    return "\n".join(out)


def values() -> dict[str, str]:
    """Every number the page quotes, from the code's defaults."""
    dc, ac, ec, sc = DetectConfig(), AttributionConfig(), EvidenceConfig(), SeamConfig()
    an = AnalyzerConfig()
    bands = {k: _band(DEFAULT_BANDS_UM[k]) for k in ("low", "mid", "high")}
    direction = (DIRECTION_BAND[0] + DIRECTION_BAND[1]) / 2 / REFERENCE_PIXEL_UM, DIRECTION_BAND[1] / REFERENCE_PIXEL_UM
    calib = [(x, y) for x, y in EDGE_CALIBRATION if 0 < x < 1]
    return {
        "written": date.today().isoformat(),
        # The shared recipe
        "threshold": _g(dc.threshold), "short_window": str(dc.short_window), "long_window": str(dc.long_window),
        "half_long": str(dc.long_window // 2), "merge_gap": str(dc.merge_gap),
        # Tissue
        "patch_um": f"{an.patch_um:.0f}", "patch_px": str(round(an.patch_um / REFERENCE_PIXEL_UM)),
        "pixel_um": f"{REFERENCE_PIXEL_UM:.2f}",
        "floor_contrast": _g(_default(qc.tissue_floor, "min_contrast")),
        "floor_rel": _g(_default(qc.tissue_floor, "min_rel_mean")),
        "min_rel_mean": _g(_default(qc.tissue_mask, "min_rel_mean")),
        "dataset_floor_frac": _g(qc.DATASET_FLOOR_FRAC), "tissue_max_hf": _g(TISSUE_MAX_HF),
        "min_tissue_cov": _pct(dc.min_tissue_cov), "cov_patches": str(math.ceil(dc.min_tissue_cov * 40 - 1e-9)),
        "min_usable_cov": _pct(dc.min_usable_cov), "usable_patches": str(math.ceil(dc.min_usable_cov * 40 - 1e-9)),
        "min_fg_frac": _pct(dc.min_fg_frac), "edge_margin": str(dc.edge_margin),
        # Fine detail
        "window_alpha": _g(an.window_alpha),
        "band_low": bands["low"][0], "period_low": bands["low"][1],
        "band_mid": bands["mid"][0], "period_mid": bands["mid"][1],
        "band_high": bands["high"][0], "period_high": bands["high"][1],
        "direction_periods": f"{1 / direction[1]:.1f}–{1 / direction[0]:.1f}",
        # The kinds
        "blur_min_loss": _pct(dc.blur_min_loss), "blur_max_left": _g(1 - dc.blur_min_loss),
        "sustained_threshold": _g(dc.sustained_threshold), "min_sustained": str(dc.min_sustained),
        "surface_slices": str(ac.surface_slices), "partial_coverage": _g(ac.partial_coverage),
        "aniso_factor": _g(1 + dc.aniso_min_rel),
        "phase_max_freq": f"{an.phase_max_freq_um:.2f}", "jitter_um": f"{dc.jitter_min_um:.2f}",
        "jitter_max_moving": _pct(dc.jitter_max_moving), "jitter_max_moving_frac": _g(dc.jitter_max_moving),
        "pair_max_px": f"{_default(patch_pairs, 'max_local'):g}",
        "disc_ratio": _g(dc.discontinuity_min_ratio),
        "step_min": _pct(dc.step_min_rel), "step_min_frac": _g(dc.step_min_rel),
        "intensity_min": _pct(dc.intensity_min_rel), "intensity_min_frac": _g(dc.intensity_min_rel),
        "duplicate_ncc": _g(dc.duplicate_ncc), "unrelated_ncc": _g(dc.unrelated_ncc), "unrelated_rel": _g(dc.unrelated_rel),
        "saturation": _pct(dc.saturation_frac),
        "local_min": str(dc.local_min_patches), "local_window": str(qc.LOCAL_WINDOW),
        "local_motion_um": f"{qc.LOCAL_MOTION_UM:.2f}",
        # Seams
        "seam_um": _g(dc.seam_min_um), "seam_dz": str(dc.seam_min_dz), "seam_gain": _g(dc.seam_min_gain),
        "seam_match": _g(dc.seam_min_match), "seam_window": str(dc.seam_window), "seam_samples": str(dc.seam_min_samples),
        "seam_every": str(sc.every), "seam_detail_um": _g(sc.detail_um), "seam_max_um": _g(sc.max_shift_um),
        "seam_max_dz": str(sc.max_dz), "seam_min_tissue": _pct(_default(usable_rows, "min_tissue")),
        # Problems, how bad
        "z_tolerance": str(ac.z_tolerance), "min_tiles": str(ac.min_tiles_for_sample_wide),
        "sample_wide": _pct(ac.sample_wide_fraction), "min_cluster": str(ac.min_cluster),
        "group_gap": str(_group_gap()), "major_slices": str(MAJOR_SLICES), "effect_rows": _effect_rows(),
        # Cause check
        "overlap_half": str(ec.overlap_half), "overlap_gap": str(ec.overlap_gap), "soft_strip": _g(SOFT_STRIP),
        "worse": _g(ec.worse), "same_lo": _g(ec.same[0]), "same_hi": _g(ec.same[1]), "edge_crop_um": _g(ec.edge_crop_um),
        "reference_margin": str(ec.reference_margin),
        "calib_head": "".join(f"<th>{_pct(x)}</th>" for x, _ in calib),
        "calib_row": "".join(f"<td>{y:.2f}×</td>" for _, y in calib),
        "edge_blur_margin": _g(ec.edge_blur_margin), "edge_tissue_margin": _g(ec.edge_tissue_margin),
        "edges_intact": _g(ec.edges_intact), "field_wide": _pct(ec.field_wide), "local_frac": _pct(ec.local),
        "events_per_issue": str(ec.events_per_issue), "max_events": str(ec.max_events),
    }  # fmt: skip


def _group_gap() -> int:
    from .report import group_issues  # report imports this module's neighbours; keep the import local

    return _default(group_issues, "gap")


def render() -> str:
    """The page, with every {{name}} filled in (`values`); a name the template uses but `values` lacks is an error."""
    vals = values()
    page = resources.files("liconn_err").joinpath("how_it_works.html").read_text()
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", page)) - vals.keys())
    if missing:
        raise KeyError(f"how-it-works page: no value for {missing}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: vals[m[1]] if m[1].endswith("_rows") or m[1].startswith("calib") else
                  html.escape(vals[m[1]]), page)  # fmt: skip


def write(root: str | Path) -> Path:
    """Write the page into `root`, next to the index; returns its path."""
    path = Path(root) / PAGE
    write_text_atomic(path, render())
    return path
