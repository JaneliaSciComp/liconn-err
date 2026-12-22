"""Detection + attribution over an analysis directory, written as events.json, summary.md and report.html."""

from __future__ import annotations

import html
import json
import math
import os
import posixpath
import warnings
from collections.abc import Callable
from dataclasses import asdict
from importlib import resources
from pathlib import Path

import numpy as np

from .analyzer import STRIPE_PERCENTILE, AnalyzerConfig
from .attribution import (
    KIND_NAME,
    MAJOR_SLICES,
    OBVIOUS_AT,
    TIER_LABEL,
    TIERS,
    AttributionConfig,
    attribute,
    effect,
    effect_text,
    global_matrix,
    global_z_offsets,
    kind_name,
    scope_label,
    thin,
    tier,
    tier_label,
    tile_findings,
    verdict_source,
    visibility,
)
from .config import configured_root, write_text_atomic
from .dataset import Dataset
from .detect import EVENT_KINDS, PAIR_KINDS, UNJUDGED_FRAMES, DetectConfig, Event, detect, rolling_median
from .evidence import SOFT_STRIP, TESTED_KINDS, VERDICT_LABEL, EvidenceConfig, gather, mirrored, reference_for
from .how_it_works import PAGE
from .links import (
    CATEGORICAL,
    TILE_COLOURS,
    Layer,
    box_annotation_layer,
    fileglancer_browse_url,
    fileglancer_url,
    flagged_layer,
    grid_classes,
    grid_indices,
    neuroglancer_source,
    neuroglancer_url,
    overlay_layer,
    readout_layer,
)
from .qc import (
    CHANNELS,
    COLORS,
    DISPLAY,
    FLAGGED,
    FLAGGED_LABEL,
    FOCUS_CHANNELS,
    LABELS,
    PANEL_CHANNELS,
    QCVolume,
    blur_region,
    dataset_floor,
    depth_samples,
    field_gradient,
    flagged_properties_path,
    tile_floor,
    tile_metrics,
    tissue_mask,
    volume_path,
    write_flagged,
    write_volumes,
)
from .run import load_patches, meta_path, metrics_path, patches_path, save_metrics
from .seams import load as load_seams
from .seams import registration_dataset, seam_events, seam_picture
from .seams import summary as seam_summary

MAX_LINK_TILES = 9
# Tiles the embedded viewer loads: the nearest ones to the tile it jumps to (URLs are built on click).
VIEW_TILES = 40
# Zoom of jumps, in level-0 voxels per screen pixel. Blur jumps fit the blurry region and the event's slices
# (the page computes it from the viewer's size); DETAIL_SCALE is the close-up, close enough that blur is visible at
# a glance (a 4-panel view then shows about 80 µm across), and the closest any jump goes. WHOLE_SCALE is for a change
# of the whole slice (a sideways shift, a brightness or spacing jump), which has no worst spot: twice as far, so
# more of the tissue shows (a 1 µm shift is still 2 screen pixels). TILE_SCALE is about one tile, for whole-tile views.
DETAIL_SCALE = 1.5
WHOLE_SCALE = 3.0
TILE_SCALE = 8.0
# 3D panel: tilted about x (and a little about y) so the stack's depth shows; a quaternion (x, y, z, w).
VIEW_3D_ORIENTATION = (0.4924, 0.1503, 0.0868, 0.8529)
MAX_COLUMNS = 1400

# (key, label, score column, floor, cap, unit): values at or below `floor` draw as baseline. The colour range is
# that of the served volume with the same values (qc.PANEL_CHANNELS), so a chart and its viewer layer agree.
PANELS = [
    (key, label, column, *DISPLAY[PANEL_CHANNELS[key]], unit)
    for key, label, column, unit in (
        ("blur", "Blur vs. the stack's other depths", "blur_max", "z"),
        ("detail_loss", "Fine detail lost vs. the stack's usual", "detail_loss_pct", "%"),
        ("blur_cross", "Blur vs. other stacks at the same depth", None, "z"),
        ("jitter", "Sideways jitter between slices", "jitter_um", "µm"),
        ("discontinuity", "Slice-to-slice mismatch vs. usual", "decorrelation_ratio", "×"),
        ("z_step", "Slice spacing off from usual", "dz_dev_pct", "%"),
        ("intensity", "Intensity change", "intensity_pct", "%"),
    )
]


def flag_points(dc: dict) -> dict[str, str]:
    """Each report chart's flagging rule in words, from the detection config, to follow "this chart": where its values
    start being flagged (under the chart's title and in its hover). A chart colours from below this, so near misses
    show too."""
    usual = f"when also {dc['threshold']:g} SDs from the stack's usual"
    return {
        "blur": f"flags above {dc['threshold']:g}, or above {dc['sustained_threshold']:g} for "
        f"{dc['min_sustained']}+ slices in a row, when at least {100 * dc['blur_min_loss']:g}% of the fine detail is lost",
        "detail_loss": f"flags nothing by itself: blur is flagged by the score above, when at least "
        f"{100 * dc['blur_min_loss']:g}% is lost. Lit: slices that lost at least the cut-off, a plain rule to compare with",
        "blur_cross": "flags nothing: it feeds the stack outliers (● by the stack's name), not problems",
        "jitter": f"flags from {dc['jitter_min_um']:.2f} µm, {usual}",
        "discontinuity": f"flags from {dc['discontinuity_min_ratio']:g}×, {usual}",
        "z_step": f"flags from {100 * dc['step_min_rel']:g}% off, {usual}",
        "intensity": f"flags from a {100 * dc['intensity_min_rel']:g}% change, {usual}",
    }


def short_texts(dc: dict) -> dict[str, str]:
    """One- or two-sentence hover texts for the terms in a problem's row (the report's `how` keys with a prefix:
    "tier:major", "verdict:depth", "kind:blur", ...); the full explanations stay in `how_texts` and the docs."""
    return {
        "tier:major": f"Obvious in {MAJOR_SLICES} or more slices (all its stacks together), or a bad slice in the "
        "middle of a stack. Worth acting on.",
        "tier:minor": f"Visible up close, obvious in under {MAJOR_SLICES} slices, a bad slice only at a stack's first "
        "or last slice, or its size not measured. Worth a look.",
        "tier:note": "Faint: barely visible (e.g. fine detail above 80% of normal).",
        "tier:unjudged": "Not rated: measured at the tissue surface, or on a slice that is mostly empty or mostly haze "
        "(under 50% tissue, or structure in under 25% of it), where a measurement says little.",
        "verdict:acquisition": "The microscope recorded it badly: the neighbouring stack images the same tissue "
        "fine, or even the sharpest edges are blurred, or a slice was saved wrong (mirrored, twice, blank).",
        "verdict:depth": "The neighbouring stack, imaging the same tissue, is just as affected, so this is not one "
        "stack's recording: the sample or the light path at this depth. Re-imaging one stack won't fix it.",
        "verdict:sample": "Part of the tissue shifted on its own between slices; a stage move shifts the whole image.",
        "verdict:tissue": "Not an error: the image is as sharp as usual (its sharpest edges are intact); the tissue "
        "just has less fine texture there.",
        "verdict:unclear": "The cause check ran but settled nothing: its comparisons disagree, or there was nothing to "
        "compare with. Look in the viewer.",
        "verdict:unchecked": "A cause check exists for this kind, but it only runs on each problem's 3 worst flagged "
        "ranges, up to 300 per report, and didn't reach this one.",
        "verdict:notest": "No cause check for this kind yet: look in the viewer.",
        "effect": "The fine-detail measure at the worst slice as a share of this stack's usual: 19% means the slice "
        "has 19% of the fine detail its stack normally has.",
        "score": f"How unusual the worst slice is for its stack, in robust SDs from its own rolling median; "
        f"{dc['threshold']:g} or more is flagged. It decides what is flagged, not the order. For a bad slice it is "
        "how poorly it matches its neighbours instead.",
        "one_sided": "One side of the field (left vs right, or top vs bottom third) is sharper than usual in most of "
        "the problem's stacks.",
        "kind:blur": "Slices with less fine detail than the stack's nearby slices.",
        "kind:unrelated_frame": "A slice that matches neither of the slices next to it.",
        "kind:duplicate_frame": "A slice that repeats the one before.",
        "kind:dropped_frame": "A blank or flat slice.",
        "kind:jitter": "The image shifts sideways between slices.",
        "kind:z_step": "The spacing between slices jumps.",
        "kind:discontinuity": "Adjacent slices suddenly stop matching, without a single bad slice.",
        "kind:intensity": "The brightness changes suddenly.",
        "kind:local_discontinuity": "One region of the slice stops matching the slice before.",
        "kind:local_motion": "One region of the slice moves against the rest.",
        "kind:saturation": "Pixels at the detector's maximum.",
        "kind:stripes": "Stripes or shadows across the slice.",
        "kind:directional_blur": "Blur along one direction only.",
        "kind:seam": "Two neighbouring stacks that don't line up where they overlap: the stitched volume shows a seam.",
    }


def how_texts(dc: dict, ac: dict) -> dict[str, str]:
    """How each heatmap panel, event kind and tile finding is computed, with this run's thresholds (report hover
    text; keys are panel keys, event kinds and finding kinds)."""
    short, long, t = dc["short_window"], dc["long_window"], dc["threshold"]
    sd = "robust SDs"
    blur = (
        "Fine detail per slice (fine- over coarse-band Fourier power and a DCT focus measure, median over 128 px "
        f"tissue patches), in {sd} below this stack's rolling median over {short} and {long} slices. Flagged above "
        f"{t}, or above {dc['sustained_threshold']} for {dc['min_sustained']}+ slices, when its worst slice has lost at "
        f"least {100 * dc['blur_min_loss']:g}% of the stack's usual fine detail (a steady stack scores small dips high); "
        f"slices outside tissue and the {dc['edge_margin']} next to them are skipped. Problems give the fine detail left."
    )
    return {
        "score": (
            f"How unusual the flagged slices are for their stack, in {sd} from its own rolling baseline. Flagged above "
            f"{t} (or above {dc['sustained_threshold']} over a long stretch). It decides what is flagged; problems are "
            "ordered by how bad they look, since a steady stack scores high on small changes."
        ),
        "verdict": (
            "The cause check: for a problem's worst flagged ranges, the full-resolution images are read again. Same "
            "tissue, two stacks: the neighbouring stack images the overlap too, so a change in the tissue shows in "
            "both. Sharpest edges: real blur widens even the sharpest edges; soft-looking tissue keeps them. Whole "
            "image: a stage step or shift moves all of it, not one region. Mirrored: a slice saved flipped matches "
            "its neighbour once flipped back."
        ),
        "tier": (
            "Problems are ordered by how bad they look, from each place's own measurement on a 0-1 scale (0.2 visible up "
            "close, 0.5 obvious): blur 80% and 50% of the normal fine detail, jitter "
            f"{0.4 * OBVIOUS_AT['jitter']:.1f} and {OBVIOUS_AT['jitter']:.0f} µm, intensity "
            f"{40 * OBVIOUS_AT['intensity']:.0f}% and {100 * OBVIOUS_AT['intensity']:.0f}%, z-steps "
            f"{0.4 * OBVIOUS_AT['z_step']:.1f}× and {OBVIOUS_AT['z_step']:.0f}× off the usual spacing. Major: obvious in "
            f"{MAJOR_SLICES}+ slices (summed over stacks), or a bad slice in the middle of a stack. Then the more "
            "visible first, then the larger."
        ),
        "blur": blur,
        "detail_loss": (
            f"Fine detail per slice (as for blur, `patch_hf`) over this stack's usual: the median of its tissue slices "
            f"within ±{long // 2} slices, its blur-flagged slices left out so a long blur does not lower its own normal; "
            "shown as % lost. Tissue changes it too (nuclei, fibre bundles, the tissue edge), so the blur score above "
            "weighs it by how much the stack usually varies. The cut-off lights the slices that lost at least that "
            "much: a view to compare a plain rule with the flags; it changes nothing flagged."
        ),
        "blur_cross": (
            "The same sharpness values, compared with the other stacks at the same depth instead of this stack's "
            "other depths. Catches a stack that is soft at every depth, but also lights up where the tissue differs "
            "between stacks."
        ),
        "one_sided": (
            "Fine detail in the left (low x) third of each slice over the right (high x) third, and top (low y) over "
            f"bottom (high y), smoothed over {short} slices; 1× = alike. A cross-stack blur problem is one-sided when "
            f"the median change from each stack's usual ({long}-slice rolling median) is at least 1.3× and 60% of its "
            "stacks agree: a light sheet degrading across the tissue, or a focus tilt, not the tissue."
        ),
        "jitter": (
            "Sideways shift from the previous slice (phase correlation, sub-pixel), minus its rolling median over "
            f"{short} slices, since slow drift is normal; in µm. Flagged above {dc['jitter_min_um']} µm and {t} {sd}. "
            "Ignored on blurry, dim or empty slices and the slice after them."
        ),
        "discontinuity": (
            "How much this slice stops matching the previous one after aligning them: mid-band decorrelation "
            f"(1 − correlation) over its rolling median over {short} slices. Mid band only, as blur raises the "
            f"correlation over all frequencies. Flagged at {dc['discontinuity_min_ratio']}× or more and {t} {sd}, "
            "unless blur or a brightness change explains it."
        ),
        "z_step": (
            "Estimated spacing to the previous slice: the slice-to-slice decorrelation matched to the sideways distance "
            "at which a slice's own autocorrelation drops as much (expanded tissue is roughly isotropic), as % off the stack's "
            f"rolling median over {long} slices. Flagged above {100 * dc['step_min_rel']:.0f}% and {t} {sd} from the "
            f"{short}-slice baseline, unless blur or a brightness change explains it."
        ),
        "stripes": (
            "Stripes or shadows along an image axis, cast by something in the light sheet's path: per 128 px tissue "
            "patch, the power on the spectrum's x or y axis line over the mean at those frequencies (about 1 for "
            f"tissue); {STRIPE_PERCENTILE}th percentile over the slice. Off by default (`detect_stripes`), as straight "
            f"vessel walls score the same; when on, flagged at {t} {sd} over its {short}-slice rolling median and "
            f"{100 * dc['stripe_min_rel']:.0f}% over its {long}-slice baseline."
        ),
        "local_discontinuity": (
            "Part of the field stops matching the slice before while the rest still does. Each 128 px tissue patch is "
            "compared with the same patch of the previous slice (mid-band correlation, shifts undone); flagged where 2+ "
            "connected patches decorrelate 3× both their usual and the rest of the slice, with correlation under 0.5 "
            "and fine detail not halved (that is blur)."
        ),
        "local_motion": (
            "Part of the sample moves between slices while the rest of the field stays: sample or gel motion, not "
            "the stage. Each tissue patch's own shift beyond the whole slice's (phase correlation); flagged where 2+ "
            "connected patches move 2 px or more and 4× their usual."
        ),
        "directional_blur": (
            "Blur along one image axis only (motion during the exposure, astigmatism): fine detail within 30° of the "
            "x frequency axis over that around the y axis, per tissue patch, median over the slice. Flagged at "
            f"{t} {sd} from its rolling median over {short} slices and {100 * dc['aniso_min_rel']:.0f}% either way "
            f"from its {long}-slice baseline. Ignored on blurry slices."
        ),
        "intensity": (
            f"Mean intensity against its rolling median over {short} slices, in %. Flagged above "
            f"{100 * dc['intensity_min_rel']:.0f}% and {t} {sd} (laser or illumination changes, labelling, "
            "absorption)."
        ),
        "seam": (
            "Where two neighbouring stacks overlap, both image the same tissue. `liconn-err seams` compares one "
            "stack's overlap strip with the other's view of the same place through the registration, every 100 slices, "
            "over sideways shifts of up to 10 µm and up to 6 slices in depth (correlation of fine detail), for stacks "
            f"sharing an edge. Flagged where, as running medians over {dc['seam_window']} "
            f"samples, it lines up only after a shift of {dc['seam_min_um']:g} µm or more or {dc['seam_min_dz']} or more "
            f"slices in depth, or matches nowhere (under {dc['seam_min_match']:g}), in {dc['seam_min_samples']}+ "
            "samples in a row; blurry, bad and empty slices are skipped. How unusual: the offset in µm."
        ),
        "dropped_frame": "More than half the pixels are 0, or every pixel has the same value.",
        "duplicate_frame": (
            f"High-band correlation with the previous slice above {dc['duplicate_ncc']}: even the noise is identical, "
            "so the frame was repeated."
        ),
        "saturation": (
            f"More than {100 * dc['saturation_frac']:g}% of pixels at the saturation value (the data type's maximum "
            "unless configured)."
        ),
        "unrelated_frame": (
            f"A slice that does not match its neighbours: correlation below {dc['unrelated_ncc']} with the slices "
            f"before and after (or its only neighbour, at a stack end), and under {dc['unrelated_rel']:g}x what "
            "neighbouring slices of that stack usually give there (dim, noisy parts correlate weakly throughout). "
            "A stale frame, one out of order, or one written mirrored (the evidence checks). Other scores skip it."
        ),
        "tile_blur": (
            f"The stack's median 'blur vs. other stacks' score over all its depths is above {ac['tile_outlier_z']}: "
            "less fine detail than the other stacks throughout. A focus offset or tissue content (e.g. many large nuclei)."
        ),
        "tile_z_step": (
            f"The stack's median z-step estimate differs from the dataset median by more than "
            f"{100 * ac['tile_dz_rel']:.0f}%."
        ),
    }


def tile_contrast(metrics: dict[str, np.ndarray], valid: np.ndarray) -> tuple[float, float] | None:
    """Display range for a tile: median 1st and 99th intensity percentiles over tissue slices."""
    lo, hi = (np.where(valid, metrics[k], np.nan) for k in ("p01", "p99"))
    if not np.isfinite(lo).any():
        return None
    lo, hi = float(np.nanmedian(lo)), float(np.nanmedian(hi))
    return (lo, hi) if hi > lo else None


def _tile_layer(ds: Dataset, setup: int, contrast: tuple[float, float] | None = None) -> Layer | None:
    tile = ds.tiles[setup]
    if tile.fmt != "bdv.multimg.zarr":
        return None
    try:
        source = neuroglancer_source(str(tile.path), "zarr")
    except ValueError:
        return None
    return Layer(
        name=tile.name,
        source=source,
        offset_xyz=tuple(float(v) for v in tile.offset_vox),
        contrast=contrast,
        lead_axes=ds.lead_axes(setup),
    )


def _fileglancer(path: Path) -> str | None:
    try:
        return fileglancer_browse_url(str(path))
    except ValueError:
        return None


def location_link(
    ds: Dataset,
    layers: dict[int, Layer | None],
    focus: int,
    z_level0: float,
    others: list[int] = (),
    extra: list[dict] = (),
    xy: list[float] | None = None,
    scale: float = DETAIL_SCALE,
) -> str | None:
    """Tile `focus` (with up to MAX_LINK_TILES - 1 `others`) at level-0 slice `z_level0`, centred on world `xy`
    (default: the tile's centre) at `scale` level-0 voxels per screen pixel."""
    shown = [focus] + [s for s in others if s != focus][: MAX_LINK_TILES - 1]
    if layers.get(focus) is None:
        return None
    tile = ds.tiles[focus]
    ox, oy, oz = tile.offset_vox
    x, y = xy if xy is not None else (ox + tile.size_xyz[0] / 2, oy + tile.size_xyz[1] / 2)
    return neuroglancer_url(
        [layers[s] for s in shown if layers.get(s) is not None],
        position_xyz=(x, y, oz + z_level0),
        cross_section_scale=scale,
        extra_layers=list(extra),
    )


def _field_scores(
    out: Path, setup: int, valid: np.ndarray, dc: DetectConfig, floor_min: float | None = None
) -> dict[str, np.ndarray]:
    """One-sided sharpness per slice (qc.field_gradient, log left/right and top/bottom), smoothed over the short
    window, and the tile's usual value (long rolling median). Single tiles are noisy (tissue differs across the
    field), so the report only summarizes it across tiles. NaN without patch grids."""
    n = len(valid)
    path = patches_path(out, setup)
    keys = ("field_x", "field_y", "field_x_base", "field_y_base")
    if not path.exists():
        return {k: np.full(n, np.nan) for k in keys}
    grids = load_patches(path)
    g = field_gradient(grids, floor=tile_floor(np.asarray(grids["mean"]), floor_min))
    ok = np.asarray(valid, dtype=bool)
    res: dict[str, np.ndarray] = {}
    for axis in ("x", "y"):
        v = np.where(ok, g[axis], np.nan)
        if not np.isfinite(v).any():
            res[f"field_{axis}"] = res[f"field_{axis}_base"] = np.full(n, np.nan)
            continue
        res[f"field_{axis}"] = np.where(ok, rolling_median(v, dc.short_window), np.nan)
        res[f"field_{axis}_base"] = rolling_median(v, dc.long_window)
    return res


def _field_at(sc: dict[str, np.ndarray], i: int) -> dict | None:
    """Left/right and top/bottom sharpness ratios at slice index `i`, and the tile's usual ones."""
    v = {k: float(np.exp(sc[f"field_{k}"][i])) for k in ("x", "y", "x_base", "y_base")}
    if not all(np.isfinite(list(v.values()))):
        return None
    return {"left_right": round(v["x"], 3), "top_bottom": round(v["y"], 3),
            "left_right_usual": round(v["x_base"], 3), "top_bottom_usual": round(v["y_base"], 3)}  # fmt: skip


def one_sided(events: list[dict], min_factor: float = 1.3, min_share: float = 0.6) -> dict | None:
    """Is one side of the field sharper than usual across these (blur) events' tiles? Uses each event's
    ``detail.field`` (see `_field_at`); returns {"sharper", "softer", "ratio", "usual", "tiles", "of"} when the
    median change in one direction is at least `min_factor` and at least `min_share` of the tiles agree."""
    fields = [e.get("detail", {}).get("field") for e in events if e.get("detail", {}).get("field")]
    if len(fields) < 3:
        return None
    best = None
    for key, (first, second) in (("left_right", ("low x", "high x")), ("top_bottom", ("low y", "high y"))):
        now = np.log([f[key] for f in fields])
        dev = now - np.log([f[f"{key}_usual"] for f in fields])
        med = float(np.median(dev))
        if best is None or abs(med) > abs(best[1]):
            best = (key, med, now, dev, first, second)
    key, med, now, dev, first, second = best
    agree = int(np.sum(np.sign(dev) == np.sign(med)))
    if np.exp(abs(med)) < min_factor or agree < min_share * len(dev):
        return None
    sign = 1 if med > 0 else -1
    sharper, softer = (first, second) if sign > 0 else (second, first)
    usual = np.median(np.log([f[f"{key}_usual"] for f in fields]))
    return {"axis": "x" if key == "left_right" else "y", "sharper": sharper, "softer": softer,
            "ratio": round(float(np.exp(sign * np.median(now))), 2), "usual": round(float(np.exp(sign * usual)), 2),
            "tiles": agree, "of": len(dev)}  # fmt: skip


# Where each image side appears in Neuroglancer's xy panel (x to the right, y down).
VIEWER_SIDE = {"low x": "left", "high x": "right", "low y": "top", "high y": "bottom"}


def one_sided_text(side: dict) -> str:
    """Plain-language one-sided finding, naming the image axis and where that side is in the viewer."""
    return (f"{VIEWER_SIDE[side['sharper']]} has {side['ratio']}× the {VIEWER_SIDE[side['softer']]}'s fine detail "
            f"(usually {side['usual']}×; {side['sharper']} vs {side['softer']}); {side['tiles']} of {side['of']} "
            "stacks shift this way")  # fmt: skip


def _blur_focus(volume, e: Event) -> tuple[list[float], list[float]] | tuple[None, None]:
    """World (x, y) of the blurriest patch of `e`'s tile at its peak slice (the local-blur volume's maximum), and
    world [x0, y0, x1, y1] of the blurry region around it (patches at or above the volume's display floor)."""
    if volume is None or e.setup not in volume.tiles:
        return None, None
    g = volume.tiles[e.setup]
    i = e.peak_z - g.z0
    blur = volume.tile_scores(e.setup)["blur"]
    found = blur_region(blur[i], DISPLAY["blur"][0]) if 0 <= i < blur.shape[0] else None
    if found is None:
        return None, None
    (iy, ix), (r0, c0, r1, c1) = found
    x, y, p = g.offset[0], g.offset[1], g.patch_px
    box = [x + c0 * p, y + r0 * p, min(x + c1 * p, x + g.size[0]), min(y + r1 * p, y + g.size[1])]
    return [x + (ix + 0.5) * p, y + (iy + 0.5) * p], box


def event_box(ds: Dataset, setup: int, z_start: int, z_stop: int, z_factor: float) -> list[float]:
    """World box [x0, y0, z0, x1, y1, z1] (level-0 voxels) of a tile's footprint over slices z_start..z_stop."""
    t = ds.tiles[setup]
    ox, oy, oz = (float(v) for v in t.offset_vox)
    return [ox, oy, oz + z_start * z_factor, ox + t.size_xyz[0], oy + t.size_xyz[1], oz + (z_stop + 1) * z_factor]


def event_description(e: dict) -> str:
    return f"{e['kind']} · {scope_label(e['scope'])} · stack {e['setup']} slices {e['z_start']}-{e['z_stop']} · {e['likely_source']}"


MAX_BOXES = 500
"""Flagged ranges drawn as boxes in the viewer when it has no flagged-range layer (no data link covers the analysis),
the most unusual first: the boxes travel in every viewer link."""


def event_box_layers(events: list[dict]) -> dict[str, dict]:
    """Box-annotation layer per event kind that has boxes (fixed colour order), keyed by kind."""
    out = {}
    for i, kind in enumerate(EVENT_KINDS):
        boxes = [
            {"id": j, "box": e["box"], "description": event_description(e)}
            for j, e in enumerate(events)
            if e["kind"] == kind and e.get("box")
        ]
        if boxes:
            out[kind] = box_annotation_layer(
                f"{kind_name(kind)} flagged ranges", boxes, CATEGORICAL[i % len(CATEGORICAL)]
            )
    return out


def annotation_layers(events: list[dict]) -> list[dict]:
    """One box-annotation layer per event kind (fixed colour order)."""
    return list(event_box_layers(events).values())


def _pool(row: np.ndarray, size: int) -> np.ndarray:
    n = math.ceil(row.size / size)
    padded = np.full(n * size, np.nan)
    padded[: row.size] = row
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(padded.reshape(n, size), axis=1)


PACK = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
"""Two characters per heatmap cell (64² = 4096 levels between a panel's min and max), "~~" for no value: as JSON
numbers and nulls a 546-stack heatmap is 4 MB a panel, most of a report's weight; the page unpacks it on load."""


def pack_rows(rows: list[np.ndarray]) -> dict:
    """Heatmap rows as {"lo", "step", "rows": [str]} (see PACK); the report's `unpack` inverts it."""
    finite = np.concatenate([r[np.isfinite(r)] for r in rows]) if rows else np.array([])
    lo = float(finite.min()) if finite.size else 0.0
    step = float(finite.max() - lo) / 4095 if finite.size and finite.max() > lo else 1.0
    out = []
    for r in rows:
        q = np.where(np.isfinite(r), np.clip(np.rint((np.nan_to_num(r, nan=lo) - lo) / step), 0, 4095), -1).astype(int)
        out.append("".join("~~" if v < 0 else PACK[v >> 6] + PACK[v & 63] for v in q))
    return {"lo": lo, "step": step, "rows": out}


def volume_layers(volume: QCVolume) -> dict[str, dict] | None:
    """Viewer layers for the volumes `qc.write_volumes` wrote, served by Fileglancer (keyed by channel, as
    `serve.overlay_layers`); None when no data link covers them."""
    layers = {}
    for channel in CHANNELS:
        try:
            url = fileglancer_url(os.path.abspath(volume_path(volume.out, channel)))
        except ValueError:
            return None
        floor, cap = DISPLAY[channel]
        layers[channel] = overlay_layer(
            LABELS[channel], f"zarr3://{url}", floor, cap, COLORS[channel], visible=channel == "blur",
            depth_samples=depth_samples(volume.grid.shape),
        )  # fmt: skip
    return layers


def flagged_view_layer(out: Path) -> dict | None:
    """Viewer layer for the flagged-range volume and its segment properties (`qc.write_flagged`), served by
    Fileglancer; None when they are not written or no data link covers them."""
    group, props = volume_path(out, FLAGGED), flagged_properties_path(out)
    if not ((group / "zarr.json").exists() and (props / "info").exists()):
        return None
    try:
        source, properties = fileglancer_url(os.path.abspath(group)), fileglancer_url(os.path.abspath(props))
    except ValueError:
        return None
    return flagged_layer(FLAGGED_LABEL, f"zarr3://{source}", f"precomputed://{properties}")


def step_order(events: list[dict], issues: list[dict]) -> list[tuple[int, int]]:
    """Every event once, as (issue index, event index), from the worst-looking to the least: issue by issue in
    their ranked order (`group_issues`), and inside an issue by effect, then score. The report's stepper and its
    table's # follow it, and the flagged-range volume numbers the ranges by it, from 1."""
    fx = {i: -1.0 if e.get("effect") is None else e["effect"] for i, e in enumerate(events)}
    seen, out = set(), []
    for k, iss in enumerate(issues):
        for i in sorted(iss["events"], key=lambda i: (-fx[i], -events[i]["severity"])):
            if i not in seen:
                seen.add(i)
                out.append((k, i))
    return out


def flagged_ranges(
    volume: QCVolume, events: list[dict], issues: list[dict]
) -> tuple[dict[int, np.ndarray], list[str], list[str]]:
    """For `qc.write_flagged`: per tile, the number (`step_order`) of the flagged range at each analyzed slice, the
    lowest where ranges of several kinds meet (0 = none); and each number's label and description."""
    ids = {s: np.zeros(g.n, dtype=np.uint32) for s, g in volume.tiles.items()}
    labels, descriptions = [], []
    for n, (k, i) in enumerate(step_order(events, issues), 1):
        e, iss = events[i], issues[k]
        g = volume.tiles.get(e["setup"])
        if g is not None:
            row = ids[e["setup"]][max(0, e["z_start"] - g.z0) : max(0, e["z_stop"] - g.z0 + 1)]
            row[row == 0] = n  # numbers ascend: a lower one already there keeps its slices
        # Neuroglancer shows the number, then the label: "57 blur, major · stack 331 slices 6042–6161".
        labels.append(
            f"{kind_name(e['kind'])}, {how_bad(iss)} · stack {e['setup']} slices {e['z_start']}–{e['z_stop']}"
        )
        n_tiles = len({events[j]["setup"] for j in iss["events"]})
        descriptions.append(
            f"{e.get('evidence', {}).get('effect_text') or effect_text(e)}. One of {len(iss['events'])} flagged "
            f"range(s) in {n_tiles} stack(s) of one problem ({scope_label(iss['scope'])}): {iss['likely_source']}"
        )
    return ids, labels, descriptions


PICTURES = "thumbs"  # under the analysis directory: <PICTURES>/pictures.json and the PNGs


def event_key(e: dict) -> list:
    """What identifies an event across runs of the same detection: kind, tile and first slice."""
    return [e["kind"], int(e["setup"]), int(e["z_start"])]


def one_sided_pictures(rep: dict, out: Path, log: Callable[[str], None] = lambda _: None) -> list[dict]:
    """For each one-sided cross-tile blur issue, a picture of the two compared thirds of one slice
    (`preview.sides_picture`). The tile is the issue's TYPICAL one at its worst depth (its own ratio closest to
    the median over the issue's tiles), not the worst event's, whose ratio may be inflated by content; the
    comparison row is the same tile where its ratio is closest to its usual one, at least `long_window`/2 slices
    away. Writes the PNGs under `out`/thumbs and returns their descriptions (also kept in thumbs/pictures.json)."""
    from .preview import sides_picture

    result, scores, offsets, z_ranges = rep["result"], rep["scores"], rep["offsets"], rep["z_ranges"]
    events, half = result["events"], result["detect_config"]["long_window"] // 2
    pictures = []
    for iss in group_issues(events):
        side = iss.get("one_sided")
        if not side:
            continue
        worst = events[iss["worst"]]
        g = worst["peak_z"] + offsets[worst["setup"]]
        key = f"field_{side['axis']}"
        at = {}
        for s in iss["tiles"]:
            i = g - offsets[s] - z_ranges[s][0]
            v = scores[s][key]
            if 0 <= i < v.size and np.isfinite(v[i]):
                at[s] = (i, float(v[i]))
        if not at:
            continue
        med = float(np.median([x for _, x in at.values()]))
        s = min(at, key=lambda t: abs(at[t][1] - med))
        i, x = at[s]
        v, base = scores[s][key], scores[s][f"{key}_base"]
        far = np.abs(np.arange(v.size) - i) >= half
        dev = np.where(far & np.isfinite(v) & np.isfinite(base), np.abs(v - base), np.inf)
        if not np.isfinite(dev).any():
            continue
        j = int(np.argmin(dev))
        z0 = z_ranges[s][0]
        name = f"one_sided_{s}_{z0 + i}.png"
        try:
            crops = sides_picture(rep["ds"], s, result["level"], side["axis"], z0 + i, z0 + j, out / PICTURES / name)
        except Exception as exc:  # unreadable tile: the report works without the picture
            log(f"no one-sided picture for stack {s}: {exc}")
            continue
        low, high = ("low x", "high x") if side["axis"] == "x" else ("low y", "high y")
        pictures.append({
            "kind": "one_sided", "issue": event_key(worst), "file": f"{PICTURES}/{name}", "setup": int(s),
            "axis": side["axis"], "low": low, "high": high,
            "z_issue": int(z0 + i), "global_z_issue": int(g), "ratio_issue": round(float(np.exp(x)), 2),
            "median_issue": round(float(np.exp(med)), 2), "z_usual": int(z0 + j),
            "global_z_usual": int(z0 + j + offsets[s]), "ratio_usual": round(float(np.exp(v[j])), 2), **crops,
        })  # fmt: skip
    return pictures


MAX_EVENT_PICTURES = 400
"""Pictures per report: every problem's worst flagged range first, then the others in the stepper's order."""


def ranked_events(events: list[dict]) -> list[int]:
    """Every flagged range once, in the report stepper's order: problem by problem as ranked (group_issues), and
    within a problem by effect, then score."""
    seen, out = set(), []
    for iss in group_issues(events):
        fx = lambda i: -1 if events[i].get("effect") is None else events[i]["effect"]  # noqa: E731
        for i in sorted(iss["events"], key=lambda i: (-fx(i), -events[i]["severity"])):
            if i not in seen:
                seen.add(i)
                out.append(i)
    return out


def picture_order(events: list[dict]) -> list[int]:
    """Flagged ranges in the order they get pictures: each problem's worst (as ranked), then the rest in the
    stepper's order (`ranked_events`), so every problem has one before the limit is reached."""
    return list(dict.fromkeys([iss["worst"] for iss in group_issues(events)] + ranked_events(events)))


def blur_closeups(rep: dict, e: dict, path: Path) -> dict:
    """Full-resolution pictures of blur event `e` from what its cause check compared (`evidence.gather`): the edge
    test's crops (`preview.closeup_picture`), and the same tissue in the neighbouring stack (`preview.overlap_picture`)
    where the blur reaches an overlap (its strip soft, `evidence.SOFT_STRIP`; the softest one). Files beside `path`."""
    from .preview import closeup_picture, overlap_picture

    checks, ds, found = (e.get("evidence") or {}).get("checks") or {}, rep["ds"], {}
    edges = checks.get("edges") or {}
    if edges.get("ref_z") is not None and e.get("focus_xy"):
        f = path.with_name(f"{path.stem}_close.png")
        found["closeup"] = closeup_picture(ds, e, edges["ref_z"], f) | {
            "file": f"{PICTURES}/{f.name}",
            "edge_rel": edges["edge_rel"],
            "expected": edges["expected"],
        }
    offsets = rep["offsets"]
    soft = [o for o in checks.get("overlap") or [] if o["this"] < SOFT_STRIP and o["tile"] in offsets]
    if soft:
        o = min(soft, key=lambda o: o["this"])
        f = path.with_name(f"{path.stem}_overlap.png")
        z = int(e["peak_z"]) + offsets[e["setup"]] - offsets[o["tile"]]
        info = overlap_picture(ds, e, o["tile"], z, f)
        if info:
            found["overlap"] = info | {"file": f"{PICTURES}/{f.name}", "tile": int(o["tile"]),
                                       "this": o["this"], "neighbour": o["neighbour"]}  # fmt: skip
    return found


def event_pictures(rep: dict, out: Path, log: Callable[[str], None] = lambda _: None) -> tuple[list[dict], list[dict]]:
    """A picture (`preview.event_picture`) of each flagged range, in `picture_order`, up to MAX_EVENT_PICTURES, and
    why the others have none ({"issue": event key, "why"}). One-sided blur problems also have their own
    (`one_sided_pictures`)."""
    from .preview import NEIGHBOUR_KINDS, event_picture

    events, result = rep["result"]["events"], rep["result"]
    pictures, gaps = [], []
    for i in picture_order(events):
        e = events[i]
        name = f"event_{e['kind']}_{e['setup']}_{e['z_start']}.png"
        why = (
            "no picture for this kind yet" if e["kind"] not in ("blur", "directional_blur", "seam", *NEIGHBOUR_KINDS)
            else f"past the {MAX_EVENT_PICTURES}-picture limit per report" if len(pictures) >= MAX_EVENT_PICTURES
            else None
        )  # fmt: skip
        if why:
            gaps.append({"issue": event_key(e), "why": why})
            continue
        try:
            s = e["setup"]
            info = seam_picture(registration_dataset(out) or rep["ds"], e, result["level"], out / PICTURES / name) if e["kind"] == "seam" else event_picture(
                rep["ds"], e, result["level"], out / PICTURES / name, rep["scores"][s]["valid"],
                int(rep["metrics"][s]["z"][0]), mirrored(e.get("evidence", {}).get("checks") or {}, EvidenceConfig()),
                reference_for(rep, e) if e["kind"] == "blur" else None,
            )  # fmt: skip
        except (OSError, ValueError, IndexError) as err:  # unreadable data: no picture, not a failed report
            log(f"no picture of {e['kind']} in stack {e['setup']}: {err}")
            gaps.append({"issue": event_key(e), "why": "its slices could not be read"})
            continue
        if info:
            if "side" in info:  # blur: a cut down through the worst spot, its own file
                info["side"]["file"] = f"{PICTURES}/{info['side'].pop('name')}"
            if e["kind"] == "blur":
                try:
                    info |= blur_closeups(rep, e, out / PICTURES / name)
                except (OSError, ValueError, IndexError) as err:
                    log(f"no full-resolution pictures of blur in stack {e['setup']}: {err}")
            pictures.append({"kind": "event", "issue": event_key(e), "file": f"{PICTURES}/{name}",
                             "setup": int(e["setup"]), "event_kind": e["kind"], **info})  # fmt: skip
        else:
            gaps.append({"issue": event_key(e), "why": "no normal slice with tissue near enough to compare with"})
    return pictures, gaps


def build_report(
    out: str | Path,
    detect_config: DetectConfig | None = None,
    attribution_config: AttributionConfig | None = None,
    volumes: bool = True,
    log: Callable[[str], None] = lambda _: None,
    pictures: bool = True,
    evidence: bool = True,
) -> dict:
    """Detect, attribute and write events.json, summary.md, report.html and per-tile score CSVs.

    With `volumes` (and saved patch grids), also write the error volumes (`qc.write_volumes`). When a Fileglancer
    data link covers them, report.html shows them as overlays in its viewer, with no server running. With
    `pictures`, also write the issue pictures (`one_sided_pictures`; a couple of slice reads each). With
    `evidence`, check the worst events of each issue against the tile overlaps and their sharpest edges
    (`evidence.gather`; reads small crops, cached in evidence.json)."""
    out = Path(out)
    volume = None
    if volumes:
        try:
            volume = QCVolume(out, detect_config)
        except FileNotFoundError:  # analyzed before patch grids were saved
            log("no patch grids: error volumes not written")
    rep = _prepare(out, detect_config, attribution_config, volume)
    for s, sc in rep["scores"].items():
        save_metrics(
            out / "scores" / f"tile_{s}.csv",
            {"z": rep["metrics"][s]["z"]} | {k: v.astype(float) for k, v in sc.items()},
        )
    result = rep["result"]
    if evidence:
        n = gather(out, rep, group_issues(result["events"]), log=log)
        log(f"{n} flagged range(s) with a cause")
    if pictures:
        places, result["picture_gaps"] = event_pictures(rep, out, log)
        result["pictures"] = one_sided_pictures(rep, out, log) + places
        (out / PICTURES).mkdir(exist_ok=True)
        (out / PICTURES / "pictures.json").write_text(json.dumps(result["pictures"], indent=1))
        (out / PICTURES / "picture_gaps.json").write_text(json.dumps(result["picture_gaps"]))
        if result["pictures"]:
            log(f"wrote {len(result['pictures'])} picture(s) under {out / PICTURES}")
    write_text_atomic(out / "events.json", json.dumps(result, indent=2))
    write_text_atomic(out / "summary.md", render_summary(result))
    overlay = flagged = None
    if volume is not None:
        written = write_volumes(volume)
        ranges = flagged_ranges(volume, result["events"], group_issues(result["events"]))
        written[FLAGGED] = write_flagged(volume, *ranges)
        overlay, flagged = volume_layers(volume), flagged_view_layer(out)
        size = sum(f.stat().st_size for g in written.values() for f in g.rglob("*") if f.is_file())
        log(f"wrote {len(written)} error volumes under {out / 'volumes'} ({size / 1e6:.1f} MB)")
        if overlay is None:
            log(
                "report.html has no overlays: no Fileglancer data link covers them (see docs/data.md); `serve` shows them"
            )
    write_text_atomic(out / "report.html", _render(rep, overlay, flagged, index_link(out)))
    return result


def prepare(
    out: str | Path,
    detect_config: DetectConfig | None = None,
    attribution_config: AttributionConfig | None = None,
    volume: QCVolume | None = None,
    focus: bool = True,
) -> dict:
    """Detection, attribution and links for `out`, to build several pages from (`report_html`, `overview_url`).
    Pass the `volume` a server already scores, so blur jumps reuse its per-patch scores. `focus=False` skips
    locating each blur event's blurriest spot (scoring every patch, most of the cost)."""
    return _prepare(Path(out), detect_config, attribution_config, volume, focus)


def report_html(
    out: str | Path,
    overlay: dict[str, dict] | None = None,
    detect_config: DetectConfig | None = None,
    attribution_config: AttributionConfig | None = None,
    *,
    prepared: dict | None = None,
) -> str:
    """The report page, with extra Neuroglancer `overlay` layers added to every view; nothing is written."""
    return _render(prepared or _prepare(Path(out), detect_config, attribution_config), overlay)


def overview_url(
    out: str | Path,
    overlay: dict[str, dict] | None = None,
    detect_config: DetectConfig | None = None,
    attribution_config: AttributionConfig | None = None,
    max_tiles: int = 40,
    *,
    prepared: dict | None = None,
    colour_tiles: bool = False,
) -> str | None:
    """One Neuroglancer view of the whole sample: raw tiles (up to `max_tiles`, nearest the worst event first),
    `overlay` layers (the visible ones also rendered in 3D, the others transparent but read out on hover,
    `links.readout_layer`) and every event box, centred on the most severe event. With `colour_tiles`, tiles are coloured by grid position, BigDataViewer-style (`links.grid_classes`)."""
    rep = prepared or _prepare(Path(out), detect_config, attribution_config)
    ds, layers, events = rep["ds"], rep["layers"], rep["result"]["events"]
    focus = events[0]["setup"] if events else rep["result"]["tiles_analyzed"][0]
    if layers.get(focus) is None:
        return None
    here = ds.tiles[focus].offset_vox[:2]
    shown = sorted(
        (s for s in layers if layers[s] is not None), key=lambda s: np.hypot(*(ds.tiles[s].offset_vox[:2] - here))
    )
    t = ds.tiles[focus]
    ox, oy, oz = t.offset_vox
    z = events[0]["peak_z"] * rep["result"]["z_factor"] if events else t.size_xyz[2] / 2
    placed = [ds.tiles[s] for s in shown[:max_tiles]]
    span = max(
        max(p.offset_vox[a] + p.size_xyz[a] for p in placed) - min(p.offset_vox[a] for p in placed) for a in (0, 1)
    )
    classes = None
    if colour_tiles:  # classes from every tile's planned grid position, so colours are stable across views
        all_setups = list(ds.tiles)
        cls = grid_classes([tuple(ds.tiles[s].offset_vox[:2]) for s in all_setups], tuple(t.size_xyz[:2]))
        classes = {ds.tiles[s].name: c for s, c in zip(all_setups, cls, strict=True)}
    return neuroglancer_url(
        [layers[s] for s in shown[:max_tiles]],
        position_xyz=(ox + t.size_xyz[0] / 2, oy + t.size_xyz[1] / 2, oz + z),
        extra_layers=[o if o.get("visible", True) else readout_layer(o) for o in (overlay or {}).values()]
        + annotation_layers(events),
        view_3d={"projectionScale": 1.1 * float(span), "projectionOrientation": list(VIEW_3D_ORIENTATION),
                 "showSlices": not any(layer.get("visible", True) for layer in (overlay or {}).values())},
        colour_classes=classes,
    )  # fmt: skip


def _render(
    rep: dict, overlay: dict[str, dict] | None = None, flagged: dict | None = None, index: str | None = None
) -> str:
    return render_html(
        rep["result"], rep["ds"], rep["scores"], rep["heat"], rep["offsets"], rep["z_ranges"], rep["layers"],
        overlay, flagged, index,
    )  # fmt: skip


def index_link(out: Path) -> str | None:
    """The output root's index.html relative to the analysis `out`, when `out` is under the configured root."""
    root = configured_root()
    if root is None or not Path(os.path.abspath(out)).is_relative_to(os.path.abspath(root)):
        return None
    return Path(os.path.relpath(Path(os.path.abspath(root)) / "index.html", os.path.abspath(out))).as_posix()


LOCAL_KINDS = ("local_discontinuity", "local_motion")


def seam_place(ds: Dataset, a: int, b: int) -> tuple[list[float], list[float], str]:
    """Where the seam between stack `a` and its neighbour `b` shows in the viewer, which places stacks by their
    offsets and draws `a` on top: their whole overlap [x0, y0, x1, y1] (the white box), the point mid-way along the
    join (the edge of `a` that faces `b`, where `a`'s image ends: one edge of the box) for the crosshair, and which
    edge of the stack that is ("upper", "lower", "left", "right", as the viewer shows them). The seam's measurement
    uses a strip inside the overlap (`seams.overlap`, the search's margin left out); a box of that strip left the join
    you see outside it."""

    def extent(s: int) -> tuple[float, float, float, float]:
        t = ds.tiles[s]
        (ox, oy, _), (w, h, _) = t.offset_vox, t.size_xyz
        return float(ox), float(oy), float(ox + w), float(oy + h)

    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = extent(a), extent(b)
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x1 - x0 >= y1 - y0:  # a strip along x: the neighbour is above or below
        edge, xy = ("upper", [(x0 + x1) / 2, ay0]) if by0 < ay0 else ("lower", [(x0 + x1) / 2, ay1])
    else:
        edge, xy = ("left", [ax0, (y0 + y1) / 2]) if bx0 < ax0 else ("right", [ax1, (y0 + y1) / 2])
    return [x0, y0, x1, y1], xy, edge


def _patch_centre(ds: Dataset, out: Path, setup: int, level: int, row: float, col: float) -> list[float]:
    """World (x, y), level-0 voxels, of the centre of patch (row, col) of a tile analyzed at `level`, with the patch
    size it was analyzed with (its metadata; else the default for its pixel size)."""
    _, fy, fx = ds.downsampling(setup, level)
    try:
        size = int(json.loads(meta_path(out, setup).read_text())["analyzer"]["patch_size"])
    except (OSError, KeyError, ValueError, TypeError):
        size = AnalyzerConfig(pixel_size_um=ds.pixel_size_um(setup, level)[0]).resolved().patch_size
    ox, oy = ds.tiles[setup].offset_vox[:2]
    return [float(ox + (col + 0.5) * size * fx), float(oy + (row + 0.5) * size * fy)]


def _tissue_centre(
    ds: Dataset, out: Path, setup: int, level: int, z: int, floor_min: float | None, cache: dict
) -> list[float] | None:
    """World (x, y), level-0 voxels, of the middle of a stack's tissue at slice `z`: of its tissue patches
    (`qc.tissue_mask`), the one nearest their centroid. Where a change of the whole slice is seen; the stack's
    middle can be empty in sparse tissue (Fly-B). None without patch grids or tissue."""
    if setup not in cache:
        path = patches_path(out, setup)
        if path.exists():
            grids = load_patches(path)
            cache[setup] = grids["z"], tissue_mask(grids, floor=tile_floor(grids["mean"], floor_min))
        else:
            cache[setup] = None
    if cache[setup] is None:
        return None
    zs, keep = cache[setup]
    i = int(np.searchsorted(zs, z))
    if i >= len(zs) or zs[i] != z or not keep[i].any():
        return None
    rr, cc = np.nonzero(keep[i])
    k = int(np.argmin((rr - rr.mean()) ** 2 + (cc - cc.mean()) ** 2))
    return _patch_centre(ds, out, setup, level, rr[k], cc[k])


def _prepare(
    out: Path,
    detect_config: DetectConfig | None,
    attribution_config: AttributionConfig | None,
    volume: QCVolume | None = None,
    focus: bool = True,
) -> dict:
    run = json.loads((out / "run.json").read_text())
    ds = Dataset.from_xml(run["xml"])
    level = run["run"]["level"]
    setups = [s for s in run["setups"] if metrics_path(out, s).exists()]
    if not setups:
        raise FileNotFoundError(f"no per-stack metrics under {out / 'metrics'}; run `liconn-err analyze` first")

    floor_min = volume.floor_min if volume is not None else dataset_floor(out, setups)
    metrics = {s: tile_metrics(out, s, floor_min) for s in setups}
    events: list[Event] = []
    scores: dict[int, dict[str, np.ndarray]] = {}
    for s in setups:
        ev, sc = detect(s, metrics[s], detect_config, ds.pixel_size_um(s, level)[0])
        sc["blur_max"] = np.fmax(sc["blur_short"], sc["blur_long"])
        sc["detail_loss_pct"] = 100 * (1 - sc["fine_detail_rel"])
        sc["intensity_pct"] = 100 * np.abs(sc["intensity_rel"])
        sc["dz_dev_pct"] = 100 * np.abs(sc["dz_rel"] - 1)
        sc.update(_field_scores(out, s, sc["valid"], detect_config or DetectConfig(), floor_min))
        events += ev
        scores[s] = sc
    # Seams between neighbouring stacks, from `liconn-err seams` (seams.json), when it has been run at this level.
    seams = load_seams(out)
    seam_info = None
    if seams is not None and seams.get("level") == level:
        z_um = ds.pixel_size_um(setups[0], level)[1]
        metrics_z = {s: np.asarray(metrics[s]["z"], dtype=int) for s in setups}
        found = seam_events(seams, scores, metrics_z, z_um, detect_config)
        for e in found:  # the whole overlap (the white box) and the join on it (the crosshair)
            e.focus_box, e.focus_xy, e.detail["join"] = seam_place(ds, e.setup, e.detail["neighbour"])
        events += found
        seam_info = seam_summary(seams, scores, metrics_z, z_um, detect_config)

    z_factor = ds.downsampling(setups[0], level)[0]
    offsets = global_z_offsets({s: ds.tiles[s].offset_vox[2] for s in setups}, z_factor)
    z_ranges = {s: (int(m["z"][0]), int(m["z"][-1])) for s, m in metrics.items()}
    neighbors = {s: [n for n in ds.neighbors(s) if n in metrics] for s in setups}
    attribute(events, z_ranges, offsets, neighbors, attribution_config, {s: scores[s]["valid"] for s in setups})
    px_um = ds.pixel_size_um(setups[0], level)[0]
    for e in events:
        if e.kind == "jitter":
            e.detail["max_shift_um"] = round(e.detail["max_shift_px"] * px_um, 3)
        if e.kind == "local_motion" and e.detail.get("shift_px") is not None:
            e.detail["shift_um"] = round(e.detail["shift_px"] * px_um, 3)
        if e.kind in LOCAL_KINDS and e.detail.get("patch_row") is not None:
            e.focus_xy = _patch_centre(ds, out, e.setup, level, e.detail["patch_row"], e.detail["patch_col"])
        e.effect = effect(e.to_dict())
        e.evidence["effect_text"] = effect_text(e.to_dict())  # what the event looks like, in words (report)
    valid = {s: scores[s]["valid"] for s in setups}
    findings, heat = tile_findings(metrics, valid, offsets, z_ranges, attribution_config)
    layers = {s: _tile_layer(ds, s, tile_contrast(metrics[s], valid[s])) for s in setups}

    if focus and volume is None and any(e.kind == "blur" for e in events):
        try:
            volume = QCVolume(out, detect_config)
        except FileNotFoundError:  # analyzed before patch grids were saved
            volume = None
    grids: dict = {}  # per stack, for _tissue_centre
    for e in events:
        e.box = event_box(ds, e.setup, e.z_start, e.z_stop, z_factor)
        if e.kind == "blur":
            e.focus_xy, e.focus_box = _blur_focus(volume, e)
            m = metrics[e.setup]
            i = int(np.searchsorted(m["z"], e.peak_z))
            field = _field_at(scores[e.setup], i) if i < len(m["z"]) else None
            if field:
                e.detail["field"] = field
        if e.focus_xy is None:  # a change of the whole slice: look at its tissue, from further out
            e.view_xy = _tissue_centre(ds, out, e.setup, level, e.peak_z, floor_min, grids)
        others = sorted(
            set(e.evidence.get("tiles_affected", [])) | set(neighbors[e.setup]),
            key=lambda s: s not in neighbors[e.setup],
        )
        own_box = annotation_layers([e.to_dict()])
        link = location_link(ds, layers, e.setup, e.peak_z * z_factor, others, own_box, e.focus_xy or e.view_xy,
                             DETAIL_SCALE if e.focus_xy else WHOLE_SCALE)  # fmt: skip
        e.links = {
            k: v for k, v in {"neuroglancer": link, "fileglancer": _fileglancer(ds.tiles[e.setup].path)}.items() if v
        }
    for f in findings:
        mid = (z_ranges[f["setup"]][0] + z_ranges[f["setup"]][1]) / 2
        link = location_link(ds, layers, f["setup"], mid * z_factor, neighbors[f["setup"]], scale=TILE_SCALE)
        f["links"] = {
            k: v for k, v in {"neuroglancer": link, "fileglancer": _fileglancer(ds.tiles[f["setup"]].path)}.items() if v
        }

    events.sort(key=lambda e: -e.severity)
    result = {
        "dataset": str(ds.xml_path),
        "level": level,
        "z_factor": z_factor,
        "tiles_analyzed": setups,
        "detect_config": asdict(detect_config or DetectConfig()),
        "attribution_config": asdict(attribution_config or AttributionConfig()),
        "tile_findings": findings,
        "events": [e.to_dict() for e in events],
        **({"seams": seam_info} if seam_info else {}),
    }
    return {
        "result": result, "ds": ds, "metrics": metrics, "scores": scores, "heat": heat, "offsets": offsets,
        "z_ranges": z_ranges, "layers": layers, "neighbors": neighbors,
    }  # fmt: skip


_SCOPE_ORDER = {"sample-wide": 0, "multi-tile": 1, "regional": 2, "tile-local": 3, "undetermined": 4}
_CROSS_TILE = {"sample-wide", "multi-tile", "regional"}


def fine_over_mid(event: dict) -> float | None:
    """For a range of less fine detail: the fine detail left divided by the mid-size detail left, at its worst slice.
    Blur takes the fine detail first (well under 1); a change of tissue takes both alike (near 1). A readout, not a
    rule: under a strong loss the fine detail left is mostly noise and the figure goes back toward 1."""
    d = event.get("detail", {})
    fine, mid = d.get("detail_rel"), d.get("mid_rel")
    if event.get("kind") != "blur" or not fine or not mid or fine <= 0 or mid <= 0:
        return None
    return round(fine / mid, 2)


STRONG_LOSS = 0.25
"""Fine detail left under which `fine_over_mid` says nothing (what is left is mostly noise, which blur leaves): such
a problem passes the pages' third slider whatever its figure."""


def blur_margin(ratio: float, fine_left: float) -> float:
    """What the pages' third slider tests: how much more of the fine detail went than of the mid-size detail (0 to
    1; 1 - `fine_over_mid`), or 1 where the fine detail left is under STRONG_LOSS."""
    return 1.0 if fine_left < STRONG_LOSS else round(min(1.0, max(0.0, 1 - ratio)), 2)


def group_issues(events: list[dict], gap: int = 25) -> list[dict]:
    """Events that are one problem, merged into issues (with `verdict` from their events' evidence, when gathered):
    events of the same kind and cross-tile scope whose global z ranges overlap (within `gap` slices) are one problem
    seen in several tiles; tile-local and undetermined events of a kind are one problem per tile (a tile's own
    ranges of one kind together, whatever their depths), so a problem is always one connected thing and a verdict
    belongs to one thing. Each carries indices into `events`: all of them, the worst-looking (largest `effect`, then
    severity), and the ones reaching highest (`top`) and lowest (`bottom`).
    Issues are ranked by what they look like, not by score: problems judged "tissue" (not an error) last, whatever
    their tier (the tier says how it looks; the verdict says what it is), then by `tier` (major, minor, note, unjudged;
    attribution.tier), then surface last, then how visible the worst event is, then extent (`tile_slices`, summed
    over the events). `reason` says why, e.g. "fine detail 20% of normal · obvious, over 2912 tile-slices".
    Frame problems at a stack's first or last slice (``detail.stack_end``) are grouped by that position instead,
    whatever their depth and scope: stacks start at different depths. Such an issue takes its widest scope.
    Blur at the tissue surface (``evidence.at_surface``) forms one issue per side (top, bottom) of the same kind,
    whatever the scope, listed last. Blur near where the tissue ends in full slices (``evidence.near_tissue_end``)
    is grouped by side the same way, but ranked like any other issue: it is real loss of detail."""

    def gz(e: dict) -> list[int]:
        return list(e["evidence"].get("global_z") or [e["z_start"], e["z_stop"]])

    issues: list[dict] = []
    for i in sorted(range(len(events)), key=lambda i: -events[i]["severity"]):
        e, (z0, z1) = events[i], gz(events[i])
        cross = e["scope"] in _CROSS_TILE
        end = e.get("detail", {}).get("stack_end")
        surface = e.get("evidence", {}).get("at_surface")
        deep = e.get("evidence", {}).get("near_tissue_end")
        for iss in issues:
            lo, hi = iss["global_z"]
            same = (
                iss["kind"] == e["kind"] and iss.get("stack_end") == end and iss.get("surface") == surface
                and iss.get("tissue_end") == deep
            )  # fmt: skip
            if same and (
                end or surface or deep
                or (
                    iss["scope"] == e["scope"]
                    and (
                        (z0 <= hi + gap and lo <= z1 + gap)
                        if cross
                        else events[iss["events"][0]]["setup"] == e["setup"]
                    )
                )
            ):  # fmt: skip
                iss["events"].append(i)
                iss["global_z"] = [min(lo, z0), max(hi, z1)]
                if _SCOPE_ORDER.get(e["scope"], 9) < _SCOPE_ORDER.get(iss["scope"], 9):
                    iss["scope"] = e["scope"]
                break
        else:
            issues.append({
                "kind": e["kind"], "scope": e["scope"], "likely_source": e["likely_source"],
                "severity": e["severity"], "worst": i, "events": [i], "global_z": [z0, z1],
                **({"stack_end": end} if end else {}), **({"surface": surface} if surface else {}),
                **({"tissue_end": deep} if deep else {}),
            })  # fmt: skip
    for iss in issues:
        # Not at the tissue surface: its partly empty slices are one-sided by nature.
        if (
            iss["kind"] == "blur"
            and iss["scope"] in _CROSS_TILE
            and not iss.get("surface")
            and not iss.get("tissue_end")
        ):
            iss["one_sided"] = side = one_sided([events[i] for i in iss["events"]])
            if side:  # the issue's own evidence points at the optics, not only at the sample
                iss["likely_source"] = (
                    f"{VIEWER_SIDE[side['sharper']]} side sharper ({side['sharper']}) in most stacks at this depth: "
                    "points to the light sheet degrading across the field (optics), not only the sample"
                )
        iss["tiles"] = sorted(
            {s for i in iss["events"] for s in (events[i]["setup"], *events[i].get("detail", {}).get("pair", ()))}
        )
        iss["top"] = min(iss["events"], key=lambda i: gz(events[i])[0])
        iss["bottom"] = max(iss["events"], key=lambda i: gz(events[i])[1])
        fx = {i: events[i]["effect"] if "effect" in events[i] else effect(events[i]) for i in iss["events"]}
        # The worst range that can be judged: one on a mostly empty or hazy slice (`thin`) only when all are, so one
        # such range does not stand for a problem its other stacks show on full tissue.
        judged_on = {
            i: thin(iss["kind"], *(events[i].get("detail", {}).get(k) for k in ("tissue", "features"))) is None
            for i in iss["events"]
        }
        iss["worst"] = max(
            iss["events"], key=lambda i: (judged_on[i], -1 if fx[i] is None else fx[i], events[i]["severity"])
        )
        iss["effect"] = fx[iss["worst"]]
        for name in ("tissue", "features"):  # the pictured (worst) range's, which the report's two filters test
            share = events[iss["worst"]].get("detail", {}).get(name)
            if share is not None:
                iss[name] = share
        ratio = fine_over_mid(events[iss["worst"]])
        if ratio is not None:  # the pictured (worst) range's, which the pages' third slider tests
            iss["fine_over_mid"] = ratio
            iss["blur_margin"] = blur_margin(ratio, events[iss["worst"]]["detail"]["detail_rel"])
        iss["tile_slices"] = sum(events[i]["z_stop"] - events[i]["z_start"] + 1 for i in iss["events"])
        iss["tier"], why = tier(
            iss["kind"], iss["effect"], iss["tile_slices"], iss.get("stack_end"), iss.get("surface"),
            thin(iss["kind"], iss.get("tissue"), iss.get("features")),
        )  # fmt: skip
        iss["reason"] = f"{effect_text(events[iss['worst']])} · {why}"
        if iss["effect"] is not None:
            iss["visibility"] = visibility(iss["effect"])
        # Evidence (evidence.gather): the most common verdict among the checked events, the worst-looking first.
        judged = sorted((i for i in iss["events"] if events[i].get("evidence", {}).get("verdict")),
                        key=lambda i: -(fx[i] or 0))  # fmt: skip
        if judged:
            votes = [events[i]["evidence"]["verdict"] for i in judged]
            v = max(dict.fromkeys(votes), key=votes.count)
            iss["verdict"] = v
            iss["verdict_text"] = next(
                events[i]["evidence"]["verdict_text"] for i in judged if events[i]["evidence"]["verdict"] == v
            )
            iss["verdict_counts"] = {k: votes.count(k) for k in dict.fromkeys(votes)}
            iss["likely_source"] = verdict_source(iss["kind"], v, iss["likely_source"])
            if v == "tissue":
                # Not an error: no tier, since how bad applies to errors, and no "obvious", only the measurement.
                # `looks` keeps the tier it would have, to order these among themselves.
                iss["looks"], iss["tier"] = iss["tier"], None
                iss["reason"] = effect_text(events[iss["worst"]])
    return sorted(issues, key=issue_rank)


_BAND = {"obvious": 0, "visible up close": 1, "subtle": 2}


def issue_rank(x: dict) -> tuple:
    """Where problem `x` ranks, worst first: `group_issues`' order, and the index's across analyses. Problems the
    evidence calls the tissue's look (not an error) come last, whatever they look like. Then by tier; seams after the
    imaging problems of their tier (a registration can be redone, an acquisition cannot); blur at the tissue surface
    last within its tier, whatever its effect (it is rarely an acquisition error). Within a tier: the more visible
    first (obvious, visible up close, subtle; no measure counts as visible), then the larger extent, so a
    sample-wide stripe outranks one shifted slice that looks about as bad."""
    return (
        x.get("verdict") == "tissue", TIERS.index(x.get("looks") or x["tier"]), x["kind"] in PAIR_KINDS,
        bool(x.get("surface")), _BAND.get(x.get("visibility"), 1), -x["tile_slices"], -(x["effect"] or 0),
    )  # fmt: skip


# ---- Notes for AI assistants reading the page (Claude in Chrome, say) -----------------------------------------

ASSISTANT_WORDS = (
    "A stack is one xy position of the microscope, imaged through all its depths; a slice is one image in a stack; "
    "depth is a slice's height in the whole sample. A flagged range is one stack's consecutive slices of one kind "
    "that are unusual for that stack. A problem is the flagged ranges that belong together (the same kind at the "
    "same depth in neighbouring stacks, or one stack's ranges of one kind), counted once and numbered P1, P2, ... "
    f"worst first. How bad: major (obvious over {MAJOR_SLICES} or more slices, or a bad slice in the middle of a "
    "stack), minor (visible up close, or obvious in fewer slices), faint (barely visible). Those three are how visible it is. Can't judge is not a "
    "fourth level: the problem was measured at the tissue surface or on a slice that is mostly empty or mostly haze, "
    "so it is not rated. No rating either for a problem judged not an error. Less fine detail is what is measured: it is blur only when the cause "
    "check says so. Blur-like by N% (shown for less fine detail): the fine detail fell N% further than the mid-size "
    "detail; blur takes the fine detail first, a change of tissue takes both alike (not blur-like); with under 25% "
    "of the fine detail left it says nothing. In the data it is fine left over mid-size left (0.73 is 27%). A hint, not validated, and no rating uses "
    "it. Cause check (the full-resolution images read again): "
    "imaging error (this stack's imaging: softer than its neighbour on the same tissue, its sharpest edges softer "
    "too, or a slice saved wrong); neighbours have it too (the neighbouring stack is just as soft on the same "
    "tissue: the sample or the light path at that depth, or the tissue itself having less small structure there; "
    "re-imaging one stack won't change it); sample moved (part of the tissue shifted on its "
    "own); not an error (the tissue's look: its sharpest edges are intact); inconclusive; not checked (the check's "
    "budget ran out before it); no check for this kind. Problems are ordered by how bad they look, not by how "
    "unusual their score is: seams between stacks come after the imaging problems of their tier, and problems judged "
    "not an error come last. So the worst problem is P1, and the worst imaging error is the first problem whose "
    "cause check says imaging error. Where it shows: one stack, two neighbouring stacks, a group of stacks, or "
    "most stacks at this depth (of the stacks that have tissue there)."
)
"""The words of a report, for its notes for assistants (`assistant_notes`) and the index's (`index.index_notes`)."""
NOTE_PROBLEMS = 40
"""Problems listed in a report's notes for assistants, worst first; summary.md and the page have all of them."""


def cause_label(iss: dict, events: list[dict]) -> str:
    """A problem's cause as shown: its verdict, or why it has none (as `index.verdict_key`)."""
    if iss.get("verdict"):
        return VERDICT_LABEL[iss["verdict"]]
    if iss["kind"] not in TESTED_KINDS:
        return VERDICT_LABEL["notest"]
    checked = any((events[i].get("evidence") or {}).get("checks") for i in iss["events"])
    return VERDICT_LABEL["unclear" if checked else "unchecked"]


def problem_line(iss: dict, events: list[dict], n_stacks: int) -> str:
    """A problem in one line of text: what, how bad, its measurement, cause, stacks and depth."""
    cause = cause_label(iss, events)
    why = _short_reason(iss.get("verdict_text"))
    stacks = len(iss.get("tiles") or [])
    where = (
        f"stack {iss['tiles'][0]}" if stacks == 1 else f"{stacks} of {n_stacks} stacks ({scope_label(iss['scope'])})"
    )
    return (
        f"{kind_name(iss['kind'])} · {how_bad(iss)} · {iss['reason']} · cause check: {cause}{f' ({why})' if why else ''} · "
        f"{where} · depth {iss['global_z'][0]}-{iss['global_z'][1]} · {len(iss['events'])} flagged range"
        f"{'s' * (len(iss['events']) != 1)}"
    )


def _short_reason(text: str | None, limit: int = 120) -> str:
    """The first clause of a cause's reason, if short ("the neighbouring stack is just as blurry on the same tissue")."""
    head = (text or "").split(";")[0].split(":")[0].strip()
    return head if len(head) <= limit else ""


def assistant_about(result: dict, issues: list[dict]) -> str:
    """What a report is, in one paragraph: its dataset and what was found (its notes for assistants, Ask Claude)."""
    sm = result.get("seams") or {}
    seams = (
        f" Overlaps between stacks line up at {100 * sm['lined_up']:.0f}% of {sm['samples']} samples"
        f"{' (registration: ' + sm['registration'] + ')' if sm.get('registration') else ''}."
        if sm.get("lined_up") is not None
        else ""
    )
    return (
        "This is a liconn-err report: problems found in one LICONN light-microscopy dataset, "
        f"{Path(result['dataset']).parent.parent.name} (pyramid level {result['level']}, "
        f"{len(result['tiles_analyzed'])} stacks): {len(issues)} problems, {len(result['events'])} flagged ranges, "
        f"{len(result.get('tile_findings') or [])} stack outliers.{seams}"
    )


def assistant_notes(result: dict, issues: list[dict]) -> str:
    """Plain text at the top of report.html for AI assistants reading the page: what the page is, its words, how
    to show a place (the hash, report.html#problem=3), and the worst problems with their links. Visually hidden
    (screen readers read it too); summary.md has the same table in full."""
    e, events = html.escape, result["events"]
    n_stacks = len(result["tiles_analyzed"])
    more = (
        f" (the first {NOTE_PROBLEMS} of {len(issues)}; summary.md and the Problems section have them all)"
        if len(issues) > NOTE_PROBLEMS
        else ""
    )
    rows = "".join(
        f'<li><a href="#problem={k + 1}">P{k + 1}</a>: {e(problem_line(iss, events, n_stacks))}</li>'
        for k, iss in enumerate(issues[:NOTE_PROBLEMS])
    )
    return (
        '<section id="for-assistants" class="for-assistants" aria-label="Notes for AI assistants">'
        "<h2>Notes for AI assistants</h2>"
        f"<p>{e(assistant_about(result, issues))}</p><p>{e(ASSISTANT_WORDS)}</p>"
        "<p>To show a place, set this page's hash; the page and its viewer follow, with no reload: #problem=3 shows "
        "problem P3 at its worst slice (add &amp;at=first or &amp;at=last for where it starts or ends); #range=31 a "
        "flagged range by its # (the stepper's and the table's number); #stack=448&amp;slice=6347 a stack at a slice. "
        "The filters and the like can follow: &amp;kind=blur&amp;bad=major&amp;cause=acquisition&amp;depths=200-450. "
        "Clicking a problem does the same and puts its link in the address bar. The keys n and p step through every "
        "flagged range, worst first; the buttons above the problems filter them by kind, how bad and cause.</p>"
        f"<p>The problems, worst first{e(more)}:</p><ol>{rows}</ol></section>"
    )


def how_bad(iss: dict) -> str:
    """A problem's tier as shown, or "not an error" for one the cause check judged the tissue's look (no tier)."""
    return tier_label(iss["tier"]) if iss["tier"] else VERDICT_LABEL["tissue"]


# Verdicts as shown (events.json keeps the values), as in the report and the index.
def _verdict_cell(iss: dict) -> str:
    v = iss.get("verdict")
    return f"{VERDICT_LABEL.get(v, v)}: {iss['verdict_text']}" if v else ""


def render_summary(result: dict, max_events: int = 50) -> str:
    events = result["events"]
    lines = [
        "# liconn-err summary",
        "",
        f"- Dataset: `{result['dataset']}`",
        f"- Pyramid level: {result['level']}, stacks analyzed: {len(result['tiles_analyzed'])}",
        f"- Flagged ranges: {len(events)}",
    ]
    sm = result.get("seams")
    if sm and sm.get("lined_up") is not None:
        lines.append(f"- Overlaps between stacks: line up at {100 * sm['lined_up']:.0f}% of {sm['samples']} samples "
                     f"({sm['pairs']} pairs, every {sm['every']} slices; `liconn-err seams`)")  # fmt: skip
    lines += [
        "",
    ]
    if events:
        lines += [
            "## Problems",
            "",
            "| problem | how bad | what | where | depth | measure | cause | how unusual | usual causes |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k, iss in enumerate(group_issues(events)):
            n = len(iss["events"])
            tiles = ", ".join(map(str, iss["tiles"])) if len(iss["tiles"]) <= 8 else f"{len(iss['tiles'])} stacks"
            what = kind_name(iss["kind"]) if n == 1 else f"{kind_name(iss['kind'])} ({n} flagged ranges)"
            side = iss.get("one_sided")
            if side:
                what += f"; {one_sided_text(side)}"
            lines.append(
                f"| [P{k + 1}](report.html#problem={k + 1}) | {how_bad(iss)} | {what} | {tiles} ({scope_label(iss['scope'])}) | "
                f"{iss['global_z'][0]}-{iss['global_z'][1]} | {iss['reason']} | {_verdict_cell(iss)} | "
                f"{iss['severity']:.1f} | {iss['likely_source']} |"
            )
        lines.append("")
        counts: dict[tuple[str, str], int] = {}
        for e in events:
            counts[(e["kind"], e["scope"])] = counts.get((e["kind"], e["scope"]), 0) + 1
        lines += ["| what | how far it spreads | flagged ranges |", "|---|---|---|"]
        lines += [f"| {kind_name(k)} | {scope_label(s)} | {n} |" for (k, s), n in sorted(counts.items())]
        lines.append("")
    lines += ["## Stack outliers", ""]
    if result["tile_findings"]:
        for f in result["tile_findings"]:
            link = f.get("links", {}).get("neuroglancer")
            view = f" ([view]({link}))" if link else ""
            lines.append(f"- stack {f['setup']}: **{kind_name(f['kind'])}**: {f['likely_source']}{view}")
    else:
        lines.append("None.")
    lines += ["", f"## The {min(max_events, len(events))} most unusual flagged ranges", ""]
    if events:
        lines += [
            "| how unusual | what | how far it spreads | usual causes | stack | slices | depth | view |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in events[:max_events]:
            link = e["links"].get("neuroglancer")
            view = f"[neuroglancer]({link})" if link else ""
            gz = e["evidence"].get("global_z", ["", ""])
            lines.append(
                f"| {e['severity']:.1f} | {kind_name(e['kind'])} | {scope_label(e['scope'])} | {e['likely_source']} | {e['setup']} "
                f"| {e['z_start']}-{e['z_stop']} | {gz[0]}-{gz[1]} | {view} |"
            )
    return "\n".join(lines) + "\n"


def _field_profile(scores, setups, offsets, z_ranges, bin_size: int) -> dict | None:
    """Median over tiles, per global slice (binned like the heatmaps), of the left/right and top/bottom sharpness
    ratios: a sample-level view of one-sided blur. ``typical`` gives, per bin, the tile (index into `setups`) whose
    own ratio is closest to that median, and its ratio: the tile the report shows for that depth."""
    out: dict = {"typical": {}}
    for axis, name in (("x", "left_right"), ("y", "top_bottom")):
        if not any(np.isfinite(scores[s][f"field_{axis}"]).any() for s in setups):
            return None
        _, full = global_matrix({s: scores[s][f"field_{axis}"] for s in setups}, offsets, z_ranges)
        order = [sorted(setups).index(s) for s in setups]  # global_matrix rows are in setup order
        full = full[order]
        n = math.ceil(full.shape[1] / bin_size)
        padded = np.full((full.shape[0], n * bin_size), np.nan)
        padded[:, : full.shape[1]] = full
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            per_tile = np.nanmedian(padded.reshape(full.shape[0], n, bin_size), axis=2)
            binned = np.nanmedian(np.nanmedian(padded, axis=0).reshape(n, bin_size), axis=1)
        out[name] = [None if not np.isfinite(v) else round(float(np.exp(v)), 3) for v in binned]
        typical = []
        for b in range(n):
            col = per_tile[:, b]
            if not np.isfinite(binned[b]) or not np.isfinite(col).any():
                typical.append(None)
                continue
            i = int(np.nanargmin(np.abs(col - binned[b])))
            typical.append([i, round(float(np.exp(col[i])), 3)])
        out["typical"][name] = typical
    return out


def _analysis_scale(ds: Dataset, setup: int, level: int) -> dict:
    """What the analysis level means for this dataset: xy downsampling and pixel size."""
    _, fy, _ = ds.downsampling(setup, level)
    px, dz = ds.pixel_size_um(setup, level)
    return {"xy_factor": float(fy), "px_um": float(px), "z_um": float(dz), "px0_um": float(px / fy)}


def with_shared(page: str) -> str:
    """`page` with the code and style the report and the index share, in place of its /*__TOUR_JS__*/,
    /*__TOUR_CSS__*/, /*__CHAT_JS__*/ and /*__CHAT_CSS__*/: the tour (tour.js, tour.css) and Ask Claude (chat.js,
    chat.css)."""
    files = resources.files("liconn_err")
    for name in ("tour", "chat"):
        for ext in ("css", "js"):
            page = page.replace(f"/*__{name.upper()}_{ext.upper()}__*/", files.joinpath(f"{name}.{ext}").read_text())
    return page


def render_html(
    result: dict,
    ds: Dataset,
    scores: dict[int, dict[str, np.ndarray]],
    heat: dict,
    offsets: dict[int, int],
    z_ranges: dict[int, tuple[int, int]],
    layers: dict[int, Layer | None],
    overlay: dict[str, dict] | None = None,
    flagged: dict | None = None,
    index: str | None = None,
) -> str:
    # Heatmap rows follow the tile grid (row by row, then by column). Sorting by the exact stitched offsets would
    # order a row's tiles by their few-pixel y differences instead.
    ordered = list(scores)
    size = ds.tiles[ordered[0]].size_xyz if ordered else (1, 1, 1)
    rows = grid_indices([float(ds.tiles[s].offset_vox[1]) for s in ordered], float(size[1]))
    cols = grid_indices([float(ds.tiles[s].offset_vox[0]) for s in ordered], float(size[0]))
    setups = [s for _, _, s in sorted(zip(rows, cols, ordered, strict=True))]
    panels = []
    n_global = max(z_ranges[s][1] + offsets[s] for s in setups) + 1
    bin_size = max(1, math.ceil(n_global / MAX_COLUMNS))
    for key, label, column, floor, cap, unit in PANELS:
        if column is None:
            if not heat:
                continue
            order = {int(s): i for i, s in enumerate(heat["setups"])}
            mat = np.stack([heat["blur_cross_tile"][order[s]] for s in setups])
        else:
            _, full = global_matrix(
                {s: np.where(scores[s]["valid"], scores[s][column], np.nan) for s in setups}, offsets, z_ranges
            )
            order = {s: i for i, s in enumerate(sorted(setups))}
            mat = np.stack([full[order[s]] for s in setups])
        panels.append(
            {
                "key": key,
                "label": label,
                "floor": floor,
                "cap": cap,
                "unit": unit,
                "flag_text": flag_points(result["detect_config"])[key],
                "packed": pack_rows([_pool(r, bin_size) for r in mat]),
            }
        )

    tiles = []
    for s in setups:
        t = ds.tiles[s]
        layer = layers.get(s)
        tiles.append(
            {
                "setup": s,
                "name": t.name,
                "offset": [float(v) for v in t.offset_vox],
                "size": list(t.size_xyz),
                "global_z0": z_ranges[s][0] + offsets[s],
                "z0": z_ranges[s][0],
                "layer": layer.to_dict() if layer else None,
                "fileglancer": _fileglancer(t.path),
            }
        )
    issues = group_issues(result["events"])
    data = {
        "dataset": result["dataset"],
        "level": result["level"],
        "z_factor": result["z_factor"],
        "bin": bin_size,
        "n_global": n_global,
        "tiles": tiles,
        "panels": panels,
        # Every flagged range, without its link (6 KB each; the page builds its own), so the problems match the
        # index's. The other ranges' boxes go into every viewer link, so they stay at the 500 most unusual.
        "events": [{k: v for k, v in e.items() if k != "links"} for e in result["events"]],
        "findings": result["tile_findings"],
        "seams": result.get("seams"),  # how well the overlaps line up (seams.summary), when `seams` was run
        # Without the flagged-range layer, the other flagged ranges are drawn as boxes (they travel in every link).
        "annotations": {} if flagged else event_box_layers(result["events"][:MAX_BOXES]),
        "viewer_colours": list(CATEGORICAL),  # kind colours in the viewer (event boxes, flagged ranges)
        "issues": issues,
        "steps": [list(s) for s in step_order(result["events"], issues)],
        "field_profile": _field_profile(scores, setups, offsets, z_ranges, bin_size),
        "kinds": list(EVENT_KINDS),  # colour slot order, as in the viewer's event boxes
        "unjudged_kinds": list(UNJUDGED_FRAMES),  # bad slices the charts grey out: no measure is judged on them
        "analysis": _analysis_scale(ds, setups[0], result["level"]) if setups else None,
        "overlay": overlay or {},
        "flagged": flagged,
        "focus": {key: list(channels) for key, channels in FOCUS_CHANNELS.items()},
        "panel_channel": dict(PANEL_CHANNELS),
        "view_tiles": VIEW_TILES,
        "scale": {"detail": DETAIL_SCALE, "whole": WHOLE_SCALE, "tile": TILE_SCALE},
        "view3d": {"orientation": list(VIEW_3D_ORIENTATION)},
        "pictures": result.get("pictures", []),
        "picture_gaps": result.get("picture_gaps", []),
        "tile_colours": [list(c) for c in TILE_COLOURS],  # BigDataViewer-style tile colouring (a page switch)
        "short_window": result["detect_config"]["short_window"],
        "how": how_texts(result["detect_config"], result["attribution_config"]),
        "tested_kinds": sorted(TESTED_KINDS),
        "verdict_label": VERDICT_LABEL,
        "kind_name": KIND_NAME,
        "tier_label": TIER_LABEL,
        "short": short_texts(result["detect_config"]),
        # For Ask Claude (chat.js): what the page is, its words, and the output root's index (`index`, relative).
        "assistant": {"about": assistant_about(result, issues), "words": ASSISTANT_WORDS, "index": index},
    }
    template = with_shared(resources.files("liconn_err").joinpath("report_template.html").read_text())
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    title = html.escape(Path(result["dataset"]).parent.parent.name)
    notes = assistant_notes(result, issues)
    howto = (
        f'<a class="theme" id="howto" href="{html.escape(posixpath.join(posixpath.dirname(index), PAGE))}" '
        'title="Every check, from one line to its math">How it\'s measured</a>'
        if index
        else ""
    )
    return (
        template.replace("__TITLE__", title).replace("__NOTES__", notes).replace("__HOWTO__", howto)
        .replace("__DATA__", payload)
    )  # fmt: skip
