"""Cross-tile context: decide whether an event is tile-local, regional or sample-wide, and name a likely source."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .detect import BLUR_METRICS, FRAME_KINDS, Event, blur_series

SCOPES = ("tile-local", "regional", "multi-tile", "sample-wide", "undetermined")
# How a scope is shown to a person (report, index, summary.md); events.json keeps the values above.
SCOPE_LABEL = {
    "tile-local": "one stack",
    "regional": "two neighbouring stacks",
    "multi-tile": "a group of stacks",
    "sample-wide": "most stacks at this depth",
}


def scope_label(scope: str) -> str:
    return SCOPE_LABEL.get(scope, scope)


KIND_NAME = {
    # What is measured, not its cause: less fine detail is blur only when the cause check says so (soft tissue and
    # tissue with less small structure measure the same).
    "blur": "less fine detail",
    "directional_blur": "less fine detail along one axis",
    "jitter": "sideways shift",
    "z_step": "spacing jump",
    "intensity": "brightness jump",
    "discontinuity": "sudden change between slices",
    "local_discontinuity": "sudden change in one region",
    "unrelated_frame": "mismatched slice",
    "duplicate_frame": "repeated slice",
    "dropped_frame": "blank slice",
    "seam": "seam between stacks",
    "tile_blur": "less fine detail than the other stacks",
    "tile_z_step": "spacing unlike the other stacks",
}
"""Kinds as shown (events.json keeps the keys): what you would see, with "slice" as the one word for one image."""
TIER_LABEL = {"major": "major", "minor": "minor", "note": "faint", "unjudged": "can't judge"}
"""Tiers as shown: "note" reads as the lowest level of how bad, not a remark; "unjudged" is not a level of how bad
but its absence (the problem was measured where there is too little tissue to rate it)."""


def kind_name(kind: str) -> str:
    """A kind as shown: "unrelated_frame" -> "mismatched slice", "local_motion" -> "local motion"."""
    return KIND_NAME.get(kind, kind.replace("_", " "))


def tier_label(tier: str) -> str:
    return TIER_LABEL.get(tier, tier)


LIKELY_SOURCE = {
    "blur": {
        "sample-wide": "the sample or the light path at this depth (sample preparation: a soft stripe at the same depth "
        "across stacks), or the tissue itself changing there",
        "multi-tile": "the sample or the light path at this depth (sample preparation: a soft stripe at the same depth "
        "across neighbouring stacks), or the tissue itself changing there",
        "regional": "local sample defect or illumination obstruction",
        "tile-local": "possible focus problem on this stack: check in the viewer",
    },
    "jitter": {
        "multi-tile": "systematic stage/scan behaviour at this depth",
        "sample-wide": "systematic stage/scan behaviour at this depth",
        "regional": "vibration or stage jitter during acquisition",
        "tile-local": "vibration or stage jitter during this stack's acquisition",
    },
    "z_step": {
        "multi-tile": "sample deformation or systematic z-stage behaviour at this depth",
        "sample-wide": "sample deformation or systematic z-stage behaviour at this depth",
        "regional": "local sample deformation",
        "tile-local": "z-stage step error during this stack",
    },
    "intensity": {
        "multi-tile": "labelling/absorption change at this depth across neighbouring stacks",
        "sample-wide": "sample-wide labelling/absorption change at this depth",
        "regional": "local labelling or illumination obstruction",
        "tile-local": "illumination/laser fluctuation during this stack",
    },
    "discontinuity": {
        "multi-tile": "sample tear or deformation at this depth",
        "sample-wide": "sample tear or deformation at this depth",
        "regional": "local sample motion or deformation",
        "tile-local": "sample or stage motion during this stack (possible skipped frames)",
    },
    "dropped_frame": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"), "camera or acquisition software dropped frames"
    ),
    "duplicate_frame": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"), "camera or acquisition software repeated frames"
    ),
    "saturation": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"), "detector saturation (gain or laser power too high)"
    ),
    "unrelated_frame": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"),
        "camera or acquisition software: a stale frame, one out of order, or one written mirrored",
    ),
    "stripes": {
        "sample-wide": "something in the light sheet's path at this depth across the sample (debris, bubbles, the "
        "gel surface)",
        "multi-tile": "something in the light sheet's path at this depth across neighbouring stacks (debris, bubbles, "
        "a dense structure)",
        "regional": "something absorbing or scattering in the light sheet's path here",
        "tile-local": "something in the light sheet's path in this stack (debris, a bubble, a dense structure); check "
        "in the viewer",
    },
    "local_discontinuity": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"),
        "a tear, local sample or gel motion, or something passing through (a bubble, debris); check in the viewer",
    ),
    "local_motion": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"),
        "sample or gel motion, not the stage",
    ),
    "directional_blur": dict.fromkeys(
        ("sample-wide", "multi-tile", "regional", "tile-local"),
        "motion during the exposure (stage or sample) or astigmatism; check in the viewer",
    ),
    "seam": {
        "sample-wide": "the registration does not line up the stacks at this depth: check or redo the stitching",
        "multi-tile": "the registration does not line up this row or block of stacks: check the stitching there, or "
        "the sample moved or swelled between their acquisitions",
        "regional": "the registration does not line up these neighbouring stacks, or the sample moved between their "
        "acquisitions",
        "tile-local": "the registration does not line up this pair of stacks, or the sample moved between their "
        "acquisitions",
    },
}


@dataclass(frozen=True)
class AttributionConfig:
    sample_wide_fraction: float = 0.5
    min_tiles_for_sample_wide: int = 3
    min_cluster: int = 3
    z_tolerance: int = 10
    tile_outlier_z: float = 3.0
    tile_dz_rel: float = 0.1
    # Blur within this many slices of where the tissue ends (the detector's edge_margin, 40, plus 30) is labelled
    # as the tissue surface: partly empty slices of a tilted surface read as blur. On the reference datasets the
    # five such events sit 43-57 slices from it, every other blur event at least 189.
    surface_slices: int = 70
    partial_coverage: float = 0.9
    """Near the tissue's end, a blur event is the surface's (`SURFACE_SOURCE`) only when its worst slice is partly
    empty: tissue coverage under this share of the tile's usual (`detail.coverage_rel`). In full slices it is
    real loss of detail where the tissue ends (`TISSUE_END_SOURCE`)."""


# The likely source once the evidence has spoken (report.group_issues): the scope table's source assumes an
# acquisition error, which a "likely tissue" or "sample moved" verdict rules out.
VERDICT_SOURCE = {
    "tissue": {
        "blur": "the tissue there has less fine texture (its edges are sharp): not blur",
        "z_step": "the tissue's structure changes there: not a stage step",
    },
    "sample": {
        "jitter": "the sample moving on its own (e.g. the gel creeping), not the stage",
        "local_motion": "the sample moving on its own (e.g. the gel creeping), not the stage",
    },
}
VERDICT_SOURCE_DEFAULT = {
    "tissue": "how the tissue looks there, not an imaging error",
    "sample": "the sample moving on its own, not the stage",
}


def verdict_source(kind: str, verdict: str | None, source: str) -> str:
    """The likely source of a problem of `kind` given its evidence `verdict`; `source` (the scope table's) when the
    verdict doesn't contradict it."""
    if verdict not in VERDICT_SOURCE_DEFAULT:
        return source
    return VERDICT_SOURCE[verdict].get(kind, VERDICT_SOURCE_DEFAULT[verdict])


TISSUE_END_SOURCE = (
    "detail fades toward where the tissue ends, in slices still full of tissue: degradation deep in the sample "
    "(scattering, aberration) or damaged tissue at its edge; check in xz"
)
SURFACE_SOURCE = (
    "partly empty slices at the tissue surface, which read as blur; usually not an acquisition error (check in xz "
    "that the tissue next to it is sharp)"
)


# Tile-local blur, by how much fine detail is left at its worst slice (detail_rel; grades as in the report).
FOCUS_SOURCES = (
    (0.5, "focus failure on this stack: fine detail well below normal (usually fixable by re-imaging)"),
    (0.8, "possible focus problem on this stack, or tissue content: check in the viewer"),
    (float("inf"), "small sharpness dip, likely tissue content: check in the viewer before re-imaging"),
)
TILE_BLUR_SOURCE = (
    "less fine detail than the other stacks at every depth: tissue content (e.g. many large nuclei) or a focus offset; compare "
    "it with its neighbours across the stack edges"
)


def source_for(e: Event, scope: str) -> str:
    """Likely source of an event in plain words, hedged by its own evidence: tile-local blur by its effect size,
    a single-slice z-step as unconfirmed; otherwise the LIKELY_SOURCE table."""
    if e.kind == "blur" and scope == "tile-local" and e.detail.get("detail_rel") is not None:
        return next(text for limit, text in FOCUS_SOURCES if e.detail["detail_rel"] < limit)
    if e.kind == "z_step" and scope == "tile-local" and e.detail.get("n_slices", 1) <= 2:
        return (
            f"one slice's spacing estimate is off: possible z-stage step between frames {e.peak_z - 1} and "
            f"{e.peak_z} (unconfirmed: check the stage log)"
        )
    return LIKELY_SOURCE[e.kind].get(scope, "undetermined (analyze more stacks)")


def near_tissue_end(e: Event, cfg: AttributionConfig) -> str | None:
    """ "top" or "bottom" when a blur event lies within `cfg.surface_slices` of where the tissue ends."""
    if e.kind != "blur":
        return None
    near = {k: e.detail.get(f"to_surface_{k}") for k in ("top", "bottom")}
    near = {k: d for k, d in near.items() if d is not None and d <= cfg.surface_slices}
    return min(near, key=near.get) if near else None


def surface_side(e: Event, cfg: AttributionConfig) -> str | None:
    """ "top" or "bottom" when a blur event is the tissue surface's: near where the tissue ends (`near_tissue_end`)
    and its worst slice partly empty (coverage under `cfg.partial_coverage` of the tile's usual, or unknown)."""
    side = near_tissue_end(e, cfg)
    cov = e.detail.get("coverage_rel")
    return side if side and (cov is None or cov < cfg.partial_coverage) else None


def global_z_offsets(offsets_vox_z: dict[int, float], z_factor: float = 1.0) -> dict[int, int]:
    """Integer global-z offset of each tile at the analysis level, relative to the shallowest tile."""
    lo = min(offsets_vox_z.values())
    return {s: int(round((o - lo) / z_factor)) for s, o in offsets_vox_z.items()}


def attribute(
    events: list[Event],
    z_ranges: dict[int, tuple[int, int]],
    offsets: dict[int, int],
    neighbors: dict[int, list[int]],
    cfg: AttributionConfig | None = None,
    tissue: dict[int, np.ndarray] | None = None,
) -> list[Event]:
    """Fill `scope`, `likely_source` and `evidence` on each event in place. A tile covers a depth when its stack
    spans it and, given `tissue` (per tile, the detector's tissue-slice mask from its first slice), it has tissue
    there: a tile that is empty at that depth cannot show the problem, so it does not count against it."""
    cfg = cfg or AttributionConfig()
    has_tissue = {s: np.concatenate([[0], np.cumsum(np.asarray(v, dtype=int))]) for s, v in (tissue or {}).items()}

    def covers(s: int, g0: int, g1: int) -> bool:
        a, b = z_ranges[s]
        if a + offsets[s] > g1 or b + offsets[s] < g0:
            return False
        if s not in has_tissue:
            return True
        c = has_tissue[s]
        i0 = int(np.clip(g0 - offsets[s] - a, 0, c.size - 1))
        i1 = int(np.clip(g1 - offsets[s] - a + 1, 0, c.size - 1))
        return c[i1] > c[i0]

    tol = cfg.z_tolerance
    # A seam is between two stacks: both count as affected.
    stacks = lambda o: {o.setup, *o.detail.get("pair", ())}  # noqa: E731
    by_kind: dict[str, list[Event]] = {}
    for e in events:
        by_kind.setdefault(e.kind, []).append(e)

    for e in events:
        g0, g1 = e.z_start + offsets[e.setup] - tol, e.z_stop + offsets[e.setup] + tol
        affected = set().union(*(
            stacks(o) for o in by_kind[e.kind] if o.z_start + offsets[o.setup] <= g1 and o.z_stop + offsets[o.setup] >= g0
        ))  # fmt: skip
        affected |= stacks(e)
        # A stack that shows the problem there could show it: blank, repeated and saturated slices are flagged in
        # empty space too, where no stack has tissue.
        covering = [s for s in z_ranges if covers(s, g0, g1) or s in affected]
        nb = sorted(affected & set(neighbors.get(e.setup, [])))
        cluster = _connected(e.setup, affected, neighbors)
        frac = len(affected) / max(1, len(covering))
        if len(covering) < 2:
            scope = "undetermined"
        elif len(covering) >= cfg.min_tiles_for_sample_wide and frac >= cfg.sample_wide_fraction:
            scope = "sample-wide"
        elif len(cluster) >= cfg.min_cluster:
            scope = "multi-tile"
        elif len(cluster) > 1:
            scope = "regional"
        else:
            scope = "tile-local"
        e.scope = scope
        surface = surface_side(e, cfg)
        end = None if surface else near_tissue_end(e, cfg)
        e.likely_source = SURFACE_SOURCE if surface else TISSUE_END_SOURCE if end else source_for(e, scope)
        e.evidence = {
            **({"at_surface": surface} if surface else {}),
            **({"near_tissue_end": end} if end else {}),
            "global_z": [e.z_start + offsets[e.setup], e.z_stop + offsets[e.setup]],
            "tiles_covering": len(covering),
            "tiles_affected": sorted(affected),
            "fraction_affected": round(frac, 3),
            "neighbors_affected": nb,
            "connected_tiles": sorted(cluster),
        }
    return events


def _connected(start: int, members: set[int], neighbors: dict[int, list[int]]) -> set[int]:
    seen, todo = {start}, [start]
    while todo:
        for n in neighbors.get(todo.pop(), []):
            if n in members and n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


def global_matrix(
    per_tile: dict[int, np.ndarray], offsets: dict[int, int], z_ranges: dict[int, tuple[int, int]]
) -> tuple[list[int], np.ndarray]:
    """Stack per-tile series onto a shared global-z axis (NaN where a tile has no data)."""
    setups = sorted(per_tile)
    n = max(z_ranges[s][1] + offsets[s] for s in setups) + 1
    out = np.full((len(setups), n), np.nan)
    for i, s in enumerate(setups):
        a = z_ranges[s][0] + offsets[s]
        v = np.asarray(per_tile[s], dtype=float)
        out[i, a : a + v.size] = v
    return setups, out


def tile_findings(
    metrics: dict[int, dict[str, np.ndarray]],
    valid: dict[int, np.ndarray],
    offsets: dict[int, int],
    z_ranges: dict[int, tuple[int, int]],
    cfg: AttributionConfig | None = None,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Tiles that are consistently worse than their peers at the same depth (e.g. a whole-tile focus failure)."""
    cfg = cfg or AttributionConfig()
    findings: list[dict] = []
    if len(metrics) < 3:
        return findings, {}
    oriented = []
    for name, sign in BLUR_METRICS.items():
        series = {s: np.where(valid[s], blur_series(m, name), np.nan) for s, m in metrics.items() if name in m}
        setups, mat = global_matrix(series, offsets, z_ranges)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(mat, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(mat - med), axis=0)
            oriented.append(sign * (mat - med) / np.where(mad > 0, mad, np.nan))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        blur_cross = np.nanmean(oriented, axis=0)
        per_tile_score = np.nanmedian(blur_cross, axis=1)
    heat = {"setups": np.array(setups), "blur_cross_tile": blur_cross}
    for s, score in zip(setups, per_tile_score, strict=True):
        if np.isfinite(score) and score > cfg.tile_outlier_z:
            findings.append(
                {
                    "kind": "tile_blur",
                    "setup": int(s),
                    "score": float(score),
                    "likely_source": TILE_BLUR_SOURCE,
                }
            )

    dz = {s: np.nanmedian(np.where(valid[s], m["dz_um"], np.nan)) for s, m in metrics.items() if "dz_um" in m}
    finite = [v for v in dz.values() if np.isfinite(v)]
    if len(finite) >= 3:
        ref = float(np.median(finite))
        for s, v in dz.items():
            if np.isfinite(v) and abs(v / ref - 1) > cfg.tile_dz_rel:
                findings.append(
                    {
                        "kind": "tile_z_step",
                        "setup": int(s),
                        "dz_um": float(v),
                        "dataset_median_dz_um": ref,
                        "likely_source": "z-step calibration or stage behaviour differs on this stack",
                    }
                )
    return findings, heat


# How bad an event looks, from its own measurement rather than its score: the score says how unusual a slice is
# for its tile, and a steady tile scores high for a small change. One 0-1 scale for every kind, linear in the
# measurement and 0.5 where it becomes obvious, so VISIBLE reads as "visible up close" (for blur, effect is
# 1 - the fine detail left, and these are its 80% and 50% marks).
VISIBLE, OBVIOUS = 0.2, 0.5
OBVIOUS_AT = {
    "blur": 0.5, "jitter": 1.0, "intensity": 0.5, "z_step": 1.0, "saturation": 0.01, "stripes": 1.0,
    "directional_blur": float(np.log(2)), "local_discontinuity": 4.0, "local_motion": 1.0, "seam": 3.0,
}  # fmt: skip
"""Where each kind is obvious, in its measurement: blur 1 - `detail_rel`; jitter `max_shift_um`; intensity
|`rel_change`|; z_step |`dz_rel` - 1| (1 for a skipped plane); saturation the saturated pixel fraction (severity);
stripes `rel_change` - 1 (twice the usual axis-line power); directional_blur |ln `aniso_rel`| (the x/y balance of
fine detail halved or doubled); local_discontinuity the number of patches (4: a 2 x 2 group); local_motion the
region's own shift in um; seam how far the neighbouring stack's view is from lining up, in um (`misfit_um`: the
sideways or depth offset, the search's 10 um when nothing matches).
Frame problems are always obvious (a whole frame is wrong); discontinuities have no size measure (None)."""


def _measure(e: dict) -> float | None:
    d = e.get("detail") or {}
    get = {
        "blur": lambda: 1 - d["detail_rel"],
        "jitter": lambda: d["max_shift_um"],
        "intensity": lambda: abs(d["rel_change"]),
        "z_step": lambda: abs(d["dz_rel"] - 1),
        "saturation": lambda: e["severity"],
        "stripes": lambda: d["rel_change"] - 1,
        "directional_blur": lambda: abs(np.log(d["aniso_rel"])),
        "local_discontinuity": lambda: d["patches"],
        "local_motion": lambda: d["shift_um"],
        "seam": lambda: d["misfit_um"],
    }.get(e["kind"])
    try:
        v = get() if get else None
    except (KeyError, TypeError):
        return None
    return float(v) if v is not None and np.isfinite(v) else None


def effect(e: dict) -> float | None:
    """How bad event `e` looks, 0-1 (see OBVIOUS_AT), or None when its kind has no size measure."""
    if e["kind"] in FRAME_KINDS:
        return 1.0
    v = _measure(e)
    return None if v is None else round(min(1.0, 0.5 * max(v, 0.0) / OBVIOUS_AT[e["kind"]]), 3)


def visibility(fx: float) -> str:
    return "obvious" if fx >= OBVIOUS else "visible up close" if fx >= VISIBLE else "subtle"


def effect_text(e: dict) -> str:
    """Event `e`'s measurement in words, e.g. "fine detail 20% of normal"."""
    d = e.get("detail") or {}
    if e["kind"] == "dropped_frame":
        return "a blank slice"
    if e["kind"] == "duplicate_frame":
        return "a slice repeating the one before"
    if e["kind"] == "unrelated_frame":
        return "a slice matching neither neighbour"
    if _measure(e) is None:
        return "no size measure"
    return {
        "blur": lambda: (
            f"fine detail {round(100 * d['detail_rel'])}% of normal"
            if d["detail_rel"] <= 1
            else "no loss of fine detail"
        ),  # flagged on its score alone (e.g. noise in nearly empty patches)
        "jitter": lambda: f"shifted {d['max_shift_um']:.2f} µm",
        "intensity": lambda: f"intensity {100 * d['rel_change']:+.0f}%",
        "z_step": lambda: f"spacing {d['dz_rel']:.2f}× the usual",
        "saturation": lambda: f"{100 * e['severity']:.2f}% of pixels saturated",
        "stripes": lambda: f"stripes along {d['axis']}: {d['rel_change']:.1f}× the usual",
        "directional_blur": lambda: (
            f"softer along {d['softer_along']}: fine-detail balance {d['aniso_rel']:.2f}× the usual"
        ),
        "local_discontinuity": lambda: f"{d['patches']} patches stop matching the slice before",
        "local_motion": lambda: f"{d['patches']} patches moved {d['shift_um']:.2f} µm on their own",
        "seam": lambda: seam_text(d),
    }[e["kind"]]()


def xy_text(d: dict) -> str:
    """An offset's two parts in the slice, " (x +3.1, y -2.2)" in µm, or "" where they were not recorded."""
    if d.get("dx_um") is None or d.get("dy_um") is None:
        return ""
    return f" (x {d['dx_um']:+.1f}, y {d['dy_um']:+.1f})"


def seam_text(d: dict) -> str:
    """A seam's offset in words: "stack 289 off by 3.8 µm (x +3.1, y -2.2) and 4 slices deeper in z"."""
    b = d["neighbour"]
    if d.get("unmatched") or d.get("offset_um") is None:
        return f"doesn't line up with stack {b} within {d.get('max_shift_um', 10):g} µm"
    dz = d.get("dz") or 0
    depth = f"{abs(dz)} slice{'s' if abs(dz) != 1 else ''} {'deeper' if dz > 0 else 'shallower'} in z" if dz else ""
    side = f"off by {d['offset_um']:.1f} µm{xy_text(d)}" if d["offset_um"] >= 0.5 or not depth else ""
    return f"stack {b} " + " and ".join(x for x in (side, depth) if x)


# Issue tiers, what to do about each (report.group_issues ranks issues by tier, then by effect and extent).
TIERS = ("major", "minor", "note", "unjudged")
MAJOR_SLICES = 10
"""An obvious problem is major once it covers this many tile-slices (summed over its tiles); fewer is minor."""


THIN_TISSUE = 0.5
"""A problem whose worst range was measured where less of the slice than this is tissue cannot be judged."""
THIN_FEATURES = 0.25
"""... or where fewer of the slice's patches than this have structure (the rest is smooth haze). In the two fly
datasets 32 of the 47 major problems were such slices (where the tissue ends, deep haze); none of the 14 in the six
mouse datasets (docs/validation.md)."""


def thin(kind: str, tissue: float | None, features: float | None) -> str | None:
    """Why a problem's worst range has too little to judge it by, or None: its slice is mostly empty or mostly haze.
    Not for bad slices (blank, repeated, mismatched: wrong whatever they show) or seams (no such figure)."""
    if kind in FRAME_KINDS or kind == "seam":
        return None
    if tissue is not None and tissue < THIN_TISSUE:
        return f"measured where only {100 * tissue:.0f}% of the slice is tissue: too little to judge"
    if features is not None and features < THIN_FEATURES:
        return f"measured where only {100 * features:.0f}% of the slice has structure (the rest is haze): too little to judge"
    return None


def tier(
    kind: str,
    fx: float | None,
    tile_slices: int,
    stack_end: str | None = None,
    surface: str | None = None,
    thin: str | None = None,
) -> tuple[str, str]:
    """(tier, reason) of an issue from its worst effect `fx` and its extent: major (worth acting on), minor
    (check it), note (shown "faint": barely visible). A review priority: how visible, over how many slices, and
    where (a bad slice at a stack's end is minor by position). "unjudged" (shown "can't judge") is apart from
    those three: at the tissue surface, or on a mostly empty or hazy slice (`thin`), how visible says nothing."""
    if surface:
        return "unjudged", "at the tissue surface: partly empty slices look blurry"
    if thin:
        return "unjudged", thin
    if kind in FRAME_KINDS:
        if stack_end:
            return "minor", f"only each stack's {stack_end} slice"
        return "major", "in the middle of a stack"
    if fx is None:
        return "minor", "size not measured"
    slices = f"{tile_slices} slice{'s in all' if tile_slices != 1 else ''}"  # summed over the problem's stacks
    if fx >= OBVIOUS:
        return (
            ("major", f"obvious, {slices}") if tile_slices >= MAJOR_SLICES else ("minor", f"obvious, but only {slices}")
        )
    if fx >= VISIBLE:
        return "minor", f"visible up close, {slices}"
    return "note", slices  # the badge says faint
