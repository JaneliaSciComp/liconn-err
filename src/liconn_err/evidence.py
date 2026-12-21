"""Evidence for flagged events: is it the acquisition, or the tissue?

A score says a slice is unusual for its tile, not why. Tissue can look unusual too: a vessel, a dark region, a
fibre tract or the tissue's edge lowers fine detail or throws off the spacing estimate. Four tests, each reading
little data, and only for flagged events:

1. **Same tissue, two tiles** (`overlap_test`, blur and z-steps): neighbouring tiles image the same strip of
   tissue (the overlap) at the same depth, from another part of their field and at another time. A change that is
   the tissue's shows in both; one that is this tile's acquisition does not.
2. **Sharpest edges** (`edge_test`, blur): real optical blur widens every edge, the sharpest included; soft-looking
   tissue (nuclei, a vessel lumen) keeps sharp borders. At full resolution around the event's worst spot, the
   sharpest edges (99.5th percentile of the gradient over the intensity range) are compared with the same spot at
   a normal depth, against what blur of that strength does to them (`EDGE_CALIBRATION`).
3. **Whole field or one region** (z-steps, jitter; from the per-patch measures, no reads): a stage step lowers the
   correlation in every patch, and a stage jitter moves every patch together. A change confined to one region is
   the tissue (or the sample moving), not the stage.
4. **Mirrored frame** (`mirror_test`, unrelated frames): a frame written flipped is unrelated to its neighbours as
   recorded but matches them once flipped back, as well as neighbouring slices match each other.

`gather` runs them for the events behind each issue (its worst few), caches the results in `evidence.json` next to
the analysis, and sets ``evidence.verdict`` with ``evidence.verdict_text`` on each event it checked:

- "acquisition": this tile's imaging (worse than its neighbour on the same tissue, real blur in one tile, a
  field-wide z-step, a stage jitter, a mirrored frame);
- "depth": the same at this depth in every tile looking there (the neighbour sees it too): real, but not this
  tile's imaging. The sample at that depth or the optics at that stage height: these data cannot tell them apart
  when the stacks start at nearly the same height;
- "sample": part of the sample moved on its own (not the stage);
- "tissue": the tissue's look, not an error (edges intact; a z-step confined to one region);
- "unclear": the checks disagree or say nothing.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .analyzer import AnalyzerConfig, SliceAnalyzer
from .config import write_text_atomic
from .dataset import Dataset
from .preview import FLIPS, closeup_box, matched_reference

EVIDENCE = "evidence.json"
TESTED_KINDS = frozenset({"blur", "z_step", "jitter", "unrelated_frame", "duplicate_frame", "dropped_frame"})
"""Kinds the evidence step can judge; the others (directional blur, discontinuities, local motion, ...) have no test
yet."""
VERDICT_LABEL = {
    "acquisition": "imaging error",
    "depth": "neighbours have it too",
    "sample": "sample moved",
    "tissue": "not an error",
    "unclear": "inconclusive",
    "unchecked": "not checked",
    "notest": "no check for this kind",
}
"""The cause check's result as shown (index, report, summary.md), with the two reasons a problem has none:
"unchecked" (its kind has a check that didn't reach it) and "notest" (no check for its kind)."""

# Fine detail left (the detector's `detail_rel`) -> the sharpest edges' width ratio that blur of that strength gives.
# Measured by blurring clean Mouse-B tissue at full resolution with Gaussians of 0.15-2 um (docs/validation.md).
EDGE_CALIBRATION = ((0.0, 0.16), (0.01, 0.27), (0.09, 0.40), (0.35, 0.56), (0.66, 0.73), (0.9, 0.9), (1.0, 1.0))


@dataclass(frozen=True)
class EvidenceConfig:
    events_per_issue: int = 3
    """The worst-looking events of each issue that are checked."""
    max_events: int = 300
    edge_crop_um: float = 80.0
    """Side of the full-resolution crop around the event's worst spot for the edge test, um."""
    reference_margin: int = 20
    """The edge test's comparison slice is at least this many slices outside the event."""
    reference: str = "normal sharpness, same tissue"
    """How the comparison slice is chosen (`preview.matched_reference`); part of the config so cached checks made
    with another rule (the nearest unflagged slice) are redone."""
    edge_blur_margin: float = 0.1
    """Edges within this of what blur of the event's strength gives: real blur."""
    edge_tissue_margin: float = 0.25
    """Edges this much sharper than blur would leave them (and at least 0.9x usual): the tissue."""
    edges_intact: float = 0.97
    """Edges at least this sharp relative to usual: not blur, whatever its strength."""
    overlap_half: int = 6
    overlap_gap: int = 120
    min_strip_um: float = 30.0
    """Overlap strips narrower than this (um) are not used."""
    same: tuple[float, float] = (0.75, 1.33)
    """This tile's change over the neighbour's, on the same tissue, within this: the same change."""
    worse: float = 0.7
    """This tile's change under this fraction of the neighbour's: this tile is worse."""
    field_wide: float = 0.6
    local: float = 0.3
    max_frames: int = 200
    """Unrelated frames checked for mirroring (all of them up to this; three slice reads each)."""
    mirror_highpass_um: float = 10.0
    """Coarse illumination (Gaussian of this sigma, um) removed before the mirror test's correlations."""
    mirror_match: float = 0.8
    """Flipped back, a mirrored frame correlates with its neighbour at least this fraction of what neighbouring
    slices give."""


SOFT_STRIP = 0.85
"""An overlap strip whose fine detail at the event is under this fraction of its usual is soft: the blur reaches it
(`overlap_test`'s ratios)."""


def expected_edges(detail_rel: float) -> float:
    """The sharpest edges' ratio that blur leaving `detail_rel` of the fine detail gives (EDGE_CALIBRATION)."""
    x, y = zip(*EDGE_CALIBRATION, strict=True)
    return float(np.interp(np.clip(detail_rel, 0.0, 1.0), x, y))


def sharpest_edges(img: np.ndarray) -> float:
    """The sharpest edges of a full-resolution crop: 99.5th percentile of the gradient magnitude (after a light
    smoothing against shot noise) over the intensity range (1st-99th percentile)."""
    a = np.asarray(img, dtype=np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(a, 0.7))
    lo, hi = np.percentile(a, [1, 99])
    return float(np.percentile(np.hypot(gy, gx), 99.5) / max(hi - lo, 1e-6))


def edge_test(ds: Dataset, e: dict, cfg: EvidenceConfig, reference: dict | None) -> dict | None:
    """Sharpest edges at the event's worst spot (full resolution, peak slice) over the same spot at a like-for-like
    slice (`preview.matched_reference`: normal sharpness, the same kind of tissue), and what blur of the event's
    strength would give. {"no_match": True, ...} when no slice qualifies: other tissue would decide the result."""
    if not e.get("focus_xy") or e.get("detail", {}).get("detail_rel") is None or reference is None:
        return None
    if reference.get("z") is None:
        return {"no_match": True, "why": reference.get("why", ""), "near": reference.get("near")}
    s, z = e["setup"], e["peak_z"]
    arr = ds.open(s, 0)
    ys, xs = closeup_box(ds, s, e["focus_xy"], cfg.edge_crop_um)  # the report's close-up shows this crop
    zr = reference["z"]
    a, b = (np.asarray(arr[k, ys, xs].read().result()) for k in (z, zr))
    if min(a.shape) < 64:
        return None
    rel = sharpest_edges(a) / max(sharpest_edges(b), 1e-9)
    return {"edge_rel": round(rel, 3), "expected": round(expected_edges(e["detail"]["detail_rel"]), 3), "ref_z": zr}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def mirror_test(ds: Dataset, e: dict, level: int, cfg: EvidenceConfig) -> dict | None:
    """Is unrelated frame `e` a mirrored frame? Correlation (coarse illumination removed) of its slice with the
    nearest slice outside the event, as recorded and flipped each way (FLIPS), and of that slice with the next one
    out (what neighbouring slices give)."""
    s, z = e["setup"], int(e["peak_z"])
    arr = ds.open(s, level)
    n = arr.shape[0]
    zn, step = (e["z_stop"] + 1, 1) if e["z_stop"] + 2 < n else (e["z_start"] - 1, -1)
    if not (0 <= zn < n and 0 <= zn + step < n):
        return None
    sigma = cfg.mirror_highpass_um / ds.pixel_size_um(s, level)[0]

    def detail(k: int) -> np.ndarray:
        x = np.asarray(arr[k].read().result(), np.float32)
        return x - ndi.gaussian_filter(x, sigma)

    a, b, c = (detail(k) for k in (z, zn, zn + step))
    return {
        "neighbour_z": int(zn),
        "as_is": round(_corr(a, b), 3),
        "flipped": {name: round(_corr(a[f], b), 3) for name, f in FLIPS.items()},
        "neighbours": round(_corr(b, c), 3),
    }


def mirrored(checks: dict, cfg: EvidenceConfig) -> str | None:
    """The flip (a FLIPS key) that makes the frame match its neighbour, from its mirror test, or None."""
    m = checks.get("mirror")
    if not m:
        return None
    name, r = max(m["flipped"].items(), key=lambda kv: kv[1])
    return name if r >= cfg.mirror_match * m["neighbours"] and r - m["as_is"] >= 0.3 else None


def _strip(ds: Dataset, s: int, other: int, f: float) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1), analysis px (downsampling `f`), of the part of tile `s` that tile `other` also covers."""
    a, b = ds.tiles[s], ds.tiles[other]
    ax0, ay0, ax1, ay1 = a.world_bbox_xy
    bx0, by0, bx1, by1 = b.world_bbox_xy
    x0, x1, y0, y1 = max(ax0, bx0), min(ax1, bx1), max(ay0, by0), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    ox, oy = a.offset_vox[0], a.offset_vox[1]
    # Clipped to the tile: registrations with a small shear or tilt (not just a shift) put the bounding boxes' edges a
    # few pixels off the tile's own pixel grid.
    h, w = a.size_xyz[1] / f, a.size_xyz[0] / f
    ys = max(0, int((y0 - oy) / f)), min(int(h), int((y1 - oy) / f))
    xs = max(0, int((x0 - ox) / f)), min(int(w), int((x1 - ox) / f))
    if ys[1] <= ys[0] or xs[1] <= xs[0]:
        return None
    return ys[0], ys[1], xs[0], xs[1]


def _strip_series(ds: Dataset, s: int, box, z0: int, z1: int, level: int) -> dict | None:
    """Whole-strip metrics (fine/coarse ratio, spacing) of slices z0..z1-1 of tile `s` at `level`."""
    arr = ds.open(s, level)
    z0, z1 = max(0, z0), min(arr.shape[0], z1)
    if z1 - z0 < 3:
        return None
    y0, y1, x0, x1 = box
    px, dz = ds.pixel_size_um(s, level)
    an = SliceAnalyzer(AnalyzerConfig(pixel_size_um=px, z_step_um=dz))
    vol = np.asarray(arr[z0:z1, y0:y1, x0:x1].read().result(), np.float32)
    rows = [an.update(sl) for sl in vol]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in ("hf_ratio", "dz_um")}


def overlap_test(ds: Dataset, e: dict, offsets: dict[int, int], level: int, cfg: EvidenceConfig) -> list[dict]:
    """For each neighbour sharing a usable strip: the event's change in this tile's part of the strip and in the
    neighbour's view of the same tissue. Blur: fine/coarse ratio around the peak over that at nearby depths.
    z-step: spacing at the peak slice over its neighbourhood."""
    a, za = e["setup"], e["peak_z"]
    f = ds.downsampling(a, level)[1]
    out = []
    for b in ds.neighbors(a):
        if b not in offsets:
            continue
        sa, sb = _strip(ds, a, b, f), _strip(ds, b, a, f)
        min_px = cfg.min_strip_um / ds.pixel_size_um(a, level)[0]
        if sa is None or sb is None or min(sa[1] - sa[0], sa[3] - sa[2], sb[1] - sb[0], sb[3] - sb[2]) < min_px:
            continue
        zb = za + offsets[a] - offsets[b]
        ratio = {}
        for tile, box, z in ((a, sa, za), (b, sb, zb)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if e["kind"] == "z_step":
                    sr = _strip_series(ds, tile, box, z - 15, z + 16, level)
                    if sr is None or sr["dz_um"].size < 31:
                        break
                    v = sr["dz_um"]
                    ratio[tile] = float(v[15] / np.nanmedian(np.delete(v, 15)))
                else:
                    h, g = cfg.overlap_half, cfg.overlap_gap
                    ev = _strip_series(ds, tile, box, z - h, z + h + 1, level)
                    base = [_strip_series(ds, tile, box, z + d - h, z + d + h + 1, level) for d in (-g, g)]
                    base = [x["hf_ratio"] for x in base if x is not None]
                    if ev is None or not base:
                        break
                    ratio[tile] = float(np.nanmedian(ev["hf_ratio"]) / np.nanmedian(np.concatenate(base)))
        if len(ratio) == 2 and all(np.isfinite(list(ratio.values()))):
            out.append({"tile": int(b), "this": round(ratio[a], 3), "neighbour": round(ratio[b], 3)})
    return out


def verdict(e: dict, checks: dict, cfg: EvidenceConfig) -> tuple[str, str] | None:
    """("acquisition" | "depth" | "sample" | "tissue" | "unclear", why) from an event's checks, or None without any."""
    kind = e["kind"]
    if kind == "z_step":
        misaligned = bool(e.get("detail", {}).get("misaligned"))
        frac = None if misaligned else e.get("detail", {}).get("field_frac")
        if frac is not None:
            if frac >= cfg.field_wide:
                return (
                    "acquisition",
                    f"the whole image stops matching at that slice ({round(100 * frac)}% of the tissue), as after a stage step",
                )
            if frac <= cfg.local:
                return (
                    "tissue",
                    f"only part of the image changes ({round(100 * frac)}% of the tissue); a stage step changes all of it",
                )
        ov = checks.get("overlap") or []
        if ov:
            edges = [o["this"] for o in ov]
            if max(edges) < 1.15:
                return "tissue", (
                    f"the spacing is normal at the stack's edges ({min(edges):.2f}-{max(edges):.2f}× usual); "
                    "a stage step would show there too"
                )
            if np.median(edges) >= 1.2:
                return "acquisition", f"the spacing jumps at the stack's edges too ({np.median(edges):.2f}× usual)"
        if misaligned:
            return "unclear", (
                "the image's shift there was not its tissue's (something else moved), so its parts cannot be compared"
            )
        return ("unclear", "neither the whole image nor clearly one part of it") if (ov or frac is not None) else None
    if kind == "jitter":
        frac = e.get("detail", {}).get("moving_frac")
        if frac is None:
            return None
        if frac <= cfg.local:
            return "acquisition", "the whole image shifted together, as a stage move does"
        return "sample", f"only part of the image moved ({round(100 * frac)}%): the tissue, not the stage"
    if kind == "duplicate_frame":
        return "acquisition", "the same slice saved twice (camera or software)"
    if kind == "dropped_frame":
        return "acquisition", "a blank or flat slice (camera or software)"
    if kind == "unrelated_frame":
        flip = mirrored(checks, cfg)
        if not flip:
            if "mirror" not in checks:
                return None
            return "acquisition", "matches neither neighbouring slice, even flipped: it does not belong here"
        m = checks["mirror"]
        return "acquisition", (
            f"saved mirrored ({flip}): flipped back, it matches slice {m['neighbour_z']} (correlation "
            f"{m['flipped'][flip]:.2f}, neighbouring slices {m['neighbours']:.2f}; as recorded {m['as_is']:.2f})"
        )
    if kind != "blur":
        return None
    ov, edge = checks.get("overlap") or [], checks.get("edges")
    no_match = bool(edge and edge.get("no_match"))
    edge = None if no_match else edge
    where = None
    soft = [o for o in ov if o["this"] < SOFT_STRIP]
    if soft:
        same = [o for o in soft if cfg.same[0] <= o["this"] / max(o["neighbour"], 1e-9) <= cfg.same[1]]
        worse = [o for o in soft if o["this"] < cfg.worse * o["neighbour"]]
        both = [o for o in soft if o["neighbour"] < SOFT_STRIP]
        if e.get("scope") in ("sample-wide", "multi-tile") and len(both) > len(soft) / 2:
            # Across tiles, one tile's sharp side faces its neighbour's soft side when the blur is one-sided, so
            # "worse than the neighbour" is the field position; the neighbour being soft too is what counts.
            where = "both"
        elif len(worse) > len(soft) / 2:
            where = "this tile"
        elif len(same) > len(soft) / 2:
            where = "both"
    real = None
    if edge:
        if edge["edge_rel"] <= edge["expected"] + cfg.edge_blur_margin:
            real = True
        elif edge["edge_rel"] >= min(cfg.edges_intact, max(0.9, edge["expected"] + cfg.edge_tissue_margin)):
            real = False
    edge_txt = (
        f"sharpest edges {edge['edge_rel']:.2f}× as sharp as usual, where blur this strong would leave about "
        f"{edge['expected']:.2f}×"
        if edge
        else ""
    )
    if no_match and where != "this tile":
        # The neighbouring stack sees the same tissue, so it can't tell soft tissue from blur either; with no
        # like-for-like slice, the sharpest edges can't decide.
        return "unclear", "no similar tissue at normal sharpness nearby to compare its sharpness with"
    if real is False:
        return "tissue", f"softer-looking tissue, not blur: its sharpest edges are still sharp; {edge_txt}" + (
            "; the neighbouring stack sees the same" if where == "both" else ""
        )
    if where == "this tile":
        return "acquisition", "blurrier than the neighbouring stack on the same tissue" + (
            f"; {edge_txt}" if edge else ""
        )
    if real and where == "both":
        return (
            "depth",
            f"the neighbouring stack is just as soft on the same tissue; the sharpest edges are softer too: {edge_txt}",
        )
    if real:
        return "acquisition", f"even the sharpest edges are blurred; {edge_txt}"
    if where == "both":  # the same at this depth in both tiles: real blur there or soft tissue, only the edges can tell
        tail = f"; edges between blurred and intact: {edge_txt}" if edge else ""
        return "depth", f"the neighbouring stack is just as soft on the same tissue{tail}"
    if edge or ov:
        return "unclear", f"the checks disagree; {edge_txt}" if edge_txt else "the overlaps disagree"
    return None


def _key(e: dict) -> str:
    """What the checks of flagged range `e` depend on: a range detected again with the same first slice but another
    last or worst slice, or another worst spot, is checked again."""
    spot = ",".join(f"{v:.0f}" for v in e.get("focus_xy") or ())
    return f"{e['kind']}:{e['setup']}:{e['z_start']}-{e['z_stop']}@{e.get('peak_z')}:{spot}"


def reference_for(rep: dict, e: dict, margin: int = 20) -> dict | None:
    """`preview.matched_reference` for blur event `e` of prepared report `rep`, once per event (the pictures reuse
    it, from ``rep["references"]``); None without a worst spot."""
    if not e.get("focus_xy"):
        return None
    s = e["setup"]
    m, sc = rep["metrics"][s], rep["scores"][s]
    fine = m.get("patch_hf", m.get("hf_ratio"))
    if fine is None:
        return None
    window = rep["result"]["detect_config"]["long_window"]
    return matched_reference(rep["ds"], e, rep["result"]["level"], fine, sc["valid"], int(m["z"][0]), margin,
                             window, cache=rep.setdefault("references", {}))  # fmt: skip


def pick_events(issues: list[dict], events: list[dict], cfg: EvidenceConfig) -> list[int]:
    """Which events to check, within the budget: every problem's worst-looking event first, in the problems' ranked
    order, then up to `events_per_issue` for problems across several tiles, up to `max_events` in all; plus every
    frame problem's events, up to `max_frames`. So a report's budget reaches as many problems as it can, the worst
    first, before it deepens any."""
    frames: list[int] = []
    rounds: list[list[int]] = [[], []]
    for iss in issues:
        if iss["kind"] in ("unrelated_frame", "duplicate_frame", "dropped_frame"):
            frames += iss["events"]
        if iss["kind"] not in ("blur", "z_step", "jitter"):
            continue
        order = sorted(iss["events"], key=lambda i: -(events[i].get("effect") or 0))
        rounds[0].append(order[0])
        if len(iss.get("tiles") or []) > 1:
            rounds[1] += order[1 : cfg.events_per_issue]
    picked = list(dict.fromkeys(rounds[0] + rounds[1]))[: cfg.max_events]
    return picked + frames[: cfg.max_frames]


def gather(
    out: Path, rep: dict, issues: list[dict], cfg: EvidenceConfig | None = None, log: Callable[[str], None] = print
) -> int:
    """Run the tests for the worst events of each issue (cached in `out`/EVIDENCE) and set ``evidence.verdict`` and
    ``evidence.verdict_text`` on them. Returns the number of events with a verdict."""
    cfg = cfg or EvidenceConfig()
    events, ds, offsets = rep["result"]["events"], rep["ds"], rep["offsets"]
    level = rep["result"]["level"]
    path = out / EVIDENCE
    cache = json.loads(path.read_text()) if path.exists() else {}
    config = json.loads(json.dumps(asdict(cfg)))  # as read back (tuples become lists)
    if cache.get("config") != config:
        cache = {"config": config, "events": {}}
    picked = pick_events(issues, events, cfg)
    new = 0
    for i in picked:
        e = events[i]
        k = _key(e)
        if k not in cache["events"]:
            checks = {}
            try:
                # z-steps with the per-patch field fraction need no reads; the overlaps are the fallback.
                if e["kind"] == "blur" or (e["kind"] == "z_step" and e["detail"].get("field_frac") is None):
                    checks["overlap"] = overlap_test(ds, e, offsets, level, cfg)
                if e["kind"] == "unrelated_frame":
                    checks["mirror"] = mirror_test(ds, e, level, cfg)
                if e["kind"] == "blur":
                    checks["edges"] = edge_test(ds, e, cfg, reference_for(rep, e, cfg.reference_margin))
            except (OSError, ValueError, IndexError) as err:  # unreadable data: no evidence, not a failed report
                checks["error"] = str(err)
            cache["events"][k] = checks
            new += 1
        checks = cache["events"][k]
        v = verdict(e, checks, cfg)
        e["evidence"]["checks"] = checks
        if v:
            e["evidence"]["verdict"], e["evidence"]["verdict_text"] = v
    if new:
        write_text_atomic(path, json.dumps(cache, indent=1))
        log(f"cause-checked {new} flagged range(s): overlaps, edges, mirroring ({len(picked) - new} cached)")
    return sum("verdict" in events[i]["evidence"] for i in picked)
