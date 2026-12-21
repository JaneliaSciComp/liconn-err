"""Slow and repeating problems that no single slice shows, from an analysis's saved metrics (`liconn-err trends`).

The flagged ranges of `detect` compare a slice with its stack's normal, so they miss three things:

- **A repeating pattern** (`lines`): a measure that goes up and down every few slices by too little for any slice to
  stand out. It shows as a narrow line in the measure's spectrum along depth; the same line in most stacks is the
  instrument (a lamp, a pump, the stage's steps), not the tissue.
- **Stacks sliding past each other** (`seam_drift`): the offset at which two neighbouring stacks' overlap lines up,
  changing steadily with depth. A seam is flagged where the offset is large; this says that it grows, and how fast.
- **Slices unlike both their neighbours that no rule flagged** (`spikes`): any saved measure, also the ones no rule
  reads, above both the slice before and the slice after, or below both, by far more than usual. Tissue changes smoothly from slice to slice
  (a bright cell passing through a stack raises the brightness over tens of slices), an acquisition fault does not.

Nothing here reads images. Each has a causal form, for use during acquisition: the spectrum of the last `segment`
slices, the line fitted to the overlap samples so far, and a slice judged once the next one has arrived.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import detect
from .detect import DetectConfig

LINE_COLUMNS = ("mean", "shift_y", "shift_x", "dz_um", "ncc1_mid", "patch_hf")
"""Measures whose spectrum along depth is searched for a line."""

PAIR_PREFIXES = ("ncc", "shift", "dz", "pc_", "local", "moving", "dec")
"""Columns measured between a slice and the one before it: judged only where both are mostly tissue."""


@dataclass(frozen=True)
class TrendConfig:
    segment: int = 512
    """Slices per spectrum (half-overlapping segments of the stack's longest run of usable slices are averaged): the
    frequency resolution is 1 / segment cycles per slice."""
    detrend: int = 61
    """The series minus its rolling median over this many slices: the tissue's slow changes are not a line."""
    min_period: float = 2.2
    max_period: float = 16.0
    """Lines are looked for between these periods, slices: under two slices there is nothing to see, and towards the
    detrending window the spectrum falls away steeply (what the rolling median took out), which reads as a line at
    its edge: noise alone gave "lines" of 9 to 18 times their surroundings at 55 to 60 slices."""
    background: tuple[int, int] = (4, 20)
    """A line is judged against the median power of the bins this far (from, to) on both sides of it."""
    line_min_ratio: float = 6.0
    """A line: its power at least this many times that local background. Noise alone stays under 4 in a stack."""
    line_min_share: float = 0.5
    """A line is the instrument's when at least this share of the stacks have it at the same frequency."""
    drift_min_samples: int = 8
    """Stacks sliding: a pair needs at least this many matching overlap samples for a line to be fitted."""
    drift_min_match: float = 0.4
    """...a sample matching when its best correlation reaches this (as `DetectConfig.seam_min_match`)."""
    drift_min_um: float = 1.5
    """...and the offset has to change by this much over the depth sampled (as `DetectConfig.seam_min_um`)."""
    spike_threshold: float = 10.0
    """A spike: a slice above (or below) both its neighbours by this many times the typical such difference."""
    spike_window: int = 31
    """...where typical is the largest of the stack's and those of the slices just before and just after it (the
    median over half this many slices on each side)."""
    spike_near: int = 5
    """...and no flagged range within this many slices: those are explained already."""


def usable(m: dict[str, np.ndarray], cfg: DetectConfig, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(slices mostly tissue, slices where the pair with the slice before is): `detect.scores`' own masks for a
    slice's measures and for those between two slices (`DetectConfig.min_usable_cov`)."""
    cov = np.asarray(m.get("tissue_cov", np.full(valid.size, np.nan)), dtype=float)
    enough = ~(np.isfinite(cov) & (cov < cfg.min_usable_cov))
    pair = valid & enough
    pair[1:] &= enough[:-1]
    return valid & enough, pair


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """[start, stop) of the longest run of True; (0, 0) without one."""
    runs = detect.runs(np.asarray(mask, dtype=bool))
    if not runs:
        return 0, 0
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return a, b + 1


def spectrum(x: np.ndarray, segment: int) -> tuple[np.ndarray, np.ndarray]:
    """(power, frequency in cycles per slice) of `x`, averaged over half-overlapping Hann-windowed segments."""
    x = np.asarray(x, dtype=float)
    win = np.hanning(segment)
    segs = [x[i : i + segment] for i in range(0, x.size - segment + 1, segment // 2)]
    power = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], axis=0)
    return power, np.fft.rfftfreq(segment)


def strongest_line(x: np.ndarray, cfg: TrendConfig | None = None) -> dict | None:
    """The strongest narrow line in the spectrum of `x` along depth: its frequency (cycles per slice), period (slices),
    `ratio` (its power over the median power of the bins around it) and `amplitude` (of the fitted sine, in the
    units of `x`). None when `x` is shorter than three segments (too few spectra to average: noise alone then reaches 6) or empty."""
    cfg = cfg or TrendConfig()
    x = np.asarray(x, dtype=float)
    if x.size < 3 * cfg.segment or not np.isfinite(x).any():
        return None
    x = detect.fill_nan(x)
    x = x - detect.rolling_median(x, cfg.detrend)
    power, freq = spectrum(x, cfg.segment)
    lo, hi = cfg.background
    best = None
    for k in np.flatnonzero((freq >= 1 / cfg.max_period) & (freq <= 1 / cfg.min_period)):
        below, above = power[max(1, k - hi) : max(1, k - lo + 1)], power[k + lo : k + hi + 1]
        around = np.r_[below, above]
        if min(below.size, above.size) < (hi - lo) // 2 or not np.median(around) > 0:  # judged against both sides
            continue
        ratio = float(power[k] / np.median(around))
        if best is None or ratio > best[0]:
            best = (ratio, k)
    if best is None:
        return None
    ratio, k = best
    # The frequency to better than a bin, and the sine's size, from the whole series.
    t = np.arange(x.size)
    fine = np.linspace(freq[k] - 1 / cfg.segment, freq[k] + 1 / cfg.segment, 201)
    amp = np.array([2 * abs(np.mean(x * np.exp(-2j * np.pi * f * t))) for f in fine])
    f = float(fine[int(amp.argmax())])
    return {"freq": round(f, 5), "period": round(1 / f, 3), "ratio": round(ratio, 2), "amplitude": float(amp.max())}


def stack_lines(
    m: dict[str, np.ndarray], pair: np.ndarray, cfg: TrendConfig | None = None, px_um: float = 1.0
) -> dict[str, dict]:
    """Each of LINE_COLUMNS' strongest line (`strongest_line`) over the stack's longest run of usable slices, with
    `rel`, the sine's size as a share of the measure's median there (a shift's is in um)."""
    cfg = cfg or TrendConfig()
    a, b = longest_run(pair)
    out = {}
    for col in LINE_COLUMNS:
        if col not in m:
            continue
        x = np.asarray(m[col][a:b], dtype=float)
        line = strongest_line(x, cfg)
        if line is None:
            continue
        if col.startswith("shift"):
            line["um"] = round(line["amplitude"] * px_um, 5)
        else:
            mid = abs(float(np.nanmedian(x)))
            line["rel"] = round(line["amplitude"] / mid, 6) if mid > 0 else None
        out[col] = line
    return out


def shared_lines(per_stack: dict[int, dict[str, dict]], cfg: TrendConfig | None = None) -> list[dict]:
    """Lines that at least `line_min_share` of the stacks have at the same frequency (within one bin), per measure:
    the instrument's, as the tissue differs from stack to stack. Sorted by how far they stand out."""
    cfg = cfg or TrendConfig()
    out = []
    for col in LINE_COLUMNS:
        lines = [(s, v[col]) for s, v in per_stack.items() if col in v]
        strong = [(s, ln) for s, ln in lines if ln["ratio"] >= cfg.line_min_ratio]
        if not strong:
            continue
        bins = Counter(round(ln["freq"] * cfg.segment) for _, ln in strong)
        k = max(bins, key=lambda b: bins[b - 1] + bins[b] + bins[b + 1])
        same = [(s, ln) for s, ln in strong if abs(round(ln["freq"] * cfg.segment) - k) <= 1]
        if len(same) < cfg.line_min_share * len(lines):
            continue
        size = "um" if col.startswith("shift") else "rel"
        sizes = [ln[size] for _, ln in same if ln.get(size) is not None]
        f = float(np.median([ln["freq"] for _, ln in same]))
        out.append({
            "column": col, "freq": round(f, 5), "period": round(1 / f, 3), "stacks": len(same), "of": len(lines),
            "ratio": round(float(np.median([ln["ratio"] for _, ln in same])), 2),
            size: float(np.median(sizes)) if sizes else None,
        })  # fmt: skip
    return sorted(out, key=lambda r: -r["ratio"])


def _slope(z: np.ndarray, v: np.ndarray) -> float:
    """Theil-Sen: the median slope between every two samples, which a few bad samples do not move."""
    i, j = np.triu_indices(z.size, 1)
    return float(np.median((v[j] - v[i]) / (z[j] - z[i])))


def seam_drift(samples: list[list[float]], columns: list[str], cfg: TrendConfig | None = None) -> dict | None:
    """How a pair of stacks' overlap offset changes with depth, from its `seams.json` samples: a line fitted (Theil-Sen)
    to the sideways offsets of the matching samples that are not at the search's limit. `dy_um`, `dx_um` and
    `total_um` are the change over the `slices` sampled, `per_1000` the same per 1000 slices, and `scatter_um` the
    samples' typical distance from the line (a steady slide is a straight line). None with too few samples."""
    cfg = cfg or TrendConfig()
    s = np.asarray(samples, dtype=float)
    if s.ndim != 2 or s.shape[0] == 0:
        return None
    c = {name: i for i, name in enumerate(columns)}
    ok = (s[:, c["r_best"]] >= cfg.drift_min_match) & (s[:, c["at_limit"]] == 0)
    if ok.sum() < cfg.drift_min_samples:
        return None
    z, dy, dx = s[ok, c["za"]], s[ok, c["dy_um"]], s[ok, c["dx_um"]]
    span = float(z.max() - z.min())
    if span <= 0:
        return None
    ky, kx = _slope(z, dy), _slope(z, dx)
    rest = np.r_[dy - ky * z - np.median(dy - ky * z), dx - kx * z - np.median(dx - kx * z)]
    total = float(np.hypot(ky, kx) * span)
    return {
        "samples": int(ok.sum()), "slices": int(span), "dy_um": round(ky * span, 3), "dx_um": round(kx * span, 3),
        "total_um": round(total, 3), "per_1000": round(total / span * 1000, 3),
        "scatter_um": round(1.4826 * float(np.median(np.abs(rest))), 3),
    }  # fmt: skip


def spikes(
    m: dict[str, np.ndarray],
    valid: np.ndarray,
    pair: np.ndarray,
    flagged: np.ndarray | None = None,
    cfg: TrendConfig | None = None,
) -> list[dict]:
    """Slices above both their neighbours, or below both, by far more than usual in any saved measure, where no
    flagged range is near: per
    slice, the measures that stand out with `score` (the difference over its typical size, in the stack or around the
    slice, whichever is larger) and `rel` (the difference as a share of the neighbours' mean). A slice is judged when the next has arrived."""
    cfg = cfg or TrendConfig()
    n = valid.size
    flagged = np.zeros(n, dtype=bool) if flagged is None else flagged
    z = np.asarray(m["z"]).astype(int)
    found: dict[int, list[dict]] = {}
    for col, x in m.items():
        x = np.asarray(x, dtype=float)
        if col == "z" or x.shape != (n,):
            continue
        mask = pair if col.startswith(PAIR_PREFIXES) else valid
        ok = mask.copy()
        ok[1:] &= mask[:-1]
        ok[:-1] &= mask[1:]
        ok[[0, -1]] = False
        # Above both neighbours or below both, by the smaller of the two differences: a step between two slices (the
        # edge of a bright object, the tissue's surface) differs from one neighbour only, and is not a spike.
        before, after = x[1:-1] - x[:-2], x[1:-1] - x[2:]
        d = np.full(n, np.nan)
        with np.errstate(invalid="ignore"):
            d[1:-1] = np.where(before * after > 0, np.sign(before) * np.fmin(np.abs(before), np.abs(after)), 0.0)
            d[1:-1][~np.isfinite(before * after)] = np.nan
        usual = d[ok & np.isfinite(d) & (d != 0)]
        if usual.size < 200:
            continue
        sigma = 1.4826 * float(np.median(np.abs(usual - np.median(usual))))
        if not sigma > 0:
            continue
        # Where a bright object passes through, every slice differs from its neighbours by more than the stack's usual
        # (Fly-B stack 308: its outline changes from slice to slice over 80 slices): there the usual is the local one.
        # At the object's first and last slices half of a window around the slice is quiet: the busier side counts.
        half = cfg.spike_window // 2
        side = 1.4826 * detect.rolling_median(np.where(ok & (d != 0), np.abs(d), np.nan), half)
        k = half // 2 + 1
        near = np.fmax(np.r_[side[k:], np.full(k, np.nan)], np.r_[np.full(k, np.nan), side[:-k]])
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.abs(d) / np.fmax(sigma, near)
            rel = d / np.abs(0.5 * (np.r_[np.nan, x[:-1]] + np.r_[x[1:], np.nan]))
        for i in np.flatnonzero(ok & (score > cfg.spike_threshold) & ~flagged):
            found.setdefault(int(i), []).append({
                "column": col, "score": round(float(score[i]), 1), "rel": round(float(rel[i]), 4) if np.isfinite(rel[i]) else None,
            })  # fmt: skip
    return [
        {"z": int(z[i]), "measures": sorted(v, key=lambda r: -r["score"])}
        for i, v in sorted(found.items())
    ]  # fmt: skip


def trends(out: str | Path, cfg: TrendConfig | None = None) -> dict:
    """Every trend of the analysis in `out` (needs `events.json`, so run `report` first): the instrument's lines
    (`lines`), each stack's own (`stack_lines`), the pairs of stacks that slide past each other (`drift`, when
    `seams.json` is there) and the slices no rule flagged (`spikes`)."""
    from . import qc
    from .run import metrics_path

    out = Path(out)
    cfg = cfg or TrendConfig()
    saved = json.loads((out / "events.json").read_text())
    names = {f.name for f in dataclasses.fields(DetectConfig)}
    dcfg = DetectConfig(**{k: v for k, v in saved.get("detect_config", {}).items() if k in names})
    setups = [s for s in json.loads((out / "run.json").read_text())["setups"] if metrics_path(out, s).exists()]
    floor = qc.dataset_floor(out, setups)
    per_stack, unexplained = {}, []
    for s in setups:
        m = qc.tile_metrics(out, s, floor)
        px = qc._pixel_um(out, s)
        valid = detect.scores(m, dcfg, px)["valid"]
        _, pair = usable(m, dcfg, valid)
        z = np.asarray(m["z"]).astype(int)
        flagged = np.zeros(z.size, dtype=bool)
        for e in saved["events"]:
            if e.get("setup") == s and e["kind"] != "seam":
                flagged |= (z >= e["z_start"] - cfg.spike_near) & (z <= e["z_stop"] + cfg.spike_near)
        per_stack[s] = stack_lines(m, pair, cfg, px)
        unexplained += [{"setup": s, **r} for r in spikes(m, valid, pair, flagged, cfg)]
    result = {
        "config": dataclasses.asdict(cfg),
        "lines": shared_lines(per_stack, cfg),
        "stack_lines": {str(s): v for s, v in per_stack.items()},
        "spikes": unexplained,
    }
    seams = out / "seams.json"
    if seams.exists():
        d = json.loads(seams.read_text())
        seam_pairs = {tuple(e["detail"]["pair"]) for e in saved["events"] if e["kind"] == "seam"}
        drift = []
        for p in d["pairs"]:
            fit = seam_drift(p["samples"], d["columns"], cfg)
            if fit is not None:
                drift.append({"pair": [p["a"], p["b"]], **fit, "seam_flagged": (p["a"], p["b"]) in seam_pairs})
        result["drift"] = sorted(drift, key=lambda r: -r["total_um"])
    return result


def summary(t: dict) -> list[str]:
    """What `trends` found, a line each."""
    cfg = TrendConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in t["config"].items()})
    lines = []
    for ln in t["lines"]:
        size = f"{ln['um']:.4f} um" if "um" in ln else f"{100 * (ln['rel'] or 0):.3f}% of its usual value"
        lines.append(
            f"repeats: {ln['column']} every {ln['period']:.2f} slices in {ln['stacks']} of {ln['of']} stacks "
            f"({ln['ratio']:.0f}x the spectrum around it, {size})"
        )
    if not t["lines"]:
        lines.append("repeats: no line shared by the stacks")
    if "drift" in t:
        d = t["drift"]
        sliding = [r for r in d if r["total_um"] >= cfg.drift_min_um]
        new = [r for r in sliding if not r["seam_flagged"]]
        lines.append(
            f"sliding: {len(sliding)} of {len(d)} pairs of stacks slide {cfg.drift_min_um:g} um or more past each other "
            f"over their depth ({len(new)} of them not flagged as seams)"
            + (f"; the most {d[0]['total_um']:.1f} um (stacks {d[0]['pair'][0]} and {d[0]['pair'][1]})" if d else "")
        )
    else:
        lines.append("sliding: no seams.json (run `liconn-err seams`)")
    several = [r for r in t["spikes"] if len(r["measures"]) >= 3]
    lines.append(
        f"no rule: {len(t['spikes'])} slices unlike both neighbours and not flagged, {len(several)} in 3+ measures"
    )
    return lines


def write_trends(out: str | Path, cfg: TrendConfig | None = None, path: str | Path | None = None) -> tuple[Path, dict]:
    """`trends` written to `path` (default `out`/trends.json); returns the file and what it holds."""
    path = Path(path) if path is not None else Path(out) / "trends.json"
    result = trends(out, cfg)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)
    return path, result
