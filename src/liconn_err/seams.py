"""Seams between stacks: neighbouring stacks image the same tissue where they overlap, so through the registration
their overlaps should line up. For each pair, every `every` slices of the depth they share, one stack's overlap
strip is compared with the other's view of the same place, resampled through both registrations, over sideways
shifts of up to `max_shift_um` and depth offsets of up to `max_dz` slices (normalised cross-correlation of fine
detail). Where it lines up only after a shift or depth offset, or not at all, the two stacks meet at a seam: the
report flags it as kind "seam" (`seam_events`). `measure` reads the images and writes `seams.json`."""

from __future__ import annotations

import json
import multiprocessing as mp
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from .attribution import xy_text
from .dataset import Dataset
from .detect import FRAME_KINDS, DetectConfig, Event, runs
from .run import available_cpus

SEAMS = "seams.json"
COLUMNS = ("za", "zb", "tissue_a", "tissue_b", "r_registered", "r_best", "dy_um", "dx_um", "dz", "at_limit")
"""One sample of a pair: stack a's slice and the slice of b the registration puts there; the share of each strip that
is tissue; the match as registered and at its best; the best shift of b's view in a's frame (um) and depth offset
(b's slices, + deeper); whether the best is at the edge of the search (the true offset may be larger)."""


@dataclass(frozen=True)
class SeamConfig:
    every: int = 100
    """Slices between samples of a pair's shared depth."""
    max_shift_um: float = 10.0
    """Sideways search each way."""
    max_dz: int = 6
    """Depth search each way, in slices."""
    detail_um: float = 2.5
    """Fine detail: the image minus its Gaussian blur of this sigma (as the cause check's edge measure)."""
    min_strip_um: float = 30.0
    """Overlaps narrower than this, once room is left for the search, are skipped."""
    min_length_um: float = 100.0
    """Overlaps shorter than this along the stack edge are skipped: stacks touching only at a corner share a small,
    noisy square, and their edge-sharing neighbours show the same."""
    block: int = 8
    """Tissue share: blocks of this many pixels whose mean reaches the dataset's tissue floor."""


# ---- Geometry -------------------------------------------------------------------------------------------------


def level_matrix(ds: Dataset, setup: int, level: int) -> np.ndarray:
    """4 x 4 affine from a stack's pixel (x, y, z, 1) at `level` to its level-0 voxel (pixel centres)."""
    fz, fy, fx = ds.downsampling(setup, level)
    return np.array([[fx, 0, 0, (fx - 1) / 2], [0, fy, 0, (fy - 1) / 2], [0, 0, fz, (fz - 1) / 2], [0, 0, 0, 1.0]])


def pair_map(ds: Dataset, a: int, b: int, level: int) -> np.ndarray:
    """4 x 4 affine from stack a's pixels at `level` (x, y, z, 1) to stack b's, through both registrations."""
    to_world = ds.tiles[a].affine @ level_matrix(ds, a, level)
    return np.linalg.inv(ds.tiles[b].affine @ level_matrix(ds, b, level)) @ to_world


def overlap(q: np.ndarray, shape_a: tuple, shape_b: tuple, margin: int, max_dz: int) -> dict | None:
    """Where stacks a and b overlap, in a's pixels: the slices of a whose place in b lies inside b with `max_dz` to
    spare, and the rectangle (y0, y1, x0, x1) inside both at the first and last of them (a registration coupling z
    to x or y moves it with depth), inset by `margin` px for the search. None if it is empty."""
    (nza, nya, nxa), (nzb, nyb, nxb) = shape_a, shape_b
    c = np.array([nxa / 2, nya / 2])
    # b's slice at a's centre is linear in a's slice: zb = k * za + c0.
    k, c0 = q[2, 2], q[2, 0] * c[0] + q[2, 1] * c[1] + q[2, 3]
    lo, hi = (max_dz + 1 - c0) / k, (nzb - max_dz - 2 - c0) / k
    z0, z1 = max(0, int(np.ceil(min(lo, hi)))), min(nza - 1, int(np.floor(max(lo, hi))))
    if z1 < z0:
        return None
    qi = np.linalg.inv(q)
    y0, y1, x0, x1 = 0.0, nya - 1.0, 0.0, nxa - 1.0
    for za in (z0, z1):
        zb = k * za + c0
        corners = {(i, j): (qi @ [i * (nxb - 1), j * (nyb - 1), zb, 1])[:2] for i in (0, 1) for j in (0, 1)}
        x0 = max(x0, corners[0, 0][0], corners[0, 1][0])
        x1 = min(x1, corners[1, 0][0], corners[1, 1][0])
        y0 = max(y0, corners[0, 0][1], corners[1, 0][1])
        y1 = min(y1, corners[0, 1][1], corners[1, 1][1])
    rect = (
        int(np.ceil(y0 + margin)),
        int(np.floor(y1 - margin)) + 1,
        int(np.ceil(x0 + margin)),
        int(np.floor(x1 - margin)) + 1,
    )
    if rect[1] <= rect[0] or rect[3] <= rect[2]:
        return None
    return {"rect": rect, "z": (z0, z1)}


# ---- Matching -------------------------------------------------------------------------------------------------


def _window_sums(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every h x w window of `x` (one per top-left corner)."""
    c = np.pad(np.asarray(x, np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def ncc_maps(a: np.ndarray, views: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of strip `a` (h, w) with every h x w window of each of `views` ((n, h + 2m,
    w + 2m): the other stack's view of the same place, m px wider each way, at n depths): (n, 2m + 1, 2m + 1), the
    centre being the registered position."""
    h, w = a.shape
    a0 = a - a.mean()
    norm_a = np.sqrt((a0 * a0).sum())
    out = []
    for v in views:
        s = fftconvolve(v, a0[::-1, ::-1], mode="valid")
        s1, s2 = _window_sums(v, h, w), _window_sums(v * v, h, w)
        var = np.maximum(s2 - s1 * s1 / (h * w), 1e-12)
        out.append(s / (norm_a * np.sqrt(var) + 1e-12))
    return np.array(out)


def best_alignment(maps: np.ndarray) -> tuple[float, float, float, float, int, bool]:
    """(r as registered, best r, dy, dx in px, depth index offset from the middle, at the search's limit) from
    `ncc_maps`; the shift is refined to sub-pixel with a parabola through the peak."""
    n, s, _ = maps.shape
    m, d = s // 2, n // 2
    k, i, j = np.unravel_index(int(np.nanargmax(maps)), maps.shape)
    peak = maps[k]

    def refine(lo: float, c: float, hi: float) -> float:
        den = lo - 2 * c + hi
        return 0.5 * (lo - hi) / den if den < 0 else 0.0

    dy = i - m + (refine(peak[i - 1, j], peak[i, j], peak[i + 1, j]) if 0 < i < s - 1 else 0.0)
    dx = j - m + (refine(peak[i, j - 1], peak[i, j], peak[i, j + 1]) if 0 < j < s - 1 else 0.0)
    limit = i in (0, s - 1) or j in (0, s - 1) or (d > 0 and k in (0, n - 1))
    return float(maps[d, m, m]), float(peak[i, j]), float(dy), float(dx), int(k - d), bool(limit)


def _tissue(img: np.ndarray, floor: float, block: int) -> float:
    h, w = (s // block * block for s in img.shape)
    if not h or not w:
        return 0.0
    means = img[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return float((means >= floor).mean())


def sample(arr_a, arr_b, q: np.ndarray, rect: tuple, za: int, m: int, cfg: SeamConfig, px_um: float, floor: float):
    """One row of COLUMNS: stack a's strip at slice `za` against b's view of it (search m px, cfg.max_dz slices)."""
    y0, y1, x0, x1 = rect
    a = np.asarray(arr_a[za, y0:y1, x0:x1].read().result(), np.float32)
    yy, xx = np.mgrid[y0 - m : y1 + m, x0 - m : x1 + m].astype(np.float64)
    bx = q[0, 0] * xx + q[0, 1] * yy + q[0, 2] * za + q[0, 3]
    by = q[1, 0] * xx + q[1, 1] * yy + q[1, 2] * za + q[1, 3]
    bz = q[2, 0] * xx + q[2, 1] * yy + q[2, 2] * za + q[2, 3]
    d = cfg.max_dz
    nz, ny, nx = arr_b.shape
    lo = [max(0, int(np.floor(v.min())) - pad) for v, pad in ((bz, d + 1), (by, 1), (bx, 1))]
    hi = [min(n, int(np.ceil(v.max())) + pad + 1) for v, n, pad in ((bz, nz, d + 1), (by, ny, 1), (bx, nx, 1))]
    block = np.asarray(arr_b[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].read().result(), np.float32)
    views = np.stack([
        ndi.map_coordinates(block, [bz - lo[0] + k, by - lo[1], bx - lo[2]], order=1, mode="nearest")
        for k in range(-d, d + 1)
    ])  # fmt: skip
    h, w = a.shape
    registered = views[d, m : m + h, m : m + w]
    sigma = cfg.detail_um / px_um
    fine = lambda x: x - ndi.gaussian_filter(x, sigma)  # noqa: E731
    maps = ncc_maps(fine(a), np.stack([fine(v) for v in views]))
    r_reg, r_best, dy, dx, dz, limit = best_alignment(maps)
    return [
        int(za), int(round(float(bz.mean()))), round(_tissue(a, floor, cfg.block), 3),
        round(_tissue(registered, floor, cfg.block), 3), round(r_reg, 3), round(r_best, 3),
        round(dy * px_um, 2), round(dx * px_um, 2), dz, int(limit),
    ]  # fmt: skip


# ---- Measuring a dataset ----------------------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _dataset(xml: str) -> Dataset:
    return Dataset.from_xml(xml)


def _pair_worker(xml: str, a: int, b: int, level: int, cfg: SeamConfig, floor: float, threads: int) -> dict:
    ds = _dataset(xml)
    arr_a, arr_b = ds.open(a, level), ds.open(b, level)
    px_um = ds.pixel_size_um(a, level)[0]
    m = max(1, int(round(cfg.max_shift_um / px_um)))
    q = pair_map(ds, a, b, level)
    found = overlap(q, arr_a.shape, arr_b.shape, m + 2, cfg.max_dz)
    out = {"a": a, "b": b, "rect": None, "samples": []}
    if found is None:
        return out
    sides = sorted((found["rect"][1] - found["rect"][0], found["rect"][3] - found["rect"][2]))
    if sides[0] * px_um < cfg.min_strip_um or sides[1] * px_um < cfg.min_length_um:
        return out
    out["rect"] = list(found["rect"])
    z0, z1 = found["z"]
    with sfft.set_workers(threads):
        for za in range(z0 + cfg.every // 2, z1 + 1, cfg.every):
            out["samples"].append(sample(arr_a, arr_b, q, found["rect"], za, m, cfg, px_um, floor))
    return out


def neighbour_pairs(ds: Dataset, setups: list[int]) -> list[tuple[int, int]]:
    """Each pair of overlapping stacks once, (lower id, higher id)."""
    have = set(setups)
    return sorted({(min(a, b), max(a, b)) for a in setups for b in ds.neighbors(a) if b in have})


def measure(
    out: str | Path,
    cfg: SeamConfig | None = None,
    workers: int = 4,
    threads: int | None = None,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Sample every pair of neighbouring stacks of the analysis in `out` and write `out`/seams.json. Pairs already
    measured with the same settings are kept unless `overwrite`."""
    from .qc import dataset_floor  # qc imports report-level modules; keep this module light to import

    out = Path(out)
    cfg = cfg or SeamConfig()
    run = json.loads((out / "run.json").read_text())
    ds = Dataset.from_xml(run["xml"])
    level, setups = run["run"]["level"], run["setups"]
    floor = dataset_floor(out, setups) or 0.0
    key = {"xml": run["xml"], "level": level, "config": asdict(cfg), "floor": floor}
    path = out / SEAMS
    old = json.loads(path.read_text()) if path.exists() and not overwrite else {}
    done = {(p["a"], p["b"]): p for p in old.get("pairs", [])} if {k: old.get(k) for k in key} == key else {}
    pairs = neighbour_pairs(ds, setups)
    todo = [p for p in pairs if p not in done]
    threads = threads or max(1, available_cpus() // max(1, workers))
    result = {**key, "columns": list(COLUMNS), "pairs": [done[p] for p in pairs if p in done]}

    def save() -> None:
        tmp = path.with_name(f".{SEAMS}.tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)

    if todo:
        log(f"seams: {len(todo)} pair(s) of neighbouring stacks to sample ({len(pairs) - len(todo)} kept)")
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futs = [pool.submit(_pair_worker, run["xml"], a, b, level, cfg, floor, threads) for a, b in todo]
            for n, fut in enumerate(as_completed(futs), start=1):
                result["pairs"].append(fut.result())
                if n % 25 == 0 or n == len(futs):
                    save()
                    log(f"[{n}/{len(futs)}] pairs sampled")
    result["pairs"].sort(key=lambda p: (p["a"], p["b"]))
    save()
    return result


def load(out: str | Path) -> dict | None:
    path = Path(out) / SEAMS
    return json.loads(path.read_text()) if path.exists() else None


# ---- Seams as flagged ranges ----------------------------------------------------------------------------------


def _usable(s: dict, z: np.ndarray, slice_: int) -> bool:
    """A slice the comparison can trust: tissue, not blurry, not a bad slice (blur alone lowers the match)."""
    i = int(np.searchsorted(z, slice_))
    if i >= z.size or z[i] != slice_:
        return False
    bad = ("is_blur", *(f"is_{k}" for k in FRAME_KINDS))
    return bool(s["valid"][i]) and not any(bool(s[k][i]) for k in bad if k in s)


def misfit_um(row: dict, z_um: float, max_shift_um: float, cfg: DetectConfig) -> float:
    """How far a sample is from lining up, in um: the sideways offset or the depth offset, whichever is larger; the
    search's limit when nothing matches (the true offset is at least that)."""
    if row["r_best"] < cfg.seam_min_match or row["at_limit"]:
        return max_shift_um
    return max(float(np.hypot(row["dy_um"], row["dx_um"])), abs(row["dz"]) * z_um)


def is_off(row: dict, z_um: float, cfg: DetectConfig) -> bool:
    """A sample where the two stacks do not line up: nothing matches within the search, or the best match needs a
    sideways or depth offset of at least the minimum and is clearly better than the registered position."""
    if row["r_best"] < cfg.seam_min_match or row["at_limit"]:
        return True
    big = np.hypot(row["dy_um"], row["dx_um"]) >= cfg.seam_min_um or abs(row["dz"]) >= cfg.seam_min_dz
    return bool(big and row["r_best"] - row["r_registered"] >= cfg.seam_min_gain)


def usable_rows(seams: dict, p: dict, scores: dict, metrics_z: dict, min_tissue: float = 0.5) -> list[dict]:
    """A pair's samples as dicts, keeping those where both strips are mostly tissue and both slices are usable."""
    a, b = p["a"], p["b"]
    rows = [dict(zip(seams["columns"], r, strict=True)) for r in p["samples"]]
    return [r for r in rows if min(r["tissue_a"], r["tissue_b"]) >= min_tissue
            and _usable(scores[a], metrics_z[a], r["za"]) and _usable(scores[b], metrics_z[b], r["zb"])]  # fmt: skip


def smoothed(rows: list[dict], window: int) -> list[dict]:
    """Each sample with its offsets and matches replaced by their medians over `window` consecutive samples around
    it (fewer at the ends): a steady offset stays, one sample's noise goes."""
    h = max(0, window // 2)
    out = []
    for i, r in enumerate(rows):
        win = rows[max(0, i - h) : i + h + 1]
        med = {k: float(np.median([w[k] for w in win])) for k in ("dy_um", "dx_um", "dz", "r_registered", "r_best")}
        out.append({**r, **med, "at_limit": 2 * sum(w["at_limit"] for w in win) > len(win)})
    return out


def summary(seams: dict, scores: dict, metrics_z: dict, z_um: float, cfg: DetectConfig | None = None) -> dict:
    """How well a dataset's overlaps line up: pairs sampled, usable samples, and the share of them that line up
    (judged as `seam_events` does, on running medians)."""
    cfg = cfg or DetectConfig()
    rows = [r for p in seams["pairs"] if p["samples"] and p["a"] in scores and p["b"] in scores
            for r in smoothed(usable_rows(seams, p, scores, metrics_z), cfg.seam_window)]  # fmt: skip
    ok = sum(not is_off(r, z_um, cfg) for r in rows)
    return {
        "pairs": sum(1 for p in seams["pairs"] if p["samples"]), "samples": len(rows),
        "lined_up": round(ok / len(rows), 3) if rows else None, "every": seams["config"]["every"],
    }  # fmt: skip


def seam_events(
    seams: dict,
    scores: dict[int, dict[str, np.ndarray]],
    metrics_z: dict[int, np.ndarray],
    z_um: float,
    cfg: DetectConfig | None = None,
    min_tissue: float = 0.5,
) -> list[Event]:
    """Flagged ranges of kind "seam" from `seams.json`: per pair, runs of at least `seam_min_samples` consecutive
    usable samples (both strips mostly tissue, both slices usable) that do not line up, judged on running medians
    over `seam_window` samples, on the lower-numbered stack, from half a sampling step before the first to half
    after the last. The range's own numbers are medians over its samples."""
    cfg = cfg or DetectConfig()
    every, max_shift = seams["config"]["every"], seams["config"]["max_shift_um"]
    events = []
    for p in seams["pairs"]:
        a, b = p["a"], p["b"]
        if not p["samples"] or a not in scores or b not in scores:
            continue
        use = usable_rows(seams, p, scores, metrics_z, min_tissue)
        off = np.array([is_off(r, z_um, cfg) for r in smoothed(use, cfg.seam_window)], dtype=bool)
        za_all = metrics_z[a]
        for i0, i1 in runs(off, 0, cfg.seam_min_samples):
            run = use[i0 : i1 + 1]
            fits = [misfit_um(r, z_um, max_shift, cfg) for r in run]
            worst = run[int(np.argmax(fits))]
            matched = [r for r in run if r["r_best"] >= cfg.seam_min_match and not r["at_limit"]]
            med = lambda k, rs=matched: float(np.median([r[k] for r in rs])) if rs else None  # noqa: E731
            z_start = max(int(za_all[0]), run[0]["za"] - every // 2)
            z_stop = min(int(za_all[-1]), run[-1]["za"] + every - every // 2 - 1)
            detail = {
                "n_slices": z_stop - z_start + 1, "pair": [a, b], "neighbour": b, "samples": len(run), "every": every,
                "rect": p["rect"], "unmatched": len(matched) * 2 < len(run), "max_shift_um": max_shift,
                "offset_um": None if not matched else round(float(np.median([np.hypot(r["dy_um"], r["dx_um"]) for r in matched])), 2),
                "dy_um": med("dy_um"), "dx_um": med("dx_um"),
                "dz": None if not matched else int(round(med("dz"))),
                "r_registered": round(float(np.median([r["r_registered"] for r in run])), 3),
                "r_best": round(float(np.median([r["r_best"] for r in run])), 3),
                "misfit_um": round(float(np.median(fits)), 2), "worst_sample": worst,
            }  # fmt: skip
            events.append(Event("seam", a, z_start, z_stop, int(worst["za"]), round(max(fits), 2), detail))
    return events


# ---- Picture ------------------------------------------------------------------------------------------------------


SIDE_HALF_UM = 40.0
"""The cut across a seam reaches this far into each stack from the middle of their overlap; the view from above
shows twice this length of the overlap."""
SIDE_SLICES = 30
"""The cut across a seam shows up to this many slices above and below the worst sample."""
ZOOM = 2
"""Seam pictures are drawn this many times larger: offsets of a few pixels must show."""


def _sample_at(arr, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`arr` (z, y, x) at float coordinates (arrays of one shape), linearly interpolated, edges held."""
    lo, hi = [], []
    for v, n in zip((z, y, x), arr.shape, strict=True):
        a = int(np.clip(np.floor(v.min()) - 1, 0, n - 1))
        lo.append(a)
        hi.append(int(np.clip(np.ceil(v.max()) + 2, a + 1, n)))
    blk = np.asarray(arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].read().result(), np.float32)
    return ndi.map_coordinates(blk, [z - lo[0], y - lo[1], x - lo[2]], order=1, mode="nearest")


def seam_picture(ds: Dataset, e: dict, level: int, path: Path, cfg: SeamConfig | None = None) -> dict | None:
    """A seam at its worst sample, in two columns: as registered, and lined up (stack b moved by the measured offset;
    left out when nothing matched). Top: a cut straight down across the seam, depth downward at true scale, stack a
    left of the white ticks and b right, so a depth offset shows as a step and a sideways one as a break. Bottom: the
    overlap seen from above, a in magenta and b in green, grey where they agree and doubled where they don't. Each
    stack at its own contrast (stacks differ in brightness), drawn ZOOM times larger. Returns the column labels and
    width, as preview.event_picture, and `rows`: each row's name, its axes (`across` with `across_dir` +1 for
    increasing to the right and -1 to the left, `down` increasing downward) and where it starts (share of the
    picture's height), which the report draws over the picture as two arrows."""
    from .preview import GAP, GAP_VALUE, _to_uint8, window, write_png

    d = e["detail"]
    a, b = d["pair"]
    w = d["worst_sample"]
    y0, y1, x0, x1 = d["rect"]
    za = int(w["za"])
    px_um, z_um = ds.pixel_size_um(a, level)
    q = pair_map(ds, a, b, level)
    arr_a, arr_b = ds.open(a, level), ds.open(b, level)
    half = max(8, int(round(SIDE_HALF_UM / px_um)))
    cy, cx = (y0 + y1 - 1) / 2, (x0 + x1 - 1) / 2
    across_x = x1 - x0 < y1 - y0  # the overlap's short side runs across the seam
    # Which way b lies from the overlap, in a's frame: b's centre mapped back.
    zb = q[2] @ [cx, cy, za, 1]
    bc = np.linalg.inv(q) @ [arr_b.shape[2] / 2, arr_b.shape[1] / 2, zb, 1]
    sign = 1.0 if (bc[0] > cx if across_x else bc[1] > cy) else -1.0

    def b_at(z, y, x, dy, dx, dz):
        x, y = x + dx, y + dy
        return _sample_at(arr_b, q[2, 0] * x + q[2, 1] * y + q[2, 2] * z + q[2, 3] + dz,
                          q[1, 0] * x + q[1, 1] * y + q[1, 2] * z + q[1, 3], q[0, 0] * x + q[0, 1] * y + q[0, 2] * z + q[0, 3])  # fmt: skip

    # Cut across: columns run from inside a, through the middle of the overlap, into b; rows are slices, kept inside
    # both stacks.
    u = np.arange(-half, half, dtype=np.float64)
    nb_lo, nb_hi = -(zb - za), arr_b.shape[0] - 1 - (zb - za)  # b's slices in a's numbering
    z0 = int(max(0, za - SIDE_SLICES, np.ceil(nb_lo) + abs(w["dz"])))
    z1 = int(min(arr_a.shape[0] - 1, za + SIDE_SLICES, np.floor(nb_hi) - abs(w["dz"])))
    zg, ug = np.meshgrid(np.arange(z0, z1 + 1, dtype=np.float64), u, indexing="ij")
    line = [
        (cx + sign * ug if across_x else np.full_like(ug, cx + k), np.full_like(ug, cy + k) if across_x else cy + sign * ug)
        for k in (-1.0, 0.0, 1.0)  # three neighbouring lines along the seam, averaged
    ]  # fmt: skip
    cut_a = np.mean([_sample_at(arr_a, zg, y, x) for x, y in line], axis=0)

    def cut_b(dy: float, dx: float, dz: float) -> np.ndarray:
        return np.mean([b_at(zg, y, x, dy, dx, dz) for x, y in line], axis=0)

    # From above: the overlap's middle 2 * half px along the seam, at the worst slice; along the seam left to right.
    if across_x:
        ys, xs = np.arange(max(y0, int(cy) - half), min(y1, int(cy) + half)), np.arange(x0, x1)
    else:
        ys, xs = np.arange(y0, y1), np.arange(max(x0, int(cx) - half), min(x1, int(cx) + half))
    yy, xx = np.meshgrid(ys.astype(np.float64), xs.astype(np.float64), indexing="ij")
    zz = np.full_like(yy, float(za))
    top_a = _sample_at(arr_a, zz, yy, xx)

    shifts = [(0.0, 0.0, 0.0)]
    labels = [f"as registered: stack {a} | stack {b}"]
    if not d["unmatched"] and w["r_best"] >= DetectConfig().seam_min_match and not w["at_limit"]:
        dz = float(w["dz"])
        shifts.append((w["dy_um"] / px_um, w["dx_um"] / px_um, dz))
        depth = (
            f", {abs(int(dz))} slice{'s' if abs(int(dz)) != 1 else ''} {'deeper' if dz > 0 else 'shallower'} in z"
            if dz
            else ""
        )
        labels.append(f"lined up: stack {b} moved {np.hypot(w['dy_um'], w['dx_um']):.1f} µm{xy_text(w)}{depth}")
    cols = [(cut_b(*sh), b_at(zz, yy, xx, *sh)) for sh in shifts]
    # Each stack at its own contrast, from the same tissue (the overlap from above, in each column's view).
    lim_a = window(top_a)
    ga = lambda x: _to_uint8(x, *lim_a)  # noqa: E731
    stretch = z_um / px_um  # true scale: slices are z_um apart
    big = lambda x: np.repeat(np.repeat(x, ZOOM, axis=0), ZOOM, axis=1)  # noqa: E731
    panels = []
    for cb, tb in cols:
        lim_b = window(tb)
        gb = lambda x, lim=lim_b: _to_uint8(x, *lim)  # noqa: E731
        cut = np.where(ug < 0, ga(cut_a), gb(cb)).astype(np.float32)
        cut = big(np.clip(ndi.zoom(cut, (stretch, 1), order=1), 0, 255).astype(np.uint8))
        cut = np.repeat(cut[..., None], 3, axis=-1)
        j = half * ZOOM  # the join: white ticks at top and bottom
        cut[: 4 * ZOOM, j - 1 : j + 1] = 255
        cut[-4 * ZOOM :, j - 1 : j + 1] = 255
        top = np.stack([ga(top_a), gb(tb), ga(top_a)], axis=-1)  # a magenta, b green: grey where they agree
        panels.append((cut, big(top.transpose(1, 0, 2) if across_x else top)))
    width = 2 * half * ZOOM
    h_cut, h_top = panels[0][0].shape[0], panels[0][1].shape[0]
    img = np.full((h_cut + GAP + h_top, len(panels) * width + (len(panels) - 1) * GAP, 3), GAP_VALUE, np.uint8)
    for i, (cut, top) in enumerate(panels):
        x = i * (width + GAP)
        img[:h_cut, x : x + width] = cut
        tw = min(width, top.shape[1])
        img[h_cut + GAP :, x : x + tw] = top[:, :tw]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, img)
    ac, al = ("x", "y") if across_x else ("y", "x")  # across the seam, along it
    rows = [
        {"label": "side view", "across": ac, "across_dir": int(sign), "down": "z", "at": 0.0},
        {"label": "from above", "across": al, "across_dir": 1, "down": ac, "at": round((h_cut + GAP) / img.shape[0], 4)},
    ]
    return {"panels": labels, "size_px": int(2 * half), "rows": rows}
