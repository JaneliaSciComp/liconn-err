"""Small pictures of flagged ranges for the report: crops of slices, written as 8-bit PNGs (stdlib only).

Each picture sets the flagged slice beside something to compare it with at one contrast: a slice of normal
sharpness on the same kind of tissue, a side view through depth, a full-resolution close-up, or the overlap with
the neighbouring tile. One-sided blur is shown as the two compared thirds of ONE slice, over the same pair at a
depth where the tile is as usual: both crops come from the same exposure, so only their place in the field differs.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .dataset import Dataset

# Ways a frame can be written mirrored, as (y, x) index flips (evidence.mirror_test).
FLIPS = {
    "left-right": (slice(None), slice(None, None, -1)),
    "up-down": (slice(None, None, -1), slice(None)),
    "rotated 180°": (slice(None, None, -1), slice(None, None, -1)),
}

CROP = 256  # analysis-level pixels (160 um at 0.63 um)
GAP = 8
GAP_VALUE = 255  # white: a gap between crops must not read as dark tissue (or an offset) on the dark page


def write_png(path: Path, img: np.ndarray) -> None:
    """Write a (h, w) uint8 array as a grayscale PNG, or a (h, w, 3) one as RGB."""
    h, w = img.shape[:2]
    img = np.ascontiguousarray(img, dtype=np.uint8)
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))  # filter type 0 per row

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2 if img.ndim == 3 else 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def read_slice(ds: Dataset, setup: int, z: int, level: int) -> np.ndarray:
    """One (y, x) slice of a tile at `level`, as float32."""
    return np.asarray(ds.open(setup, level)[int(z)].read().result(), dtype=np.float32)


def thirds(shape: tuple[int, int], axis: str) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """(low third, high third) of a (y, x) slice along image `axis` ("x" or "y"), as index pairs."""
    h, w = shape
    if axis == "x":
        return (slice(0, h), slice(0, w // 3)), (slice(0, h), slice(w - w // 3, w))
    return (slice(0, h // 3), slice(0, w)), (slice(h - h // 3, h), slice(0, w))


def tissue_window(img: np.ndarray, region: tuple[slice, slice], size: int) -> tuple[int, int]:
    """Top-left (y, x) of the size x size window inside `region` with the most signal (mean), on a 32 px grid."""
    ys, xs = region
    best, at = -np.inf, (ys.start, xs.start)
    for y in range(ys.start, max(ys.start, ys.stop - size) + 1, 32):
        for x in range(xs.start, max(xs.start, xs.stop - size) + 1, 32):
            v = float(img[y : y + size, x : x + size].mean())
            if v > best:
                best, at = v, (y, x)
    return at


def _to_uint8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def window(a: np.ndarray) -> list[float]:
    """The intensity range a picture is drawn with: the 1st-99.5th percentile of `a`. Pictures keep it
    (``windows`` in their description) so a click on one sets the viewer's contrast to it."""
    lo, hi = np.percentile(a, [1, 99.5])
    return [round(float(lo), 1), round(float(hi), 1)]


def sides_picture(ds: Dataset, setup: int, level: int, axis: str, z_issue: int, z_usual: int, path: Path) -> dict:
    """Write the one-sided picture of tile `setup`: row 1 at tile slice `z_issue`, row 2 at `z_usual`; in each
    row the low third's crop (left) and the high third's crop (right) at one contrast (1st-99.5th percentile of
    both). Returns the crop size and corners for the caption, and each row's range (``windows``)."""
    rows, corners, windows = [], [], []
    for z in (z_issue, z_usual):
        img = read_slice(ds, setup, z, level)
        low, high = thirds(img.shape, axis)
        size = min(CROP, *(s.stop - s.start for s in (*low, *high)))
        crops = []
        for region in (low, high):
            y, x = tissue_window(img, region, size)
            crops.append(img[y : y + size, x : x + size])
            corners.append([int(y), int(x)])
        lo, hi = window(np.concatenate([c.ravel() for c in crops]))
        windows.append([lo, hi])
        row = np.full((size, 2 * size + GAP), GAP_VALUE, np.uint8)
        row[:, :size] = _to_uint8(crops[0], lo, hi)
        row[:, size + GAP :] = _to_uint8(crops[1], lo, hi)
        rows.append(row)
    out = np.full((2 * rows[0].shape[0] + GAP, rows[0].shape[1]), GAP_VALUE, np.uint8)
    out[: rows[0].shape[0]] = rows[0]
    out[rows[0].shape[0] + GAP :] = rows[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, out)
    return {"size_px": int(rows[0].shape[0]), "corners_yx": corners, "windows": windows}


# ---- Event pictures: a strip of crops around an event, for issue kinds other than one-sided blur ----------------

EVENT_CROP_UM = 160.0  # side of each crop (256 px at level 2)
NEIGHBOUR_KINDS = ("dropped_frame", "duplicate_frame", "unrelated_frame", "jitter", "discontinuity", "z_step",
                   "intensity", "local_discontinuity", "local_motion")  # fmt: skip
"""Kinds shown as the slice before, the slice itself and the slice after."""


def _crop_box(ds: Dataset, setup: int, level: int, xy: list[float] | None, size: int) -> tuple[int, int]:
    """Top-left (y, x), at `level`, of a size x size crop centred on world (x, y) `xy` (level-0 voxels), or on the
    tile's centre, kept inside the tile."""
    t = ds.tiles[setup]
    _, fy, fx = ds.downsampling(setup, level)
    h, w = int(t.size_xyz[1] / fy), int(t.size_xyz[0] / fx)
    if xy is None:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = int((xy[1] - t.offset_vox[1]) / fy), int((xy[0] - t.offset_vox[0]) / fx)
    return max(0, min(h - size, cy - size // 2)), max(0, min(w - size, cx - size // 2))


def reference_slice(e: dict, valid: np.ndarray | None, n: int, z0: int = 0, margin: int = 20) -> int | None:
    """The slice to compare event `e` with: the nearest one at least `margin` slices outside the event's slices that
    has tissue (`valid`, the detector's tissue mask, indexed from tile slice `z0`). Near the event the tissue is much
    the same, so its look differs mainly by the problem; a fixed distance can land in other tissue or above it."""
    lo, hi = e["z_start"] - margin, e["z_stop"] + margin
    for d in range(0, n):
        for z in (lo - d, hi + d):
            if 0 <= z < n and (valid is None or (0 <= z - z0 < len(valid) and valid[z - z0])):
                return int(z)
        if lo - d < 0 and hi + d >= n:
            break
    return None


COARSE_UM = 12.0
"""Scale for judging whether two crops hold the same kind of tissue: blur of a few µm barely changes the
tissue's layout at this scale. On reference pairs, real blur of the same tissue stayed within the TISSUE_LIMITS
(Mouse-A's stripe, a fly stack at 11% of its fine detail), while a fibre tract against a layer of cell bodies,
a vessel against plain tissue, and haze against tissue did not."""
TISSUE_LIMITS = (0.3, 0.6, 0.2)
"""Largest gaps between the same kind of tissue: in spread (smoothed percentiles over the median), in brightness
(log ratio of medians), and in orientation coherence (a tract runs one way, a cell layer has no direction:
0.63 against 0.32, where blurred and sharp crops of one tissue differed by at most 0.10)."""


def coarse_profile(crop: np.ndarray, px_um: float) -> np.ndarray:
    """The crop at COARSE_UM: its 10th, 25th, 75th and 90th percentiles over its median, the log of its median, and
    its orientation coherence (structure tensor of 3 µm gradients over COARSE_UM; 0 no direction, 1 one direction,
    weighted by gradient energy). How patchy, bright and directional the tissue is, at a scale blur leaves alone."""
    from scipy.ndimage import gaussian_filter

    img = np.asarray(crop, dtype=np.float32)
    g = gaussian_filter(img, COARSE_UM / px_um)
    q = np.percentile(g, [10, 25, 50, 75, 90])
    med = max(float(q[2]), 1e-6)
    gy, gx = np.gradient(gaussian_filter(img, 3.0 / px_um))
    jxx, jyy, jxy = (gaussian_filter(v, COARSE_UM / px_um) for v in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / np.maximum(tr, 1e-12)
    coherence = float((coh * tr).sum() / max(float(tr.sum()), 1e-12))
    return np.array([q[0] / med, q[1] / med, q[3] / med, q[4] / med, np.log(med), coherence])


def tissue_distance(a: np.ndarray, b: np.ndarray) -> float:
    """How different two `coarse_profile`s are, as the largest of their gaps over TISSUE_LIMITS: 1 or less is the
    same kind of tissue."""
    spread, bright, orient = TISSUE_LIMITS
    return float(max(np.max(np.abs(a[:4] - b[:4])) / spread, abs(a[4] - b[4]) / bright, abs(a[5] - b[5]) / orient))


def matched_reference(
    ds: Dataset,
    e: dict,
    level: int,
    fine: np.ndarray,
    valid: np.ndarray,
    z0: int = 0,
    margin: int = 20,
    window: int = 801,
    normal: float = 0.8,
    tries: int = 8,
    cache: dict | None = None,
) -> dict:
    """The slice to compare blur event `e` with, like for like. It must be (1) at the stack's normal sharpness: its
    fine detail (`fine`, per tile slice from `z0`) at least `normal` x the median over the stack's tissue slices
    within `window`/2 of the peak (as `detect.detail_rel`), at least `margin` slices outside the event; and (2) the
    same kind of tissue at the worst spot (`tissue_distance` of their `coarse_profile`s at most 1), so a change
    of tissue is not read as blur. The closest match among the `tries` nearest normal slices. Returns {"z", "near",
    "distance", "why"}: "z" None when none matches, "near" the nearest normal slice (None if there is none)."""
    key = (e["setup"], e["z_start"], e["z_stop"], level)
    if cache is not None and key in cache:
        return cache[key]
    x = np.asarray(fine, dtype=float)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(x)
    p = int(e["peak_z"]) - z0
    lo, hi = e["z_start"] - z0, e["z_stop"] - z0
    near_peak = np.zeros(x.size, dtype=bool)
    near_peak[max(0, p - window // 2) : p + window // 2 + 1] = True
    usual = x[near_peak & ok & ~((np.arange(x.size) >= lo) & (np.arange(x.size) <= hi))]
    out = {"z": None, "near": None, "distance": None, "why": "no slice at normal sharpness nearby"}
    if usual.size >= 10 and np.median(usual) > 0:
        bar = normal * float(np.median(usual))
        cand = [
            i
            for i in np.argsort(np.abs(np.arange(x.size) - p), kind="stable")
            if ok[i] and x[i] >= bar and (i < lo - margin or i > hi + margin) and abs(i - p) <= window // 2
        ]
        if cand:
            out["near"] = int(cand[0] + z0)
            arr = ds.open(e["setup"], level)
            size = min(int(round(EVENT_CROP_UM / ds.pixel_size_um(e["setup"], level)[0])), arr.shape[1], arr.shape[2])
            y0, x0 = _crop_box(ds, e["setup"], level, e.get("focus_xy"), size)
            px = ds.pixel_size_um(e["setup"], level)[0]
            read = lambda k: np.asarray(arr[k, y0 : y0 + size, x0 : x0 + size].read().result(), np.float32)  # noqa: E731
            here = coarse_profile(read(int(e["peak_z"])), px)
            d, i = min((tissue_distance(here, coarse_profile(read(int(i + z0)), px)), int(i)) for i in cand[:tries])
            if d <= 1:
                out = {"z": i + z0, "near": out["near"], "distance": round(d, 3), "why": ""}
            else:
                out |= {"distance": round(d, 3), "why": "no similar tissue at normal sharpness nearby"}
    if cache is not None:
        cache[key] = out
    return out


SIDE_MARGIN = 120
"""Slices shown before and after a blur event in its side view, so it shows against normal tissue on both sides."""
SIDE_MAX = 480
"""At most this many slices in a side view (about 760 px wide at level 2): a longer event is shown around its worst."""
SIDE_BAND = 10  # rows under a side view: a gap, the flagged slices (white), the worst slice (grey)


def side_view(arr, e: dict, y: int, x0: int, width: int, px_um: float, z_um: float, path: Path) -> dict:
    """A cut down through blur event `e` (tile array `arr` at the analysis level) along row `y`, x from `x0` over
    `width` px: depth runs left to right at true scale (each slice `z_um` / `px_um` columns wide). The same
    structures run from normal tissue through the blur into normal tissue, so the blur shows against the tissue
    itself rather than against another slice. A band under it marks the flagged slices (white) and the worst one
    (grey). Returns {"z0", "z1", "cols_per_slice", "y"}: the first and last slice shown."""
    n, z, a, b = arr.shape[0], int(e["peak_z"]), int(e["z_start"]), int(e["z_stop"])
    za, zb = max(0, a - SIDE_MARGIN), min(n, b + SIDE_MARGIN + 1)
    if zb - za > SIDE_MAX:
        za = max(0, min(z - SIDE_MAX // 2, n - SIDE_MAX))
        zb = min(n, za + SIDE_MAX)
    cut = np.asarray(arr[za:zb, y, x0 : x0 + width].read().result(), dtype=np.float32).T  # (x, z)
    k = z_um / px_um
    view = ndi.zoom(cut, (1.0, k), order=1)
    lo, hi = window(view)
    img = np.zeros((view.shape[0] + SIDE_BAND, view.shape[1]), np.uint8)
    img[: view.shape[0]] = _to_uint8(view, lo, hi)
    col = lambda s: int(round((s - za) * k))  # noqa: E731
    img[view.shape[0] + 2 : view.shape[0] + 6, max(0, col(a)) : col(b + 1)] = 255
    img[view.shape[0] + 6 :, max(0, col(z) - 1) : col(z + 1) + 1] = 160
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, img)
    return {"z0": int(za), "z1": int(zb - 1), "cols_per_slice": round(float(k), 4), "y": int(y), "window": [lo, hi]}


def event_picture(
    ds: Dataset,
    e: dict,
    level: int,
    path: Path,
    valid: np.ndarray | None = None,
    z0: int = 0,
    flip: str | None = None,
    reference: dict | None = None,
) -> dict | None:
    """Write a strip of crops of event `e` (one tile, analysis `level`) at one contrast, and describe its panels.
    Blur: the worst spot at its peak slice next to the same spot at the nearest unflagged tissue slice
    (`reference_slice`, with the tile's tissue mask `valid` from slice `z0`). Other kinds
    (NEIGHBOUR_KINDS): the slice before, the peak slice and the slice after, around the worst spot or the tile's
    centre; a frame written mirrored (`flip`, a FLIPS key) adds itself flipped back. Returns {"panels": [labels],
    "size_px"}, or None for kinds without a picture."""
    s, z = e["setup"], int(e["peak_z"])
    arr = ds.open(s, level)
    n = arr.shape[0]
    size = min(int(round(EVENT_CROP_UM / ds.pixel_size_um(s, level)[0])), arr.shape[1], arr.shape[2])
    y0, x0 = _crop_box(ds, s, level, e.get("focus_xy") or e.get("view_xy"), size)
    if e["kind"] == "directional_blur":  # the slice next to the nearest unflagged tissue slice, which is sharp both ways
        zr = reference_slice(e, valid, n, z0)
        if zr is None:
            return None
        zs = [z, zr]
        labels = [f"slice {z} (flagged): softer along {e['detail'].get('softer_along', 'one axis')}", f"slice {zr}: unflagged, {abs(zr - z)} slices away"]
    elif e["kind"] == "blur":
        # Like for like (`matched_reference`): normal sharpness and the same kind of tissue; else the nearest normal
        # slice, labelled as other tissue; else (no reference given, or none normal) the nearest unflagged one.
        ref = reference or {}
        if ref.get("z") is not None:
            zr, what = ref["z"], "normal sharpness, same kind of tissue"
        elif ref.get("near") is not None:
            zr, what = ref["near"], "normal sharpness, but other tissue"
        else:
            zr, what = reference_slice(e, valid, n, z0), "unflagged"
        if zr is None:
            return None
        zs, labels = [z, zr], [f"slice {z} (flagged)", f"slice {zr}: {what}, {abs(zr - z)} slices away"]
    elif e["kind"] in NEIGHBOUR_KINDS:
        zs = [k for k in (z - 1, z, z + 1) if 0 <= k < n]
        labels = [f"slice {k}" + (" (flagged)" if k == z else "") for k in zs]
    else:
        return None
    crops = [np.asarray(arr[k, y0 : y0 + size, x0 : x0 + size].read().result(), dtype=np.float32) for k in zs]
    if flip in FLIPS:
        back = np.asarray(arr[z].read().result(), dtype=np.float32)[FLIPS[flip]]
        crops.append(back[y0 : y0 + size, x0 : x0 + size])
        labels.append(f"slice {z} flipped back ({flip})")
    lo, hi = window(np.concatenate([c.ravel() for c in crops]))
    strip = np.full((size, len(crops) * size + (len(crops) - 1) * GAP), GAP_VALUE, np.uint8)
    for i, c in enumerate(crops):
        strip[:, i * (size + GAP) : i * (size + GAP) + size] = _to_uint8(c, lo, hi)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, strip)
    info = {"panels": labels, "size_px": int(size), "corner_yx": [int(y0), int(x0)], "windows": [[lo, hi]] * len(crops)}
    if e["kind"] == "blur":
        # The cut runs through the worst spot (the crop's centre row when the spot is unknown), over the crop's width.
        _, fy, _ = ds.downsampling(s, level)
        xy = e.get("focus_xy")
        y = int(np.clip((xy[1] - ds.tiles[s].offset_vox[1]) / fy, 0, arr.shape[1] - 1)) if xy else y0 + size // 2
        px, dz = ds.pixel_size_um(s, level)
        side = path.with_name(f"{path.stem}_side.png")
        info["side"] = side_view(arr, e, y, x0, size, px, dz, side) | {"name": side.name}
    return info


# ---- Full-resolution pictures of blur: what the cause check compares -------------------------------------------

CLOSEUP_UM = 80.0
"""Side of the full-resolution pictures, um: the edge test's crop (`evidence.EvidenceConfig.edge_crop_um`)."""


def closeup_box(ds: Dataset, setup: int, xy: list[float], side_um: float) -> tuple[slice, slice]:
    """(y, x) slices, at full resolution, of a `side_um` square centred on world (x, y) `xy` (level-0 voxels), kept
    inside the tile: the edge test's crop (`evidence.edge_test`) and the close-up's."""
    t = ds.tiles[setup]
    h, w = int(t.size_xyz[1]), int(t.size_xyz[0])
    n = min(int(round(side_um / ds.pixel_size_um(setup, 0)[0])), h, w)
    cy, cx = int(xy[1] - t.offset_vox[1]), int(xy[0] - t.offset_vox[0])
    y0, x0 = max(0, min(h - n, cy - n // 2)), max(0, min(w - n, cx - n // 2))
    return slice(y0, y0 + n), slice(x0, x0 + n)


def _side_by_side(crops: list[np.ndarray]) -> tuple[np.ndarray, list[list[float]]]:
    """Equal-sized crops side by side, each at its own contrast (`window`), white gaps between; and each one's range."""
    n = crops[0].shape[0]
    strip = np.full((n, len(crops) * n + (len(crops) - 1) * GAP), GAP_VALUE, np.uint8)
    windows = []
    for i, c in enumerate(crops):
        windows.append(window(c))
        strip[:, i * (n + GAP) : i * (n + GAP) + n] = _to_uint8(c, *windows[-1])
    return strip, windows


def closeup_picture(ds: Dataset, e: dict, ref_z: int, path: Path, side_um: float = CLOSEUP_UM) -> dict:
    """The edge test's own crops (`evidence.edge_test`), at full resolution: blur event `e`'s worst spot at its peak
    slice next to the same spot at its like-for-like slice `ref_z`. Each at its own contrast, as the edge measure
    takes each crop against its own intensity range, so what differs is the edges, not the brightness. At the analysis
    level (4x coarser) blur that loses half the fine detail can look like smooth tissue; here the borders show it:
    blur widens even the sharpest, smooth tissue keeps them crisp."""
    s, z = e["setup"], int(e["peak_z"])
    ys, xs = closeup_box(ds, s, e["focus_xy"], side_um)
    arr = ds.open(s, 0)
    crops = [np.asarray(arr[k, ys, xs].read().result(), dtype=np.float32) for k in (z, int(ref_z))]
    path.parent.mkdir(parents=True, exist_ok=True)
    strip, windows = _side_by_side(crops)
    write_png(path, strip)
    n = ys.stop - ys.start
    return {"panels": [f"slice {z} (flagged)", f"slice {int(ref_z)}: normal sharpness, same kind of tissue"],
            "size_px": n, "um": round(n * ds.pixel_size_um(s, 0)[0], 1), "windows": windows}  # fmt: skip


def overlap_picture(
    ds: Dataset, e: dict, other: int, z_other: int, path: Path, side_um: float = CLOSEUP_UM
) -> dict | None:
    """The same tissue in two stacks, at full resolution: blur event `e`'s stack and its neighbour `other` where they
    overlap, on the overlap's square nearest the worst spot, at the event's peak slice and at `z_other`, the
    neighbour's slice at the same depth. Placed by the registration's translation, as the viewer places the stacks (a
    seam shifts the tissue a little), each at its own contrast (stacks differ in brightness). None when the overlap is
    too narrow or the neighbour has no such slice."""
    a = e["setup"]
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = ds.tiles[a].world_bbox_xy, ds.tiles[other].world_bbox_xy
    x0, x1, y0, y1 = max(ax0, bx0), min(ax1, bx1), max(ay0, by0), min(ay1, by1)
    px = ds.pixel_size_um(a, 0)[0]
    n = int(min(round(side_um / px), x1 - x0, y1 - y0))
    if n < 64:
        return None
    fx, fy = e.get("focus_xy") or ((x0 + x1) / 2, (y0 + y1) / 2)
    cx, cy = min(max(fx, x0 + n / 2), x1 - n / 2), min(max(fy, y0 + n / 2), y1 - n / 2)
    crops = []
    for s, z in ((a, int(e["peak_z"])), (other, int(z_other))):
        arr, t = ds.open(s, 0), ds.tiles[s]
        if not 0 <= z < arr.shape[0]:
            return None
        r0 = int(np.clip(round(cy - n / 2 - t.offset_vox[1]), 0, arr.shape[1] - n))
        c0 = int(np.clip(round(cx - n / 2 - t.offset_vox[0]), 0, arr.shape[2] - n))
        crops.append(np.asarray(arr[z, r0 : r0 + n, c0 : c0 + n].read().result(), dtype=np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    strip, windows = _side_by_side(crops)
    write_png(path, strip)
    return {"panels": [f"stack {a}, slice {int(e['peak_z'])} (flagged)", f"neighbouring stack {other}, its slice {int(z_other)}: the same place"],
            "size_px": n, "um": round(n * px, 1), "centre_xy": [round(float(cx), 1), round(float(cy), 1)],
            "windows": windows}  # fmt: skip
