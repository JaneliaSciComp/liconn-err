"""A small simulated dataset with known errors, to try the tool without data: `liconn-err demo DIR`.

Three overlapping stacks are cut from one simulated piece of tissue (cell outlines, dark cell bodies, bright
puncta; blurred by the optics, with shot noise) and saved as a BigStitcher project (dataset.xml + OME-Zarr,
0.63 um pixels, 1 um steps: what level 2 of a real acquisition looks like, so the defaults apply at `--level 0`).
`ERRORS` lists what is put in, to compare with what the report finds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorstore as ts
from scipy import ndimage as ndi

VOXEL_UM = (0.628, 0.628, 1.0)  # x, y, z
SHAPE = (400, 512, 512)  # one stack: z, y, x
STEP = 400  # x distance between stacks: 112 px (70 um) of overlap, enough for the seam check
IDS = (0, 1, 2)
SEAM_PX = 6  # how far stack 2's tissue is from where its registration says, in y
ERRORS = (
    "a blurry stripe in every stack, slices 150-190",
    "blur in stack 0 only, slices 300-330",
    "stack 1 slice 100 shifted sideways by 6.3 um",
    "stack 1 slice 240 replaced by an unrelated image",
    f"stack 2 registered {SEAM_PX * VOXEL_UM[1]:.1f} um off in y: a seam with stack 1",
)


def _smooth(rng: np.random.Generator, shape: tuple[int, int, int], sigma: float, down: int) -> np.ndarray:
    """A smooth random field of unit spread; made `down` times coarser and enlarged, which is all it needs."""
    small = tuple(-(-n // down) + 1 for n in shape)
    f = ndi.gaussian_filter(rng.standard_normal(small, dtype=np.float32), sigma / down)
    f = ndi.zoom(f, down, order=1)[: shape[0], : shape[1], : shape[2]]
    return f / f.std()


def tissue(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    """Expected photon counts of a simulated stained tissue block, (z, y, x)."""
    rng = np.random.default_rng(seed)
    a = _smooth(rng, shape, 5.0, 2)
    v = np.exp(-((a / 0.12) ** 2))  # cell outlines: thin sheets where a smooth field crosses zero
    del a
    b = _smooth(rng, shape, 5.0, 2)
    v += 0.7 * np.exp(-((b / 0.1) ** 2)) * (_smooth(rng, shape, 9.0, 4) > 0.3)  # a second set, in patches
    del b
    v += 0.25 + 0.1 * _smooth(rng, shape, 12.0, 4).clip(-1.5, 1.5)  # uneven staining
    v += 60 * ndi.gaussian_filter((rng.random(shape, dtype=np.float32) < 0.0003).astype(np.float32), 1.0)  # puncta
    bodies = ndi.gaussian_filter((_smooth(rng, shape, 14.0, 4) > 1.3).astype(np.float32), 1.5) > 0.5
    v[bodies] = 0.12  # dark cell bodies
    v = ndi.gaussian_filter(v, 0.7)  # the optics
    return v.clip(0, None) * 1500 + 150


def stacks(seed: int = 0) -> dict[int, np.ndarray]:
    """The demo's stacks (uint16, (z, y, x)) with `ERRORS` in them."""
    nz, ny, nx = SHAPE
    pad = 8  # slices cut off each end: the filters smooth the block's first and last slices
    field = tissue((nz + 2 * pad, ny + SEAM_PX, STEP * (len(IDS) - 1) + nx), seed)[pad:-pad]
    vols = {s: field[:, :ny, i * STEP : i * STEP + nx].copy() for i, s in enumerate(IDS)}
    vols[2] = field[:, SEAM_PX:, 2 * STEP : 2 * STEP + nx].copy()  # its tissue is not where its registration says
    del field
    for v in vols.values():
        v[150:190] = ndi.gaussian_filter(v[150:190], (0, 1.2, 1.2))
    vols[0][300:330] = ndi.gaussian_filter(vols[0][300:330], (0, 3, 3))
    data = {s: np.random.default_rng(seed + 1 + s).poisson(v).astype(np.uint16) for s, v in vols.items()}
    data[1][100] = np.roll(data[1][100], (8, -6), axis=(0, 1))
    data[1][240] = data[1][20, ::-1, ::-1]
    return data


def _write_stack(group: Path, data: np.ndarray) -> None:
    group.mkdir(parents=True, exist_ok=True)
    level = {
        "path": "0",
        "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, 1.0, 1.0]},
            {"type": "translation", "translation": [0.0, 0.0, 0.0]},
        ],
    }
    axes = [{"type": "space", "name": a, "unit": "micrometer"} for a in "zyx"]
    ome = {"version": "0.5", "multiscales": [{"name": "/", "axes": axes, "datasets": [level]}]}
    (group / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}))
    spec = {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": str(group / "0")},
        "metadata": {
            "shape": list(data.shape),
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, *data.shape[1:]]}},
        },
        "create": True,
        "delete_existing": True,
    }
    ts.open(spec).result().write(data).result()


def write_demo(root: str | Path, seed: int = 0) -> Path:
    """Write the demo dataset under `root`; returns its dataset.xml."""
    root = Path(root)
    vx, vy, vz = VOXEL_UM
    zgroups, setups, regs = [], [], []
    for i, (s, data) in enumerate(stacks(seed).items()):
        _write_stack(root / "dataset.ome.zarr" / f"s{s}-t0.zarr", data)
        nz, ny, nx = data.shape
        zgroups.append(f'<zgroup setup="{s}" tp="0" path="s{s}-t0.zarr" indicies="[]" />')
        setups.append(
            f"<ViewSetup><id>{s}</id><name>{s}</name><size>{nx} {ny} {nz}</size>"
            f"<voxelSize><unit>um</unit><size>{vx} {vy} {vz}</size></voxelSize>"
            f"<attributes><illumination>0</illumination><channel>0</channel><tile>{s}</tile><angle>0</angle>"
            "</attributes></ViewSetup>"
        )
        regs.append(
            f'<ViewRegistration timepoint="0" setup="{s}"><ViewTransform type="affine"><Name>calibration</Name>'
            f"<affine>1.0 0.0 0.0 {float(i * STEP)} 0.0 1.0 0.0 0.0 0.0 0.0 {vz / vx} 0.0</affine>"
            "</ViewTransform></ViewRegistration>"
        )
    xml = root / "dataset.xml"
    xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><SpimData version="0.2"><BasePath type="relative">.</BasePath>'
        '<SequenceDescription><ImageLoader format="bdv.multimg.zarr" version="3.1" zarr.version="ZarrV3">'
        f'<zarr type="relative">dataset.ome.zarr</zarr><zgroups>{"".join(zgroups)}</zgroups></ImageLoader>'
        f"<ViewSetups>{''.join(setups)}</ViewSetups></SequenceDescription>"
        f"<ViewRegistrations>{''.join(regs)}</ViewRegistrations></SpimData>"
    )
    return xml
