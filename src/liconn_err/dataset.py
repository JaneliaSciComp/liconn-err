"""Read BigStitcher datasets (dataset.xml + OME-Zarr or N5 tiles) as per-tile (z, y, x) arrays.

A split dataset (BigStitcher's "split images": `dataset.split.xml`) cuts every stack into overlapping blocks, each
with its own registration. Its tiles are the blocks: `Tile.source` names the stack a block is cut from and
`Tile.crop_min_xyz` where it starts in that stack.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorstore as ts


def _affine(text: str) -> np.ndarray:
    m = np.eye(4)
    m[:3, :] = np.array(text.split(), dtype=float).reshape(3, 4)
    return m


@dataclass
class Tile:
    setup: int
    name: str
    size_xyz: tuple[int, int, int]
    voxel_size_um: tuple[float, float, float]
    affine: np.ndarray
    fmt: str
    path: Path
    source: int | None = None
    """For a block of a split dataset: the setup id of the stack it is cut from (its images are that stack's)."""
    crop_min_xyz: tuple[int, int, int] = (0, 0, 0)
    """Where a block starts in its stack, in level-0 voxels (x, y, z)."""

    @property
    def parent(self) -> int:
        """The stack the images belong to: `source` for a block, else the tile itself."""
        return self.setup if self.source is None else self.source

    @property
    def offset_vox(self) -> np.ndarray:
        """World position of voxel (0, 0, 0) in this tile's voxel units, as (x, y, z)."""
        scale = np.diag(self.affine)[:3]
        return self.affine[:3, 3] / scale

    @property
    def world_bbox_xy(self) -> tuple[float, float, float, float]:
        x0, y0 = self.affine[0, 3], self.affine[1, 3]
        sx, sy = self.affine[0, 0], self.affine[1, 1]
        return x0, y0, x0 + sx * self.size_xyz[0], y0 + sy * self.size_xyz[1]


@dataclass
class Dataset:
    xml_path: Path
    tiles: dict[int, Tile]
    timepoint: int = 0

    @classmethod
    def from_xml(cls, xml_path: str | Path, timepoint: int = 0) -> Dataset:
        xml_path = Path(xml_path).resolve()
        root = ET.parse(xml_path).getroot()
        base = root.findtext("BasePath", ".").strip()
        base_el = root.find("BasePath")  # absent: relative to the xml, as BigStitcher reads it
        base_dir = Path(base) if base_el is not None and base_el.get("type") != "relative" else xml_path.parent / base

        loader = root.find("SequenceDescription/ImageLoader")
        fmt = loader.get("format")
        blocks: dict[int, tuple[int, tuple[int, int, int]]] = {}  # block id -> (stack id, where it starts)
        if fmt == "split.viewerimgloader":
            for d in loader.find("SetupIds").iter("SetupIdDefinition"):
                lo = tuple(int(v) for v in d.findtext("min").split())
                blocks[int(d.findtext("NewId"))] = (int(d.findtext("OldId")), lo)
            loader = loader.find("ImageLoader")  # the stacks the blocks are cut from
            fmt = loader.get("format")
        if fmt == "bdv.multimg.zarr":
            container = base_dir / loader.findtext("zarr").strip()
            paths = {
                int(g.get("setup")): container / g.get("path")
                for g in loader.iter("zgroup")
                if int(g.get("tp")) == timepoint
            }
        elif fmt == "bdv.n5":
            container = base_dir / loader.findtext("n5").strip()
            paths = None
        else:
            raise ValueError(f"unsupported BigStitcher image loader: {fmt}")

        affines: dict[int, np.ndarray] = {}
        for reg in root.iter("ViewRegistration"):
            if int(reg.get("timepoint")) != timepoint:
                continue
            m = np.eye(4)
            # BigStitcher lists transforms outermost first: world = T0 @ T1 @ ... @ Tn @ voxel.
            for vt in reg.findall("ViewTransform"):
                m = m @ _affine(vt.findtext("affine"))
            affines[int(reg.get("setup"))] = m

        tiles = {}
        # The dataset's own setups: a split dataset also lists the stacks' setups inside its image loader.
        for vs in root.find("SequenceDescription/ViewSetups").findall("ViewSetup"):
            setup = int(vs.findtext("id"))
            if blocks and setup not in blocks:
                continue
            source, crop = blocks.get(setup, (None, (0, 0, 0)))
            stack = setup if source is None else source
            if paths is not None and stack not in paths:
                continue
            path = paths[stack] if paths is not None else container / f"setup{stack}" / f"timepoint{timepoint}"
            tiles[setup] = Tile(
                setup=setup,
                name=vs.findtext("name", str(setup)).strip(),
                size_xyz=tuple(int(v) for v in vs.findtext("size").split()),
                voxel_size_um=tuple(float(v) for v in vs.findtext("voxelSize/size").split()),
                affine=affines.get(setup, np.eye(4)),
                fmt=fmt,
                path=path,
                source=source,
                crop_min_xyz=crop,
            )
        return cls(xml_path, tiles, timepoint)

    def lead_axes(self, setup: int) -> tuple[str, ...]:
        """Names of the axes before (z, y, x) in a tile's array, e.g. ("t", "c") for OME-Zarr 0.5 (t, c, z, y, x)
        tiles; () for 3D tiles and N5. A viewer must place such a source with a transform of the full rank."""
        tile = self.tiles[setup]
        if tile.fmt != "bdv.multimg.zarr":
            return ()
        attrs = json.loads((tile.path / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
        return tuple(a["name"] for a in attrs["axes"][:-3])

    def downsampling(self, setup: int, level: int) -> tuple[float, float, float]:
        """Per-axis downsampling factors (z, y, x) of pyramid `level` relative to level 0."""
        tile = self.tiles[setup]
        if tile.fmt == "bdv.multimg.zarr":
            attrs = json.loads((tile.path / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
            ds = attrs["datasets"]
            # The last three axes are z, y, x (OME-Zarr 0.5 may put time and channel first).
            s0 = ds[0]["coordinateTransformations"][0]["scale"][-3:]
            sl = ds[level]["coordinateTransformations"][0]["scale"][-3:]
            return tuple(b / a for a, b in zip(s0, sl, strict=True))
        attrs = json.loads((tile.path.parent / "attributes.json").read_text())
        fx, fy, fz = attrs["downsamplingFactors"][level]
        return float(fz), float(fy), float(fx)

    def levels(self, setup: int) -> list[int]:
        """The pyramid levels a tile has on disk."""
        tile = self.tiles[setup]
        if tile.fmt == "bdv.multimg.zarr":
            return sorted(int(p.name) for p in tile.path.iterdir() if p.name.isdigit() and (p / "zarr.json").exists())
        return sorted(int(p.name[1:]) for p in tile.path.iterdir() if p.name[0] == "s" and p.name[1:].isdigit())

    def open(self, setup: int, level: int = 0) -> ts.TensorStore:
        tile = self.tiles[setup]
        context = {"cache_pool": {"total_bytes_limit": 0}}
        if tile.fmt == "bdv.multimg.zarr":
            spec = {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(tile.path / str(level))}}
            arr = ts.open(spec, read=True, context=ts.Context(context)).result()
            # (t, c, z, y, x) arrays: the first time point and channel, as (z, y, x).
            arr = arr[(0,) * (arr.rank - 3)] if arr.rank > 3 else arr
        else:
            spec = {"driver": "n5", "kvstore": {"driver": "file", "path": str(tile.path / f"s{level}")}}
            arr = ts.open(spec, read=True, context=ts.Context(context)).result().T
        if tile.source is None:
            return arr
        # A block: its part of the stack, indexed from 0.
        f = self.downsampling(setup, level)
        lo = [int(round(c / k)) for c, k in zip(tile.crop_min_xyz[::-1], f, strict=True)]
        n = [max(1, int(round(s / k))) for s, k in zip(tile.size_xyz[::-1], f, strict=True)]
        hi = [min(a + b, m) for a, b, m in zip(lo, n, arr.shape, strict=True)]
        return arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]][ts.d[:].translate_to[0]]

    def pixel_size_um(self, setup: int, level: int) -> tuple[float, float]:
        """(xy pixel size, z step) in micrometers at `level`."""
        dz, dy, _ = self.downsampling(setup, level)
        vx, _, vz = self.tiles[setup].voxel_size_um
        return vx * dy, vz * dz

    def neighbors(self, setup: int) -> list[int]:
        """Tiles whose world xy footprint overlaps this tile's."""
        x0, y0, x1, y1 = self.tiles[setup].world_bbox_xy
        out = []
        for other, t in self.tiles.items():
            if other == setup:
                continue
            a0, b0, a1, b1 = t.world_bbox_xy
            if a0 < x1 and x0 < a1 and b0 < y1 and y0 < b1:
                out.append(other)
        return out
