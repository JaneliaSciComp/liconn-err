"""Read BigStitcher datasets (dataset.xml + OME-Zarr or N5 tiles) as per-tile (z, y, x) arrays."""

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
        for vs in root.iter("ViewSetup"):
            setup = int(vs.findtext("id"))
            if paths is not None and setup not in paths:
                continue
            path = paths[setup] if paths is not None else container / f"setup{setup}" / f"timepoint{timepoint}"
            tiles[setup] = Tile(
                setup=setup,
                name=vs.findtext("name", str(setup)).strip(),
                size_xyz=tuple(int(v) for v in vs.findtext("size").split()),
                voxel_size_um=tuple(float(v) for v in vs.findtext("voxelSize/size").split()),
                affine=affines.get(setup, np.eye(4)),
                fmt=fmt,
                path=path,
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
            return arr[(0,) * (arr.rank - 3)] if arr.rank > 3 else arr
        spec = {"driver": "n5", "kvstore": {"driver": "file", "path": str(tile.path / f"s{level}")}}
        return ts.open(spec, read=True, context=ts.Context(context)).result().T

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
