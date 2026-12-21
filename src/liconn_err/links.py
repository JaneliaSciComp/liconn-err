"""Fileglancer data URLs and Neuroglancer viewer links for tiles and flagged locations."""

from __future__ import annotations

import json
import os
import statistics
import urllib.parse
from dataclasses import dataclass
from pathlib import PurePosixPath

from .config import configured_data_links, configured_file_shares

FILEGLANCER_URL = "https://fileglancer.int.janelia.org"
FILEGLANCER_BASE_URL = f"{FILEGLANCER_URL}/files"
NEUROGLANCER_BASE_URL = "https://neuroglancer-demo.appspot.com/"

# Fileglancer data links (shared directory -> sharing key; the URL is <base>/<key><absolute path>) and file-browser
# shares come from the local config file (config.py), never from the repository: a key gives read access to
# everything under its directory. Data links can also be "DIR=KEY" pairs separated by ";" in the environment,
# e.g. LICONN_ERR_DATA_LINKS="/data/lab/me=abc123", which override the file.
DATA_LINKS_ENV = "LICONN_ERR_DATA_LINKS"


def data_links() -> dict[str, str]:
    """Known data links: the config file's [data_links], then those in $LICONN_ERR_DATA_LINKS."""
    links = configured_data_links()
    for pair in os.environ.get(DATA_LINKS_ENV, "").split(";"):
        directory, sep, key = pair.strip().partition("=")
        if sep and directory.strip() and key.strip():
            links[directory.strip().rstrip("/") or "/"] = key.strip()
    return links


def file_shares() -> dict[str, str]:
    """Fileglancer file browser shares: mount point -> share name (the config file's [file_shares]; Fileglancer
    lists them at <FILEGLANCER_URL>/api/file-share-paths)."""
    return configured_file_shares()


# OME-Zarr tiles written by BigStitcher declare scale 1 "micrometer" per level-0 voxel.
_VOXEL_DIM = [1e-6, "m"]

# Neuroglancer's default image shader, with its contrast control made explicit.
IMAGE_SHADER = "#uicontrol invlerp normalized\nvoid main() {\n  emitGrayscale(normalized());\n}\n"

# BigDataViewer-style tile colouring: tiles take one of four colours by grid position (a 2 x 2 checkerboard, so
# every neighbour, diagonal included, differs) and add up where they overlap. Horizontal neighbours are
# complementary pairs (magenta + green, orange + azure), so a well-aligned overlap turns white and a misaligned
# one shows coloured fringes. Four layers instead of one per tile keeps the layer bar short.
TILE_COLOURS = (("magenta", "#ff00ff"), ("green", "#00ff00"), ("orange", "#ff9900"), ("azure", "#0099ff"))
COLOUR_SHADER = (
    "#uicontrol invlerp normalized\n"
    '#uicontrol vec3 color color(default="{color}")\n'
    "void main() {{\n  emitRGB(color * normalized());\n}}\n"
)


def grid_indices(values: list[float], size: float) -> list[int]:
    """Row or column index of each tile from its offsets along one axis: offsets closer than 0.3 x `size` are the
    same row or column (stitching moves tiles by a few px, the grid spacing is about the tile size)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0] * len(values)
    index, start = 0, None
    for i in order:
        if start is not None and values[i] - start > 0.3 * size:
            index += 1
            start = values[i]
        elif start is None:
            start = values[i]
        out[i] = index
    return out


def grid_classes(offsets_xy: list[tuple[float, float]], size_xy: tuple[float, float]) -> list[int]:
    """Checkerboard class 0-3 (index into TILE_COLOURS) of each tile from its (x, y) offset."""
    cols = grid_indices([o[0] for o in offsets_xy], size_xy[0])
    rows = grid_indices([o[1] for o in offsets_xy], size_xy[1])
    return [(c % 2) + 2 * (r % 2) for c, r in zip(cols, rows, strict=True)]


def coloured_tile_layers(layers: list[Layer], classes: dict[str, int]) -> list[dict]:
    """One additive image layer per colour class present (`classes`: layer name -> 0-3), each holding its
    tiles as sources with their median contrast, drawn in that class's colour (see TILE_COLOURS)."""
    out = []
    for k, (name, colour) in enumerate(TILE_COLOURS):
        group = [layer for layer in layers if classes.get(layer.name, 0) == k]
        if not group:
            continue
        combined = tiles_layer(group, name=f"stacks: {name}")
        combined.update({"shader": COLOUR_SHADER.format(color=colour), "blend": "additive"})
        out.append(combined)
    return out


def _covering(path: str, prefixes: dict[str, str], what: str) -> tuple[str, str]:
    """(absolute path, longest prefix in `prefixes` containing it)."""
    posix_path = PurePosixPath(path)
    if not posix_path.is_absolute():
        raise ValueError(f"path must be absolute: {path!r}")
    path_str = str(posix_path)
    share = max(
        (s for s in prefixes if path_str == s or path_str.startswith(s + "/")),
        key=len,
        default=None,
    )
    if share is None:
        raise ValueError(f"no known Fileglancer {what} covers: {path!r}")
    return path_str, share


def fileglancer_url(path: str) -> str:
    """HTTP URL serving `path` through a Fileglancer data link (usable by Neuroglancer; files only)."""
    links = data_links()
    path_str, share = _covering(path, links, "data link")
    return f"{FILEGLANCER_BASE_URL}/{links[share]}{path_str}"


def fileglancer_browse_url(path: str) -> str:
    """Fileglancer web page showing `path` (a directory or file) in its file browser."""
    shares = file_shares()
    path_str, mount = _covering(path, shares, "file share")
    rel = path_str[len(mount) :].strip("/")
    page = f"{FILEGLANCER_URL}/browse/{urllib.parse.quote(shares[mount], safe='')}"
    return f"{page}/{urllib.parse.quote(rel)}" if rel else page


def neuroglancer_source(path: str, fmt: str = "zarr") -> str:
    return f"{fmt}://{fileglancer_url(path)}"


@dataclass
class Layer:
    name: str
    source: str
    offset_xyz: tuple[float, float, float] | None = None
    contrast: tuple[float, float] | None = None
    type: str = "image"
    lead_axes: tuple[str, ...] = ()
    """Source axes before (z, y, x), e.g. ("t", "c"): Neuroglancer ignores a transform whose rank differs from the
    source's, so these get identity rows, as local dimensions (t', c') that stay out of the coordinate bar."""

    def to_dict(self) -> dict:
        if self.offset_xyz is None:
            source: str | dict = self.source
        else:
            ox, oy, oz = self.offset_xyz
            lead = {f"{a}'": ([0.001, "s"] if a == "t" else [1, ""]) for a in self.lead_axes}
            n = len(lead) + 3
            shift = [0.0] * len(lead) + [oz, oy, ox]
            source = {
                "url": self.source,
                "transform": {
                    "outputDimensions": lead | {"z": _VOXEL_DIM, "y": _VOXEL_DIM, "x": _VOXEL_DIM},
                    "matrix": [[int(r == c) for c in range(n)] + [shift[r]] for r in range(n)],
                },
            }
        out = {"type": self.type, "name": self.name, "source": source}
        if self.type == "image":
            out["opacity"] = 1.0  # Neuroglancer's default 0.5 halves brightness and mixes overlapping tiles
        if self.contrast is not None and self.type == "image":
            lo, hi = (float(v) for v in self.contrast)
            out["shader"] = IMAGE_SHADER
            out["shaderControls"] = {"normalized": {"range": [lo, hi], "window": [0.0, 2 * hi - lo]}}
        return out


def tiles_layer(layers: list[Layer], name: str = "stacks") -> dict:
    """One image layer showing several tiles, one data source each (placed by its offset), with the median of
    their contrast ranges. Keeps the layer bar short, so the error layers after it sit at low numbers (keys 1-9
    toggle layers 1-9 in Neuroglancer)."""
    if not layers:
        raise ValueError("at least one layer is required")
    out: dict = {
        "type": "image",
        "name": name,
        "source": [layer.to_dict()["source"] for layer in layers],
        "opacity": 1.0,
    }
    ranges = [layer.contrast for layer in layers if layer.contrast is not None]
    if ranges:
        lo = float(statistics.median(r[0] for r in ranges))
        hi = float(statistics.median(r[1] for r in ranges))
        out["shader"] = IMAGE_SHADER
        out["shaderControls"] = {"normalized": {"range": [lo, hi], "window": [0.0, 2 * hi - lo]}}
    return out


def neuroglancer_url(
    layers: list[Layer],
    *,
    position_xyz: tuple[float, float, float] | None = None,
    layout: str = "4panel",
    cross_section_scale: float | None = None,
    base_url: str = NEUROGLANCER_BASE_URL,
    extra_layers: list[dict] = (),
    combine: bool = True,
    view_3d: dict | None = None,
    colour_classes: dict[str, int] | None = None,
) -> str:
    """Neuroglancer URL showing `layers` (plus raw layer dicts in `extra_layers`) in a shared (x, y, z)
    level-0 voxel space. With `combine`, the first layer is the tile of interest, drawn on top of the others,
    which become one `tiles_layer` ("nearby tiles"): where tiles overlap, that tile's data shows. With
    `colour_classes` (layer name -> 0-3, see `grid_classes`) the tiles are instead coloured BigDataViewer-style
    (`coloured_tile_layers`). `view_3d` adds 3D-panel state (``projectionScale``, ``projectionOrientation``,
    ``showSlices``)."""
    if not layers:
        raise ValueError("at least one layer is required")
    if colour_classes is not None:
        shown = coloured_tile_layers(layers, colour_classes)
    elif combine and len(layers) > 1:
        shown = [
            tiles_layer(layers[1:], name="nearby stacks"),
            layers[0].to_dict() | {"name": f"stack {layers[0].name}"},
        ]
    else:
        shown = [layer.to_dict() for layer in layers]
    state: dict = {
        "dimensions": {"x": _VOXEL_DIM, "y": _VOXEL_DIM, "z": _VOXEL_DIM},
        "layers": shown + list(extra_layers),
        "layout": layout,
        "showDefaultAnnotations": False,  # data-bounds outlines; tiles and event boxes already show extents
    }
    if position_xyz is not None:
        state["position"] = [float(v) for v in position_xyz]
    if cross_section_scale is not None:
        state["crossSectionScale"] = cross_section_scale
    state.update(view_3d or {})
    return f"{base_url}#!{urllib.parse.quote(json.dumps(state, separators=(',', ':')))}"


# Fixed categorical order (dark-surface steps, since Neuroglancer draws on black); never cycled.
CATEGORICAL = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")

# In 3D the layer is a maximum-intensity projection (volume rendering mode "max"): each pixel shows the highest score
# along its ray, in the overlay colour, so a thick region is not an opaque slab and a small one keeps its colour.
OVERLAY_SHADER = """#uicontrol invlerp normalized(range=[{floor}, {cap}], window=[0, {window}])
#uicontrol vec3 color color(default="{color}")
#uicontrol float opacity slider(min=0, max=1, default=0.8)
void main() {{
  float v = clamp(normalized(), 0.0, 1.0);
  emitIntensity(v);
  if (v <= 0.0) {{
    emitTransparent();
    return;
  }}
  emitRGBA(vec4(color, opacity * (0.2 + 0.8 * v)));
}}
"""


def overlay_layer(
    name: str, source: str, floor: float, cap: float, color: str, visible: bool = True, depth_samples: int = 64
) -> dict:
    """Image layer drawing a score volume as a colour whose opacity grows with the score; transparent at or
    below `floor`, saturated at `cap`. The 3D panel shows it as a maximum-intensity projection, with
    `depth_samples` samples per ray (Neuroglancer's "Resolution (3D)"; its default is 64)."""
    shader = OVERLAY_SHADER.format(floor=floor, cap=cap, window=round(cap * 1.5, 3), color=color)
    layer = {"type": "image", "name": name, "source": source, "shader": shader, "opacity": 1.0,
             "volumeRendering": "max", "volumeRenderingDepthSamples": int(depth_samples)}  # fmt: skip
    if not visible:
        layer["visible"] = False
    return layer


def readout_layer(layer: dict) -> dict:
    """An overlay layer (`overlay_layer`) switched on but drawn transparent and not volume-rendered: Neuroglancer's
    layer bar reads out a layer's value under the mouse only while it is on, so the scores can be read anywhere
    without their colour hiding the tissue."""
    out = {k: v for k, v in layer.items() if k not in ("volumeRendering", "volumeRenderingDepthSamples", "visible")}
    out["shaderControls"] = {**layer.get("shaderControls", {}), "opacity": 0}
    return out


def flagged_layer(name: str, source: str, properties: str) -> dict:
    """Segmentation layer of the flagged-range numbers (`qc.write_flagged`), for reading on hover: the layer bar
    shows the number under the mouse and its label from the segment properties at `properties`. Drawn transparent:
    while no segment is selected Neuroglancer draws every one at `selectedAlpha`, so a viewer that wants the flagged
    ranges coloured (the report's switch) raises it."""
    return {"type": "segmentation", "name": name, "source": [source, properties],
            "selectedAlpha": 0, "notSelectedAlpha": 0, "hoverHighlight": False}  # fmt: skip


def box_annotation_layer(name: str, boxes: list[dict], color: str) -> dict:
    """Local annotation layer of axis-aligned boxes; each box is {"box": [x0, y0, z0, x1, y1, z1], "id",
    "description"} in level-0 voxels."""
    return {
        "type": "annotation",
        "name": name,
        "source": {
            "url": "local://annotations",
            "transform": {"outputDimensions": {"x": _VOXEL_DIM, "y": _VOXEL_DIM, "z": _VOXEL_DIM}},
        },
        "annotationColor": color,
        "annotations": [
            {
                "type": "axis_aligned_bounding_box",
                "id": str(b["id"]),
                "pointA": [float(v) for v in b["box"][:3]],
                "pointB": [float(v) for v in b["box"][3:]],
                "description": b.get("description", ""),
            }
            for b in boxes
        ],
    }
