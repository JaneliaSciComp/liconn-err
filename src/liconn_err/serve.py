"""Serve an analysis directory's error volumes on the fly through chunkmirage, next to the report.

Each score volume (`qc.CHANNELS`) is a chunkmirage dataset whose chunks are computed on request from the
saved metrics and patch grids; nothing is written. `/report` serves the report with those volumes added as
overlay layers in every Neuroglancer view.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .detect import DetectConfig
from .links import overlay_layer
from .qc import CHANNELS, COLORS, DISPLAY, LABELS, QCVolume, depth_samples
from .report import PICTURES, overview_url, prepare, report_html

try:
    from chunkmirage import Pipeline, create_app
    from chunkmirage.core import ArrayInfo, Box
    from chunkmirage.neuroglancer import source_url
    from chunkmirage.server import DatasetRegistry
    from chunkmirage.sources.base import MultiscaleSource, Source
except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
    raise ImportError("`liconn-err serve` needs chunkmirage: uv sync --extra serve") from exc


class QCSource(Source):
    """One score volume of a `QCVolume` as a chunkmirage source (single level, world-placed)."""

    def __init__(self, volume: QCVolume, channel: str, chunk_shape: tuple[int, int, int] = (64, 64, 64)):
        g = volume.grid
        self._volume = volume
        self._channel = channel
        self._info = ArrayInfo(
            shape=g.shape,
            dtype=np.float32,
            chunk_shape=tuple(min(c, s) for c, s in zip(chunk_shape, g.shape, strict=True)),
            voxel_size=g.cell,
            units=("micrometer",) * 3,
            axes=("z", "y", "x"),
            translation=g.origin,
        )
        config = json.dumps(asdict(volume.detect_config), sort_keys=True)
        self._key = f"liconn-qc:{hashlib.sha1(f'{volume.out.resolve()}|{channel}|{config}'.encode()).hexdigest()[:12]}"

    @property
    def info(self) -> ArrayInfo:
        return self._info

    def read(self, box: Box) -> np.ndarray:
        return self._volume.fill(self._channel, box.start, box.stop)

    def cache_key(self) -> str:
        return self._key


def build_registry(volume: QCVolume) -> DatasetRegistry:
    registry = DatasetRegistry()
    for channel in CHANNELS:
        source = MultiscaleSource([QCSource(volume, channel)], name=channel)
        registry.add(channel, Pipeline(source, cache=registry.cache))
    return registry


def overlay_layers(registry: DatasetRegistry, base_url: str, shape: tuple[int, ...] = ()) -> dict[str, dict]:
    """Neuroglancer image layer per served score volume, keyed by volume (`qc.CHANNELS` order), volume-rendered
    at full resolution for a grid of `shape` cells."""
    layers = {}
    samples = depth_samples(shape) if shape else 64
    for channel in CHANNELS:
        src = source_url(base_url, channel, "zarr3", "zarr3", registry.get(channel).digest())
        floor, cap = DISPLAY[channel]
        layers[channel] = overlay_layer(
            LABELS[channel], src, floor, cap, COLORS[channel], visible=channel == "blur", depth_samples=samples
        )
    return layers


def create_qc_app(out: str | Path, public_url: str, detect_config: DetectConfig | None = None):
    """chunkmirage app serving the score volumes of `out`, the report at `/report` and, at `/neuroglancer`,
    a redirect to one Neuroglancer view of the whole sample (its state is too long to print).

    Both pages come from one `report.prepare` run that shares the served volume's per-patch scores; `app.state.
    pages()` builds them (`warm` does, at start-up), and requests made meanwhile wait for that build."""
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import FileResponse, HTMLResponse

    volume = QCVolume(out, detect_config)
    registry = build_registry(volume)
    app = create_app(registry, public_url=public_url, allow_edit=False)
    overlay = overlay_layers(registry, public_url, volume.grid.shape)
    lock = threading.Lock()

    @lru_cache(maxsize=1)
    def _pages() -> tuple[str, str | None, str | None]:
        rep = prepare(out, detect_config, volume=volume)
        pictures = Path(out) / PICTURES / "pictures.json"  # written by `report`; matched to issues by event key
        if pictures.exists():
            rep["result"]["pictures"] = json.loads(pictures.read_text())
        if (gaps := pictures.with_name("picture_gaps.json")).exists():
            rep["result"]["picture_gaps"] = json.loads(gaps.read_text())
        return (
            report_html(out, overlay, prepared=rep),
            overview_url(out, overlay, prepared=rep),
            overview_url(out, overlay, prepared=rep, colour_tiles=True),
        )

    def pages() -> tuple[str, str | None, str | None]:
        with lock:  # one build; concurrent requests wait for it
            return _pages()

    def page() -> str:
        return pages()[0]

    def viewer(colour: bool = False) -> str | None:
        return pages()[2 if colour else 1]

    app.state.pages = pages

    async def report(request):
        return HTMLResponse(await run_in_threadpool(page))

    async def neuroglancer(request):  # ?colour=1: BigDataViewer-style tile colours
        colour = request.query_params.get("colour", "") not in ("", "0", "false", "no")
        url = await run_in_threadpool(viewer, colour)
        if url is None:
            return HTMLResponse("No stack of this dataset has a data link (see docs/data.md).", status_code=404)
        target = json.dumps(url).replace("</", "<\\/")
        return HTMLResponse(f"<!doctype html><meta charset=utf-8><script>location.replace({target})</script>")

    async def picture(request):  # report.html refers to them as thumbs/<name>, next to it
        name = Path(request.path_params["name"]).name
        path = Path(out) / PICTURES / name
        if not name.endswith(".png") or not path.is_file():
            return HTMLResponse("not found", status_code=404)
        return FileResponse(path, media_type="image/png")

    app.add_route("/report", report)
    app.add_route(f"/{PICTURES}/{{name}}", picture)
    app.add_route("/neuroglancer", neuroglancer)
    return app, volume, overlay


def warm(volume: QCVolume, log: Callable[[str], None] = print, pages: Callable[[], object] | None = None) -> None:
    """Build the report pages (`pages`, which scores the tiles with blur events), then score the remaining
    tiles, so the first page load and the first views are fast."""
    if pages is not None:
        pages()
        log("report ready")
    for setup in volume.setups:
        volume.tile_scores(setup)
    log(f"scores ready for {len(volume.setups)} stacks")


def run_server(
    out: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int | None = None,
    https: bool = True,
    cert: str | None = None,
    key: str | None = None,
    public_url: str | None = None,
    detect_config: DetectConfig | None = None,
    log: Callable[[str], None] = print,
) -> None:
    import uvicorn
    from chunkmirage.netutil import free_port, serving_address

    if port is None:
        port = free_port(host, 8000)
    address, ssl = serving_address(host, port, https=https, cert=cert, key=key)
    base = (public_url or address).rstrip("/")
    app, volume, overlay = create_qc_app(out, base, detect_config)
    threading.Thread(target=warm, args=(volume, log, app.state.pages), daemon=True).start()
    log(f"report:       {base}/report")
    log(f"neuroglancer: {base}/neuroglancer   (?colour=1 colours stacks BigDataViewer-style)")
    if https and not (cert and key):
        log(
            f"https:        self-signed certificate ({ssl['ssl_certfile']}). Each browser must trust it once: "
            f"open {base}/ and accept the warning, then open the report."
        )
    uvicorn.run(app, host=host, port=port, log_level="warning", **ssl)
