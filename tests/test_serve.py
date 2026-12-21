import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest
from conftest import DETECT_CFG as CFG

pytest.importorskip("chunkmirage")
from chunkmirage.core import Box  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from liconn_err import links  # noqa: E402
from liconn_err.qc import CHANNELS  # noqa: E402
from liconn_err.serve import create_qc_app  # noqa: E402


@pytest.fixture(scope="module")
def served(analyzed):
    xml, out = analyzed
    with pytest.MonkeyPatch.context() as mp:
        # A data link for the test dataset, so the pages (built once, then cached) carry tile layers.
        mp.setenv(links.DATA_LINKS_ENV, f"{Path(xml).parent}=test-share")
        app, volume, overlay = create_qc_app(out, "http://testserver", CFG)
        yield TestClient(app), app, volume, overlay


def test_every_volume_is_served_world_placed(served):
    client, _, volume, _ = served
    for channel in CHANNELS:
        meta = client.get(f"/{channel}/zarr3/zarr.json").json()
        (dataset,) = meta["attributes"]["ome"]["multiscales"][0]["datasets"]
        transforms = {t["type"]: t for t in dataset["coordinateTransformations"]}
        assert transforms["scale"]["scale"] == list(volume.grid.cell)
        assert "translation" not in transforms or transforms["translation"]["translation"] == list(volume.grid.origin)


def test_served_chunks_match_the_volume(served):
    _, app, volume, _ = served
    pipeline = app.state.registry.get("blur")
    box = Box((0, 0, 0), volume.grid.shape)
    np.testing.assert_array_equal(pipeline.read(0, box), volume.fill("blur", box.start, box.stop))


def test_overlay_layers_point_at_this_server(served):
    _, _, _, overlay = served
    assert list(overlay) == list(CHANNELS) and overlay["blur"]["name"] == "QC: less fine detail, by patch"
    assert all(layer["source"].startswith("zarr3://http://testserver/") for layer in overlay.values())
    assert [layer.get("visible", True) for layer in overlay.values()] == [True] + [False] * (len(CHANNELS) - 1)
    assert "emitTransparent" in overlay["blur"]["shader"]


def test_report_page_includes_overlays(served):
    client, *_ = served
    res = client.get("/report")
    assert res.status_code == 200
    assert "QC: less fine detail, by patch" in res.text and "zarr3://http://testserver/blur/@" in res.text


def test_report_reuses_the_served_scores(analyzed, served, monkeypatch):
    _, out = analyzed
    _, _, volume, _ = served
    import liconn_err.report as report_mod

    monkeypatch.setattr(report_mod, "QCVolume", lambda *a, **k: pytest.fail("the report must use the served volume"))
    rep = report_mod.prepare(out, CFG, volume=volume)
    blur = [e for e in rep["result"]["events"] if e["kind"] == "blur"]
    assert blur and all(e["focus_xy"] and e["focus_box"] for e in blur)
    assert set(volume._scores) >= {e["setup"] for e in blur}


def test_neuroglancer_redirects_to_one_view_of_the_sample(served):
    client, _, volume, _ = served
    res = client.get("/neuroglancer")
    assert res.status_code == 200
    target = json.loads(res.text.split("location.replace(", 1)[1].rsplit(")", 1)[0])
    state = json.loads(unquote(target.split("#!", 1)[1]))
    names = [layer["name"] for layer in state["layers"]]
    assert "QC: less fine detail, by patch" in names and any(name.endswith(" flagged ranges") for name in names)
    assert any("test-share" in json.dumps(layer.get("source")) for layer in state["layers"])
    # 3D panel: the visible overlay as a volume-rendered cloud, without the cross-section planes in front of it.
    blur = next(layer for layer in state["layers"] if layer["name"] == "QC: less fine detail, by patch")
    assert blur["volumeRendering"] == "max" and state["showSlices"] is False and state["projectionScale"] > 0
    # Full 3D resolution: a ray along the volume's longest side samples every cell.
    assert blur["volumeRenderingDepthSamples"] >= max(volume.grid.shape)
    # ?colour=1: BigDataViewer-style tile colours, one additive layer per colour class.
    res = client.get("/neuroglancer?colour=1")
    target = json.loads(res.text.split("location.replace(", 1)[1].rsplit(")", 1)[0])
    coloured = json.loads(unquote(target.split("#!", 1)[1]))
    tiles = [layer for layer in coloured["layers"] if layer["name"].startswith("stacks: ")]
    assert tiles and all(layer["blend"] == "additive" for layer in tiles)
    assert "QC: less fine detail, by patch" in [layer["name"] for layer in coloured["layers"]]
