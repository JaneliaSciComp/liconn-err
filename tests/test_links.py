import json
import urllib.parse

import pytest
from conftest import SCOPE, SCOPE_KEY

from liconn_err.links import (
    Layer,
    box_annotation_layer,
    fileglancer_browse_url,
    fileglancer_url,
    neuroglancer_source,
    neuroglancer_url,
    overlay_layer,
    tiles_layer,
)

MS = SCOPE
BASE = f"https://fileglancer.int.janelia.org/files/{SCOPE_KEY}"


@pytest.fixture(autouse=True)
def _scope(scope_config):
    pass


def state(url: str) -> dict:
    return json.loads(urllib.parse.unquote(url.split("#!", 1)[1]))


def test_fileglancer_url_keeps_absolute_path_after_key():
    assert fileglancer_url(MS) == BASE + MS
    assert fileglancer_url(f"{MS}/20260101_MouseA/x.zarr") == f"{BASE}{MS}/20260101_MouseA/x.zarr"


@pytest.mark.parametrize("path", ["/data/lab/Other/a", "/data/lab/ScopeOther", "/elsewhere/x"])
def test_paths_outside_the_data_link_are_rejected(path):
    with pytest.raises(ValueError, match="no known Fileglancer"):
        fileglancer_url(path)


def test_relative_path_is_rejected():
    with pytest.raises(ValueError, match="absolute"):
        fileglancer_url("relative/path")


def test_neuroglancer_source_scheme():
    assert neuroglancer_source(f"{MS}/a.zarr") == f"zarr://{BASE}{MS}/a.zarr"
    assert neuroglancer_source(f"{MS}/a.n5", "n5").startswith("n5://https://")


def test_neuroglancer_state_places_tiles_by_offset():
    url = neuroglancer_url(
        [
            Layer("124", "zarr://https://x/a.zarr", offset_xyz=(10.0, 20.0, 30.0)),
            Layer("raw", "zarr://https://x/b.zarr"),
        ],
        position_xyz=(1, 2, 3),
        combine=False,
    )
    s = state(url)
    assert url.startswith("https://neuroglancer-demo.appspot.com/#!")
    assert s["dimensions"] == {"x": [1e-6, "m"], "y": [1e-6, "m"], "z": [1e-6, "m"]}
    assert s["position"] == [1.0, 2.0, 3.0]
    placed, plain = s["layers"]
    assert placed["source"]["transform"]["matrix"] == [[1, 0, 0, 30.0], [0, 1, 0, 20.0], [0, 0, 1, 10.0]]
    assert list(placed["source"]["transform"]["outputDimensions"]) == ["z", "y", "x"]
    assert plain["source"] == "zarr://https://x/b.zarr"


def test_neuroglancer_url_requires_layers():
    with pytest.raises(ValueError, match="at least one layer"):
        neuroglancer_url([])


def test_contrast_sets_shader_range():
    layer = Layer("124", "zarr://https://x/a.zarr", contrast=(250.0, 900.0)).to_dict()
    assert "invlerp normalized" in layer["shader"]
    assert layer["shaderControls"]["normalized"]["range"] == [250.0, 900.0]
    assert "shader" not in Layer("raw", "zarr://https://x/b.zarr").to_dict()


def test_overlay_layer_is_transparent_below_floor():
    layer = overlay_layer("QC: blur", "zarr3://https://h/blur/zarr3", 1.5, 8.0, "#d95926", visible=False)
    assert layer["visible"] is False and layer["type"] == "image"
    assert "range=[1.5, 8.0]" in layer["shader"] and "emitTransparent" in layer["shader"]
    assert "emitIntensity(v)" in layer["shader"] and layer["volumeRendering"] == "max"  # 3D: highest score per ray
    assert "#d95926" in layer["shader"]


def test_readout_layer_is_on_but_draws_nothing():
    from liconn_err.links import readout_layer

    layer = overlay_layer("QC: blur", "zarr3://https://h/blur/zarr3", 1.5, 8.0, "#d95926", visible=False)
    read = readout_layer(layer)
    # Neuroglancer reads out only the layers that are on: on, but transparent and without a 3D cloud.
    assert read.get("visible", True) and read["shaderControls"]["opacity"] == 0
    assert "volumeRendering" not in read and read["shader"] == layer["shader"] and layer["volumeRendering"] == "max"


def test_box_annotations_and_extra_layers_in_state():
    boxes = [{"id": 3, "box": [0, 1, 2, 10, 11, 12], "description": "blur"}]
    ann = box_annotation_layer("blur events", boxes, "#3987e5")
    (a,) = ann["annotations"]
    assert (
        a["type"] == "axis_aligned_bounding_box"
        and a["pointA"] == [0.0, 1.0, 2.0]
        and a["pointB"] == [10.0, 11.0, 12.0]
    )
    assert ann["source"]["url"] == "local://annotations"
    s = state(neuroglancer_url([Layer("t", "zarr://https://x/a.zarr")], extra_layers=[ann]))
    assert [layer["type"] for layer in s["layers"]] == ["image", "annotation"]


def test_fileglancer_browse_url_opens_the_file_browser():
    tile = f"{MS}/20260101_MouseA/intensity_correct/dataset.ome.zarr/s124-t0.zarr"
    assert fileglancer_browse_url(tile) == (
        "https://fileglancer.int.janelia.org/browse/data_lab/Scope/"
        "20260101_MouseA/intensity_correct/dataset.ome.zarr/s124-t0.zarr"
    )
    assert fileglancer_browse_url("/data/lab") == "https://fileglancer.int.janelia.org/browse/data_lab"
    assert fileglancer_browse_url("/data/lab/a b").endswith("/data_lab/a%20b")
    with pytest.raises(ValueError):
        fileglancer_browse_url("/elsewhere/x")


def test_tiles_layer_combines_tiles_with_median_contrast():
    tiles = [
        Layer(f"t{i}", f"zarr://https://h/{i}.zarr", offset_xyz=(i * 100.0, 0.0, 0.0), contrast=(lo, hi))
        for i, (lo, hi) in enumerate([(100, 900), (120, 1000), (90, 800)])
    ]
    layer = tiles_layer(tiles)
    assert layer["name"] == "stacks" and len(layer["source"]) == 3
    assert layer["source"][1]["transform"]["matrix"][2][3] == 100.0
    assert layer["shaderControls"]["normalized"]["range"] == [100.0, 900.0]
    state = json.loads(urllib.parse.unquote(neuroglancer_url(tiles, extra_layers=[{"name": "x"}]).split("#!")[1]))
    # The first tile on top of the others, all opaque, so overlaps show its data rather than a mix.
    assert [layer["name"] for layer in state["layers"]] == ["nearby stacks", "stack t0", "x"]
    assert len(state["layers"][0]["source"]) == 2 and state["layers"][1]["source"]["url"].endswith("/0.zarr")
    assert state["layers"][0]["opacity"] == state["layers"][1]["opacity"] == 1.0
    single = json.loads(urllib.parse.unquote(neuroglancer_url(tiles[:1]).split("#!")[1]))
    assert single["layers"][0]["name"] == "t0"


def test_data_links_from_the_environment(monkeypatch):
    from liconn_err.links import DATA_LINKS_ENV, data_links, fileglancer_url

    monkeypatch.setenv(DATA_LINKS_ENV, "/data/home/me/=k1; /data/other=k2 ;bad")
    links = data_links()
    assert links["/data/home/me"] == "k1" and links["/data/other"] == "k2" and "bad" not in links
    assert links[SCOPE] == SCOPE_KEY  # the config file's stay
    assert fileglancer_url("/data/home/me/run/a.json").endswith("/files/k1/data/home/me/run/a.json")


def test_tile_colouring_is_a_checkerboard_with_additive_layers():
    from liconn_err.links import TILE_COLOURS, coloured_tile_layers, grid_classes, grid_indices

    # A 3 x 2 grid of 4096 x 2560 tiles, 10% overlap, stitched offsets off by a few px.
    offsets = [(c * 3700.0 + (r * 3 + c) % 5, r * 2300.0 + (c * 2) % 4) for r in range(2) for c in range(3)]
    assert grid_indices([o[0] for o in offsets], 4096) == [0, 1, 2, 0, 1, 2]
    assert grid_indices([o[1] for o in offsets], 2560) == [0, 0, 0, 1, 1, 1]
    classes = grid_classes(offsets, (4096, 2560))
    assert classes == [0, 1, 0, 2, 3, 2]  # every neighbour, diagonals included, differs
    layers = [
        Layer(f"t{i}", f"zarr://https://h/{i}.zarr", offset_xyz=(*o, 0.0), contrast=(100, 900))
        for i, o in enumerate(offsets)
    ]
    coloured = coloured_tile_layers(layers, {f"t{i}": k for i, k in enumerate(classes)})
    assert [layer["name"] for layer in coloured] == [f"stacks: {name}" for name, _ in TILE_COLOURS]
    assert all(layer["blend"] == "additive" and layer["opacity"] == 1.0 for layer in coloured)
    assert [len(layer["source"]) for layer in coloured] == [2, 1, 2, 1]
    assert all(TILE_COLOURS[k][1] in layer["shader"] for k, layer in enumerate(coloured))
    state = json.loads(
        urllib.parse.unquote(
            neuroglancer_url(layers, colour_classes={f"t{i}": k for i, k in enumerate(classes)}).split("#!")[1]
        )
    )
    assert [layer["name"] for layer in state["layers"]] == [layer["name"] for layer in coloured]


def test_time_channel_sources_get_a_transform_of_their_rank():
    # Neuroglancer ignores a 3D transform on a (t, c, z, y, x) source and draws it at the origin.
    src = Layer("122", "zarr://https://x/a.zarr", offset_xyz=(10.0, 20.0, 30.0), lead_axes=("t", "c")).to_dict()
    tf = src["source"]["transform"]
    assert list(tf["outputDimensions"]) == ["t'", "c'", "z", "y", "x"]
    assert tf["matrix"] == [
        [1, 0, 0, 0, 0, 0.0],
        [0, 1, 0, 0, 0, 0.0],
        [0, 0, 1, 0, 0, 30.0],
        [0, 0, 0, 1, 0, 20.0],
        [0, 0, 0, 0, 1, 10.0],
    ]
    plain = Layer("1", "zarr://https://x/b.zarr", offset_xyz=(10.0, 20.0, 30.0)).to_dict()["source"]["transform"]
    assert plain["matrix"] == [[1, 0, 0, 30.0], [0, 1, 0, 20.0], [0, 0, 1, 10.0]]
