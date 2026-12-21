import json
import re
import urllib.parse
from pathlib import Path

import numpy as np
import pytest
from conftest import DETECT_CFG as CFG
from typer.testing import CliRunner

from liconn_err import report as report_mod
from liconn_err.cli import app
from liconn_err.dataset import Dataset, Tile
from liconn_err.detect import EVENT_KINDS
from liconn_err.qc import CHANNELS
from liconn_err.run import load_metrics, metrics_path


def _page_data(page: str) -> dict:
    """The DATA object embedded in report.html."""
    return json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0].replace("<\\/", "</"))


def test_metrics_written_per_tile(analyzed):
    _, out = analyzed
    for s in (100, 101, 102):
        m = load_metrics(metrics_path(out, s))
        assert m["z"].size == 160
        assert json.loads((out / "metrics" / f"tile_{s}.json").read_text())["level"] == 0


def test_report_attributes_stripe_focus_and_jitter(analyzed):
    _, out = analyzed
    result = report_mod.build_report(out, detect_config=CFG)
    events = result["events"]

    def find(kind, setup, z):
        return [
            e for e in events if e["kind"] == kind and e["setup"] == setup and e["z_start"] - 3 <= z <= e["z_stop"] + 3
        ]

    for s in (100, 101, 102):
        (stripe,) = find("blur", s, 75)
        assert stripe["scope"] == "sample-wide"
        assert "sample preparation" in stripe["likely_source"]
    (focus,) = find("blur", 102, 130)
    assert focus["scope"] == "tile-local"
    assert "focus" in focus["likely_source"]
    (jit,) = find("jitter", 100, 40)
    assert jit["scope"] == "tile-local"
    assert jit["detail"]["max_shift_px"] > 4
    # The whole image moved, tissue and all (planted on the whole slice) ...
    assert jit["detail"]["moving_frac"] <= CFG.jitter_max_moving
    # ... so it has no worst spot: its jumps look at the middle of the stack's tissue, from further out.
    assert jit["focus_xy"] is None
    x0, y0, _, x1, y1, _ = jit["box"]
    x, y = jit["view_xy"]
    assert x0 <= x <= x1 and y0 <= y <= y1
    scale = _page_data((out / "report.html").read_text())["scale"]
    assert scale["whole"] == report_mod.WHOLE_SCALE == 2 * scale["detail"]

    for name in ("events.json", "summary.md", "report.html"):
        assert (out / name).stat().st_size > 0
    html = (out / "report.html").read_text()
    assert "__DATA__" not in html and "blur_cross" in html
    assert "function makeTour(" in html and "__TOUR_" not in html and ".tour-card" in html
    assert (out / "scores" / "tile_100.csv").exists()


def test_cli_report_and_link(analyzed, scope_config):
    _, out = analyzed
    runner = CliRunner()
    res = runner.invoke(app, ["report", str(out)])
    assert res.exit_code == 0, res.output
    assert "flagged ranges," in res.output and "stack outliers" in res.output
    res = runner.invoke(app, ["link", "/data/lab/Scope/x/dataset.ome.zarr/s1-t0.zarr"])
    assert res.exit_code == 0 and "fileglancer.int.janelia.org" in res.output


def test_report_embeds_contrast_adjusted_layers(analyzed):
    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG)
    page = (out / "report.html").read_text()
    data = _page_data(page)
    assert data["view_tiles"] >= 9 and all(len(t["offset"]) == 3 and len(t["size"]) == 3 for t in data["tiles"])
    assert 'id="ng"' in page
    # Fileglancer is an internal host: Chrome blocks the embedded (cross-origin) viewer unless delegated.
    assert "local-network-access" in page.split('id="ng"', 1)[1].split(">", 1)[0]
    # Synthetic tiles are not under a Fileglancer data link, so no layer is produced; contrast is still computed.
    lo, hi = report_mod.tile_contrast(load_metrics(metrics_path(out, 100)), np.ones(160, bool))
    assert 0 < lo < hi


def test_events_carry_world_boxes_and_annotations(analyzed):
    _, out = analyzed
    result = report_mod.build_report(out, detect_config=CFG)
    e = next(e for e in result["events"] if e["kind"] == "blur" and e["setup"] == 102 and e["z_start"] > 100)
    x0, y0, z0, x1, y1, z1 = e["box"]
    assert (x0, x1, y0, y1) == (224.0, 352.0, 0.0, 128.0) and z0 == e["z_start"] and z1 == e["z_stop"] + 1
    layers = report_mod.annotation_layers(result["events"])
    assert {layer["name"] for layer in layers} >= {"less fine detail flagged ranges", "sideways shift flagged ranges"}
    page = (out / "report.html").read_text()
    data = _page_data(page)
    assert data["overlay"] == {} and set(data["annotations"]) >= {"blur", "jitter"}
    # Every heatmap panel switches on the volume with its own values; event kinds switch on existing volumes.
    assert {p["key"] for p in data["panels"]} == set(data["panel_channel"])
    assert set(data["panel_channel"].values()) <= set(CHANNELS)
    assert {c for cs in data["focus"].values() for c in cs} <= set(CHANNELS)


def test_every_panel_event_kind_and_finding_explains_how_it_is_computed(analyzed):
    _, out = analyzed
    result = report_mod.build_report(out, detect_config=CFG)
    how = report_mod.how_texts(result["detect_config"], result["attribution_config"])
    keys = {p[0] for p in report_mod.PANELS} | set(EVENT_KINDS) | {"tile_blur", "tile_z_step"}
    assert keys <= set(how) and all(len(how[k]) > 40 for k in keys)
    assert f"over {CFG.short_window} and {CFG.long_window} slices" in how["blur"]  # this run's thresholds
    page = (out / "report.html").read_text()
    assert 'data-how="${esc(key)}"' in page and '"how":{' in page


def _event(kind, scope, setup, gz, severity, detail=None, evidence=None):
    return {
        "kind": kind,
        "scope": scope,
        "setup": setup,
        "severity": severity,
        "z_start": gz[0],
        "z_stop": gz[1],
        "peak_z": gz[0],
        "detail": detail or {},
        "likely_source": f"{kind} {scope}",
        "evidence": {"global_z": list(gz), **(evidence or {})},
    }


def test_group_issues_merges_one_problem_seen_in_many_tiles():
    events = [
        _event("blur", "sample-wide", 1, (100, 300), 9.0),
        _event("blur", "sample-wide", 2, (120, 320), 12.0),
        _event("blur", "sample-wide", 3, (310, 330), 5.0),  # within the gap of the others
        _event("blur", "sample-wide", 4, (900, 950), 6.0),  # another stripe
        _event("blur", "tile-local", 5, (10, 12), 7.0),
        _event("blur", "tile-local", 6, (2000, 2004), 4.5),  # tile-local events: one problem per tile
        _event("blur", "tile-local", 6, (2300, 2310), 4.2),  # the same tile's ranges of a kind go together
        _event("jitter", "tile-local", 5, (40, 40), 8.0),
    ]
    events[2]["detail"] = {"detail_rel": 0.3}  # the worst-looking, though not the highest score
    issues = report_mod.group_issues(events)
    assert sorted((i["kind"], i["scope"], len(i["events"])) for i in issues) == [
        ("blur", "sample-wide", 1),
        ("blur", "sample-wide", 3),
        ("blur", "tile-local", 1),
        ("blur", "tile-local", 2),
        ("jitter", "tile-local", 1),
    ]
    stripe = issues[0]
    assert stripe["tiles"] == [1, 2, 3] and stripe["global_z"] == [100, 330] and stripe["severity"] == 12.0
    assert (stripe["worst"], stripe["top"], stripe["bottom"]) == (2, 0, 2)
    assert stripe["tier"] == "major" and stripe["reason"].startswith("fine detail 30% of normal · obvious")


def test_issues_are_ranked_by_how_bad_they_look_not_by_score():
    events = [
        _event("blur", "sample-wide", 1, (100, 300), 9.0, {"detail_rel": 0.85}),  # subtle, however wide
        _event("blur", "tile-local", 2, (10, 49), 5.0, {"detail_rel": 0.3}),  # obvious over 40 slices
        _event("z_step", "tile-local", 3, (500, 500), 25.0, {"dz_rel": 1.5}),  # a huge score for a modest change
        _event("unrelated_frame", "sample-wide", 4, (0, 0), 1.0, {"stack_end": "first"}),
        _event("blur", "regional", 5, (900, 980), 18.0, {"detail_rel": 0.1}, {"at_surface": "bottom"}),
    ]
    issues = report_mod.group_issues(events)
    assert [(i["kind"], i["tier"]) for i in issues] == [
        ("blur", "major"),
        ("unrelated_frame", "minor"),
        ("z_step", "minor"),
        ("blur", "note"),
        ("blur", "unjudged"),
    ]
    assert issues[-1].get("surface") == "bottom", "the tissue surface is not rated (can't judge) and comes last"
    assert issues[2]["reason"] == "spacing 1.50× the usual · visible up close, 1 slice"
    assert "only each stack's first slice" in issues[1]["reason"]


def test_not_an_error_has_no_tier_and_comes_last():
    events = [
        _event("blur", "tile-local", 1, (10, 49), 5.0, {"detail_rel": 0.3}),  # obvious over 40 slices
        _event("blur", "tile-local", 2, (10, 49), 5.0, {"detail_rel": 0.3}),  # the same, judged tissue
        _event("blur", "sample-wide", 3, (100, 300), 9.0, {"detail_rel": 0.85}),  # faint, however wide
        _event("blur", "tile-local", 4, (10, 19), 5.0, {"detail_rel": 0.7}),  # visible up close, judged tissue
    ]
    for e in (events[1], events[3]):
        e["evidence"] |= {"verdict": "tissue", "verdict_text": "softer-looking tissue, not blur"}
    issues = report_mod.group_issues(events)
    # How bad applies to errors: not an error has no tier, comes last, and among those, the worse-looking first.
    assert [(i["tiles"][0], i["tier"], i.get("looks")) for i in issues] == [
        (1, "major", None), (3, "note", None), (2, None, "major"), (4, None, "minor")
    ]  # fmt: skip
    assert issues[2]["reason"] == "fine detail 30% of normal", "the measurement, without 'obvious'"
    assert report_mod.how_bad(issues[2]) == "not an error" and report_mod.how_bad(issues[0]) == "major"
    summary = report_mod.render_summary({"dataset": "/data/lab/x/dataset.xml", "level": 2, "events": events,
                                         "tile_findings": [], "tiles_analyzed": [1, 2, 3, 4]}, max_events=0)  # fmt: skip
    assert "| not an error | less fine detail |" in summary


def test_report_leads_with_issues(analyzed):
    _, out = analyzed
    result = report_mod.build_report(out, detect_config=CFG)
    data = _page_data((out / "report.html").read_text())
    stripe = data["issues"][0]
    assert stripe["scope"] == "sample-wide" and stripe["kind"] == "blur" and stripe["tiles"] == [100, 101, 102]
    assert all(0 <= i < len(data["events"]) for iss in data["issues"] for i in iss["events"])
    assert data["kinds"] == list(EVENT_KINDS)
    assert "## Problems" in (out / "summary.md").read_text()
    assert len(data["issues"]) < len(result["events"])
    # Problems are P1, P2, ... in summary.md too, each a link that opens the report there.
    assert "| [P1](report.html#problem=1) | minor | less fine detail (3 flagged ranges)" in (out / "summary.md").read_text()


def test_the_page_tells_an_assistant_what_it_shows_and_how_to_show_a_place(analyzed):
    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG, volumes=False, pictures=False, evidence=False)
    page = (out / "report.html").read_text()
    start = page.index('<section id="for-assistants"')
    notes = page[start : page.index("</section>", start)]
    assert start < page.index('<div class="viz-root">'), "first in the page's text"
    data = _page_data(page)
    assert f"{len(data['issues'])} problems, {len(data['events'])} flagged ranges" in notes
    assert "neighbours have it too (the neighbouring stack is just as soft" in notes  # the words
    assert "#problem=3 shows problem P3" in notes and "#range=31" in notes  # how to show a place
    first = re.search(r'<li><a href="#problem=1">P1</a>: ([^<]*)</li>', notes)
    assert (
        first
        and first[1].startswith("less fine detail · minor · fine detail 60% of normal")
        and "3 of 3 stacks (most stacks at this depth)" in first[1]
    )
    # The page reads its hash to open there, and writes it back.
    assert "function goToHash()" in page and 'addEventListener("hashchange", goToHash)' in page
    # Ask Claude: the shared chat, its libraries at exact versions, the report's tools, and what Claude is told.
    assert "function makeChat(" in page and "__CHAT_" not in page and 'makeChat(document.getElementById("ask")' in page
    assert re.search(r"deep-chat@\d+\.\d+\.\d+/", page) and re.search(r"@anthropic-ai/sdk@\d+\.\d+\.\d+/", page)
    for tool in (
        "find_problems",
        "get_problem",
        "find_ranges",
        "stack_scores",
        "show",
        "filter_problems",
        "zoom_charts",
    ):
        assert f'name: "{tool}"' in page and f'name === "{tool}"' in page, tool
    # Other datasets: the index's tools (chat.js, shared with the index), under their own name for the search.
    assert "function indexTools(" in page and 'find: "find_problems_everywhere"' in page
    # It is told the page's filters, searches within them, and can go back to the index.
    assert "function pageFilters()" in page and "ignore_page_filters" in page and 'name: "open_index"' in page
    assert data["assistant"]["words"] == report_mod.ASSISTANT_WORDS and data["assistant"]["about"] in notes


def test_page_has_depth_zoom_colour_ranges_and_viewer_switches(analyzed):
    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG)
    page = (out / "report.html").read_text()
    for control in (
        'id="zoombar"',
        'id="nav"',
        "data-lim",
        "setView(",
        '"neighbours"',
        '"closeup"',
        '"colour"',
        "colouredTileLayers(",
        "resetView(",
        "setFocusTile(",
        'id="stepper"',
        'id="filters"',
        "applyFilters(",
        'id="step-to"',
        "goStep(",
    ):
        assert control in page, control


def test_blur_events_say_how_much_detail_is_lost_and_where(analyzed):
    _, out = analyzed
    result = report_mod.build_report(out, detect_config=CFG)
    blur = [e for e in result["events"] if e["kind"] == "blur"]
    stripe = [e for e in blur if 60 <= e["peak_z"] <= 90]
    assert stripe and all(e["detail"]["detail_rel"] < 0.8 for e in stripe)  # the injected stripe loses fine detail
    for e in blur:
        x0, y0, _, x1, y1, _ = e["box"]
        x, y = e["focus_xy"]  # the blurriest patch, inside the tile's footprint
        assert x0 <= x <= x1 and y0 <= y <= y1
        fx0, fy0, fx1, fy1 = e["focus_box"]  # the blurry region around it, which jumps keep in view
        assert x0 <= fx0 <= x <= fx1 <= x1 and y0 <= fy0 <= y <= fy1 <= y1
    # The stripe covers the whole tile, so its region is the tile's footprint.
    assert any(e["focus_box"] == [e["box"][0], e["box"][1], e["box"][3], e["box"][4]] for e in stripe)


def test_balance_chart_names_a_typical_tile_per_depth(analyzed):
    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG)
    data = _page_data((out / "report.html").read_text())
    fp = data["field_profile"]
    for axis in ("left_right", "top_bottom"):
        assert len(fp["typical"][axis]) == len(fp[axis])
        for pick, median in zip(fp["typical"][axis], fp[axis], strict=True):
            assert (pick is None) == (median is None)
            if pick:
                assert 0 <= pick[0] < len(data["tiles"]) and pick[1] > 0
    assert data["short_window"] == CFG.short_window and len(data["view3d"]["orientation"]) == 4
    assert [c[0] for c in data["tile_colours"]] == ["magenta", "green", "orange", "azure"]
    # Heatmap rows follow the tile grid: the three test tiles sit in one row, in x order.
    assert [t["setup"] for t in data["tiles"]] == sorted(t["setup"] for t in data["tiles"])


def test_event_links_zoom_in_on_the_worst_spot():
    tile = Tile(1, "t1", (4096, 2560, 100), (0.157, 0.157, 1.0), np.eye(4), "bdv.multimg.zarr", Path("/x/t1.zarr"))
    ds = Dataset(Path("/x/dataset.xml"), {1: tile})
    layer = report_mod.Layer("t1", "zarr://https://h/t1.zarr", offset_xyz=(0.0, 0.0, 0.0))
    url = report_mod.location_link(ds, {1: layer}, 1, 50.0, xy=[100.0, 200.0])
    state = json.loads(urllib.parse.unquote(url.split("#!")[1]))
    assert state["position"] == [100.0, 200.0, 50.0]
    assert state["crossSectionScale"] == report_mod.DETAIL_SCALE


def test_one_sided_needs_most_tiles_to_agree():
    def ev(lr, usual):
        field = {"left_right": lr, "top_bottom": 1.0, "left_right_usual": usual, "top_bottom_usual": 1.0}
        return {"detail": {"field": field}}

    stripe = [ev(2.4, 1.2), ev(2.6, 1.1), ev(2.2, 1.3), ev(0.9, 1.0)]
    assert report_mod.one_sided(stripe) == {
        "axis": "x", "sharper": "low x", "softer": "high x", "ratio": 2.3, "usual": 1.15, "tiles": 3, "of": 4,
    }  # fmt: skip
    assert report_mod.one_sided([ev(1.3, 1.2), ev(1.1, 1.2), ev(1.2, 1.2)]) is None  # as usual
    assert report_mod.one_sided([ev(2.4, 1.0), ev(0.4, 1.0), ev(2.4, 1.0), ev(0.4, 1.0)]) is None  # no agreement


def test_report_links_written_volumes_through_a_data_link(analyzed, monkeypatch):
    import os

    from liconn_err.links import DATA_LINKS_ENV
    from liconn_err.qc import CHANNELS

    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG, volumes=False)
    assert _page_data((out / "report.html").read_text())["overlay"] == {}  # nothing written, nothing linked
    report_mod.build_report(out, detect_config=CFG)  # written, but no data link covers the test directory
    assert (out / "volumes" / "blur.ome.zarr" / "zarr.json").exists()
    assert _page_data((out / "report.html").read_text())["overlay"] == {}
    monkeypatch.setenv(DATA_LINKS_ENV, f"{os.path.abspath(out)}=test-key")
    report_mod.build_report(out, detect_config=CFG)
    overlay = _page_data((out / "report.html").read_text())["overlay"]
    assert list(overlay) == list(CHANNELS)
    assert (
        overlay["blur"]["source"]
        == f"zarr3://https://fileglancer.int.janelia.org/files/test-key{os.path.abspath(out)}/volumes/blur.ome.zarr"
    )
    assert overlay["blur"]["volumeRendering"] == "max" and overlay["blur"].get("visible", True)


def test_flagged_range_volume_numbers_ranges_as_the_table(analyzed, monkeypatch):
    import os

    import tensorstore as ts

    from liconn_err.links import DATA_LINKS_ENV
    from liconn_err.qc import QCVolume, flagged_properties_path, volume_path

    _, out = analyzed
    monkeypatch.setenv(DATA_LINKS_ENV, f"{os.path.abspath(out)}=test-key")
    report_mod.build_report(out, detect_config=CFG, pictures=False, evidence=False)
    data = _page_data((out / "report.html").read_text())
    steps, events = data["steps"], data["events"]
    assert sorted(i for _, i in steps) == list(range(len(events)))  # every flagged range once
    base = f"https://fileglancer.int.janelia.org/files/test-key{os.path.abspath(out)}/volumes"
    assert data["flagged"]["selectedAlpha"] == 0  # read out, not drawn, unless the page's switch colours it
    assert data["annotations"] == {}  # the other flagged ranges are drawn from this layer, not as boxes
    assert data["viewer_colours"][data["kinds"].index("blur")] == "#d55181"  # as the blur boxes were
    assert data["flagged"]["type"] == "segmentation" and data["flagged"]["source"] == [
        f"zarr3://{base}/flagged.ome.zarr", f"precomputed://{base}/flagged_properties"]  # fmt: skip
    info = json.loads((flagged_properties_path(out) / "info").read_text())
    labels = info["inline"]["properties"][0]["values"]
    assert info["inline"]["ids"] == [str(n) for n in range(1, len(steps) + 1)] and len(labels) == len(steps)
    for n, (_, i) in enumerate(steps, 1):  # number n is the table's # n: the n-th step
        e = events[i]
        assert labels[n - 1].endswith(f"· stack {e['setup']} slices {e['z_start']}–{e['z_stop']}")
    vol = QCVolume(out, CFG)
    ids, _, _ = report_mod.flagged_ranges(vol, events, data["issues"])
    stored = ts.open(
        {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(volume_path(out, "flagged") / "s0")}}
    )
    np.testing.assert_array_equal(stored.result().read().result(), vol.fill_ids(ids, (0, 0, 0), vol.grid.shape))
    _, first = steps[0]
    e = events[first]
    assert ids[e["setup"]][e["peak_z"] - vol.tiles[e["setup"]].z0] == 1  # the worst-looking range is #1 at its peak


def test_one_sided_picture_is_two_crops_of_one_slice_per_row(tmp_path, monkeypatch):
    import zlib

    from liconn_err import preview

    rng = np.random.default_rng(0)
    sharp = rng.normal(500, 100, (192, 300)).astype(np.float32)
    monkeypatch.setattr(preview, "read_slice", lambda ds, setup, z, level: sharp)
    info = preview.sides_picture(None, 1, 2, "x", 10, 400, tmp_path / "p.png")
    raw = (tmp_path / "p.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    size = info["size_px"]
    assert size == 100 and (w, h) == (2 * size + preview.GAP, 2 * size + preview.GAP)  # thirds of 300 px are 100 wide
    idat = raw[raw.index(b"IDAT") + 4 : raw.index(b"IEND") - 8]
    assert len(zlib.decompress(idat)) == h * (w + 1)
    (ly, lx), (hy, hx) = info["corners_yx"][:2]
    assert lx + size <= 100 and hx >= 200  # left crop from the low-x third, right crop from the high-x third


def test_event_pictures_for_the_worst_event_of_each_issue(analyzed, tmp_path):
    import shutil

    _, out = analyzed
    dst = tmp_path / "out"
    shutil.copytree(out, dst)
    report_mod.build_report(dst, detect_config=CFG, volumes=False, evidence=False)
    pics = json.loads((dst / report_mod.PICTURES / "pictures.json").read_text())
    events = [p for p in pics if p["kind"] == "event"]
    assert {p["event_kind"] for p in events} >= {"blur", "jitter"}
    for p in events:
        assert (dst / p["file"]).stat().st_size > 1000 and len(p["panels"]) in (2, 3)
    blur = next(p for p in events if p["event_kind"] == "blur")
    assert "flagged" in blur["panels"][0]
    assert any(w in blur["panels"][1] for w in ("same kind of tissue", "other tissue", "unflagged"))
    # Blur pictures add a side view: a cut down through the worst spot, depth left to right, over the flagged
    # slices and SIDE_MARGIN either side, at true scale, with a band under it marking them.
    from liconn_err.preview import SIDE_BAND, SIDE_MARGIN

    for p in (p for p in events if p["event_kind"] == "blur"):
        side, e = p["side"], next(e for e in result_events(dst) if [e["kind"], e["setup"], e["z_start"]] == p["issue"])
        raw = (dst / side["file"]).read_bytes()
        w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
        assert h == p["size_px"] + SIDE_BAND
        assert abs(w - (side["z1"] - side["z0"] + 1) * side["cols_per_slice"]) <= 1
        assert side["z0"] <= e["z_start"] and side["z1"] >= e["z_stop"]
        assert side["z0"] >= e["z_start"] - SIDE_MARGIN and side["z1"] <= e["z_stop"] + SIDE_MARGIN
    result = json.loads((dst / "events.json").read_text())
    pictured = {tuple(p["issue"]) for p in events} | {tuple(g["issue"]) for g in result["picture_gaps"]}
    assert len(pictured) == len(result["events"]), "every place has a picture or a reason it has none"


def result_events(out):
    return json.loads((out / "events.json").read_text())["events"]


def test_every_problem_gets_its_worst_place_pictured_first():
    from liconn_err.report import group_issues, picture_order

    # Problem 1 has 5 flagged ranges; with a limit of 3 pictures in the stepper's order, problem 2 would get none.
    events = [
        {
            "kind": "blur",
            "scope": "multi-tile",
            "setup": s,
            "z_start": 100,
            "z_stop": 120,
            "severity": 9.0,
            "effect": 0.6,
            "likely_source": "",
            "evidence": {"global_z": [100, 120]},
        }
        for s in range(5)
    ]
    events.append(
        {
            "kind": "jitter",
            "scope": "tile-local",
            "setup": 9,
            "z_start": 300,
            "z_stop": 300,
            "severity": 5.0,
            "effect": 0.3,
            "likely_source": "",
            "evidence": {"global_z": [300, 300]},
        }
    )
    order = picture_order(events)
    worst = [iss["worst"] for iss in group_issues(events)]
    assert order[: len(worst)] == worst and 5 in order[:2] and sorted(order) == list(range(6))


def test_reference_slice_is_the_nearest_unflagged_tissue_slice():
    from liconn_err.preview import reference_slice

    e = {"z_start": 100, "z_stop": 120, "peak_z": 110}
    valid = np.ones(400, bool)
    assert reference_slice(e, valid, 400) == 80, "20 slices before the event"
    valid[:90] = False  # no tissue before it: the nearest after it
    assert reference_slice(e, valid, 400) == 140
    assert reference_slice(e, np.zeros(400, bool), 400) is None


def test_tour_steps_point_at_parts_of_the_page():
    html = (Path(report_mod.__file__).parent / "report_template.html").read_text()
    start = html.index("const TOUR = [")
    tour = html[start : html.index("\n];", start)]
    ids = set(re.findall(r"#([\w-]+)", tour))
    assert {"meta", "stepper", "ng", "panels", "events-summary"} <= ids
    html += Path(report_mod.__file__).read_text()  # the how-it-works link is filled in by render_html
    assert all(f'id="{i}"' in html for i in ids), [i for i in ids if f'id="{i}"' not in html]


def test_each_chart_says_from_where_it_flags(analyzed):
    from liconn_err.detect import UNJUDGED_FRAMES

    _, out = analyzed
    report_mod.build_report(out, detect_config=CFG, volumes=False, pictures=False, evidence=False)
    data = _page_data((out / "report.html").read_text())
    texts = {p["key"]: p["flag_text"] for p in data["panels"]}
    assert texts["blur"].startswith(f"flags above {CFG.threshold:g}")
    assert "stack outliers" in texts.get("blur_cross", "stack outliers")  # the charts that flag nothing
    assert texts["detail_loss"].startswith("flags nothing") and f"{100 * CFG.blur_min_loss:g}%" in texts["detail_loss"]
    assert f"{100 * CFG.step_min_rel:g}%" in texts["z_step"]
    assert data["unjudged_kinds"] == list(UNJUDGED_FRAMES)


def test_blur_closeups_show_what_the_cause_check_compared(tmp_path):
    import zlib

    from conftest import isotropic_field, noisy, write_dataset

    from liconn_err import preview
    from liconn_err.dataset import Dataset

    field = isotropic_field((80, 96, 192), seed=7)
    tiles = {1: noisy(field[:, :, :128], seed=1), 2: noisy(field[:, :, 64:], seed=2)}
    ds = Dataset.from_xml(write_dataset(tmp_path / "data", tiles, {1: (0.0, 0.0, 0.0), 2: (64.0, 0.0, 0.0)}))
    checks = {
        "edges": {"edge_rel": 0.98, "expected": 0.6, "ref_z": 10},
        "overlap": [{"tile": 2, "this": 0.5, "neighbour": 0.97}],
    }
    e = {"kind": "blur", "setup": 1, "z_start": 30, "z_stop": 40, "peak_z": 35, "focus_xy": [100.0, 48.0],
         "evidence": {"checks": checks}}  # fmt: skip
    found = report_mod.blur_closeups(
        {"ds": ds, "offsets": {1: 0, 2: 0}}, e, tmp_path / "thumbs" / "event_blur_1_30.png"
    )
    c, o = found["closeup"], found["overlap"]
    # The edge test's crop (the whole 96 px tile height here, under 80 um), the flagged slice and its normal one.
    assert (
        c["panels"] == ["slice 35 (flagged)", "slice 10: normal sharpness, same kind of tissue"] and c["size_px"] == 96
    )
    assert c["file"] == f"{report_mod.PICTURES}/event_blur_1_30_close.png" and c["edge_rel"] == 0.98
    # The overlap is 64 px wide: the neighbour's crop is the same place in the sample, so the same tissue.
    assert o["tile"] == 2 and o["panels"][1] == "neighbouring stack 2, its slice 35: the same place" and o["size_px"] == 64
    raw = (tmp_path / "thumbs" / "event_blur_1_30_overlap.png").read_bytes()
    w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    img = np.frombuffer(zlib.decompress(raw[raw.index(b"IDAT") + 4 : raw.index(b"IEND") - 8]), np.uint8)
    img = img.reshape(h, w + 1)[:, 1:].astype(float)
    assert np.corrcoef(img[:, :64].ravel(), img[:, 64 + preview.GAP :].ravel())[0, 1] > 0.8
    # Where the blur does not reach the overlap, the neighbour's view says nothing: no picture of it.
    checks["overlap"][0]["this"] = 0.97
    assert "overlap" not in report_mod.blur_closeups({"ds": ds, "offsets": {1: 0, 2: 0}}, e, tmp_path / "x.png")


def test_a_problem_has_the_tissue_of_its_pictured_range():
    # The report's two filters test the range the problem's picture shows (its worst), not its best.
    events = [
        _event("blur", "tile-local", 6, (2000, 2004), 4.5, {"tissue": 0.6, "features": 0.3}),
        _event("blur", "tile-local", 6, (2300, 2310), 4.2, {"tissue": 0.8, "features": 0.9}),
        _event("jitter", "tile-local", 5, (40, 40), 8.0),  # measured without patch grids: no figure
    ]
    issues = {i["kind"]: i for i in report_mod.group_issues(events)}
    assert issues["blur"]["tissue"] == 0.6 and issues["blur"]["features"] == 0.3
    assert "tissue" not in issues["jitter"] and "features" not in issues["jitter"]


def test_less_fine_detail_says_how_it_compares_with_the_mid_size_detail():
    # Blur takes the fine detail first, other tissue both alike: the worst range's fine left over mid left, and what
    # the pages' third slider tests (how much lower; a strong loss passes whatever the figure).
    def one(fine, mid, kind="blur"):
        detail = {"detail_rel": fine, "mid_rel": mid} if kind == "blur" else {}
        return report_mod.group_issues([_event(kind, "tile-local", 6, (2000, 2004), 4.5, detail)])[0]

    blurred, tissue, strong = one(0.4, 0.8), one(0.46, 0.4), one(0.1, 0.09)
    assert blurred["fine_over_mid"] == 0.5 and blurred["blur_margin"] == 0.5
    assert tissue["fine_over_mid"] == 1.15 and tissue["blur_margin"] == 0.0
    assert strong["fine_over_mid"] == 1.11 and strong["blur_margin"] == 1.0
    for other in (one(None, None), one(0.4, None), one(None, None, "jitter")):
        assert "fine_over_mid" not in other and "blur_margin" not in other
    html = (Path(report_mod.__file__).parent / "report_template.html").read_text()
    assert 'id="blur-min"' in html and "iss.blur_margin >= FILTER.blur" in html and "blur=" in html


def test_pictures_keep_the_range_they_were_drawn_with():
    # A click on a picture sets the viewer's contrast to it, so each picture says its 1st-99.5th percentile range.
    from liconn_err import preview

    a = np.arange(1000, dtype=np.float32)
    assert preview.window(a) == [pytest.approx(9.99, abs=0.1), pytest.approx(994.0, abs=0.1)]
    crops = [np.linspace(0, 50, 100, dtype=np.float32).reshape(10, 10), np.linspace(0, 500, 100, dtype=np.float32).reshape(10, 10)]
    strip, windows = preview._side_by_side(crops)
    assert strip.shape == (10, 10 + preview.GAP + 10) and windows[0][1] < windows[1][1]
    assert strip[:, :10].max() == 255 and strip[:, -10:].max() == 255  # each stretched to its own range


def test_a_problems_worst_range_is_one_that_can_be_judged():
    # Stack 1's range is the strongest but sits on a mostly empty slice; stack 2's is on full tissue.
    events = [
        _event("blur", "sample-wide", 1, (100, 300), 30.0, {"detail_rel": 0.05, "tissue": 0.2, "features": 0.9}),
        _event("blur", "sample-wide", 2, (100, 300), 9.0, {"detail_rel": 0.4, "tissue": 1.0, "features": 0.9}),
    ]
    (iss,) = report_mod.group_issues(events)
    assert events[iss["worst"]]["setup"] == 2 and iss["tier"] == "major" and iss["tissue"] == 1.0
    # All of them thin: the problem is faint, with the reason.
    events[1]["detail"]["tissue"] = 0.3
    (iss,) = report_mod.group_issues(events)
    assert iss["tier"] == "unjudged" and "too little to judge" in iss["reason"]
