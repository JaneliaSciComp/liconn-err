"""Regression checks on the two reference acquisitions (docs/validation.md), from their saved metrics.

The metrics are too large to commit (about 20 MB gzipped), so these tests read each dataset's analysis where
`analyze` puts it under the developer's output root (`$LICONN_ERR_ROOT`, or `root` in their config file), else
`results/mouse_a` and `results/mouse_b`, and skip when it or its dataset.xml is missing. They pin what is known about the data, not every event: the Mouse-A
stripe, and what neither dataset contains.
"""

import json
from pathlib import Path

import conftest
import pytest

from liconn_err import report as report_mod
from liconn_err.detect import PAIR_KINDS

LOCAL = Path(__file__).resolve().parent.parent / "results"
def _prepared(name: str) -> dict:
    # Where the analysis is under the developer's root: `[reference]` in their config file (name -> directory).
    under = conftest.DEVELOPER_REFERENCE.get(name)
    roots = [conftest.DEVELOPER_ROOT / under] if conftest.DEVELOPER_ROOT and under else []
    for out in [*roots, LOCAL / name]:
        run = out / "run.json"
        if run.exists() and Path(json.loads(run.read_text())["xml"]).exists():
            return report_mod.prepare(out, focus=False)
    pytest.skip(f"no analysis of the {name} reference dataset under the output root or {LOCAL}")


@pytest.fixture(scope="module")
def mouse_a():
    return _prepared("mouse_a")


@pytest.fixture(scope="module")
def mouse_b():
    return _prepared("mouse_b")


def _kinds(rep: dict) -> set[str]:
    return {e["kind"] for e in rep["result"]["events"]}


def test_mouse_a_stripe_is_one_sample_wide_one_sided_issue(mouse_a):
    events = mouse_a["result"]["events"]
    stripe_tiles = {e["setup"] for e in events if e["kind"] == "blur" and e["z_start"] <= 420 and e["z_stop"] >= 230}
    assert len(stripe_tiles) >= 27, "the stripe at tile z 230-420 is flagged in (nearly) every tile"
    issues = [i for i in report_mod.group_issues(events) if i["kind"] == "blur" and i["scope"] == "sample-wide"]
    assert len(issues) == 1
    (stripe,) = issues
    assert len(stripe["tiles"]) >= 27 and 140 <= stripe["global_z"][0] and stripe["global_z"][1] <= 480
    side = stripe["one_sided"]
    assert side and side["axis"] == "x" and side["sharper"] == "low x" and side["ratio"] >= 2.0


def test_reference_datasets_have_no_jitter_or_intensity_events(mouse_a, mouse_b):
    for rep in (mouse_a, mouse_b):
        assert not _kinds(rep) & {"jitter", "intensity", "discontinuity", "saturation"}


def test_mouse_b_has_no_sample_wide_issue(mouse_b):
    # Imaging problems only: Mouse-B's registration leaves seams across much of the sample (docs/validation.md, Seams).
    issues = [i for i in report_mod.group_issues(mouse_b["result"]["events"]) if i["kind"] not in PAIR_KINDS]
    assert all(i["scope"] != "sample-wide" for i in issues)


def test_mouse_a_first_frame_of_every_stack_is_unrelated(mouse_a):
    events = mouse_a["result"]["events"]
    first = {e["setup"] for e in events if e["kind"] == "unrelated_frame" and e["detail"].get("stack_end") == "first"}
    assert first == set(mouse_a["result"]["tiles_analyzed"])
    issues = [i for i in report_mod.group_issues(events) if i["kind"] == "unrelated_frame"]
    assert len(issues) == 1 and issues[0]["stack_end"] == "first" and issues[0]["scope"] == "sample-wide"


def test_mouse_b_has_no_unrelated_frames(mouse_b):
    assert "unrelated_frame" not in _kinds(mouse_b)


def test_tissue_bottom_artefacts_stay_down(mouse_a, mouse_b):
    # Tissue-only baselines removed Mouse-A's four bottom-of-tissue blur events and cut Mouse-B's blur events
    # from 28 to 15; the tile tissue floor cut those to 9 (docs/validation.md).
    stray = [
        e for e in mouse_a["result"]["events"] if e["kind"] == "blur" and not (e["z_start"] <= 420 and e["z_stop"] >= 230)
    ]
    assert len(stray) <= 2 and all(e["effect"] < 0.2 for e in stray), "only subtle blur outside the stripe"
    assert sum(e["kind"] == "blur" for e in mouse_b["result"]["events"]) <= 10


def test_mouse_b_bottom_blur_is_real_loss_of_detail_in_full_slices(mouse_b):
    # Its slices stay full of tissue while fine detail fades over the last ~100 slices (tiles 358, 359): not
    # partly empty slices at a surface, as it was labelled before the tile tissue floor.
    issues = report_mod.group_issues(mouse_b["result"]["events"])
    assert not any(i.get("surface") for i in issues)
    (end,) = [i for i in issues if i.get("tissue_end") == "bottom"]
    assert {358, 359} <= set(end["tiles"]) and end["tier"] == "major" and end["effect"] >= 0.8
    assert "tissue ends" in end["likely_source"]


def test_mouse_a_has_no_surface_blur(mouse_a):
    assert not any(e["evidence"].get("at_surface") for e in mouse_a["result"]["events"])


def test_texts_follow_the_evidence(mouse_a, mouse_b):
    issues = report_mod.group_issues(mouse_a["result"]["events"])
    stripe = next(i for i in issues if i["kind"] == "blur" and i["scope"] == "sample-wide")
    assert "light sheet" in stripe["likely_source"]  # one-sided: optical, not only the sample
    for rep in (mouse_a, mouse_b):
        for issue in report_mod.group_issues(rep["result"]["events"]):
            if issue.get("surface"):
                assert "tissue surface" in issue["likely_source"] and not issue.get("one_sided")
        # No tile-local blur on either reference dataset loses enough detail to call it a focus failure.
        assert not any("focus failure" in e["likely_source"] for e in rep["result"]["events"])


def test_mouse_a_one_sided_picture(mouse_a, tmp_path):
    (pic,) = report_mod.one_sided_pictures(mouse_a, tmp_path)
    assert (tmp_path / pic["file"]).stat().st_size > 10_000
    stripe = next(i for i in report_mod.group_issues(mouse_a["result"]["events"]) if i.get("one_sided"))
    assert pic["setup"] in stripe["tiles"] and pic["low"] == "low x"
    assert pic["ratio_issue"] >= 2.0 and pic["ratio_usual"] < 1.5  # the stripe slice is one-sided, the other is not
    assert abs(pic["global_z_issue"] - pic["global_z_usual"]) >= 400


def test_issues_rank_by_what_they_look_like(mouse_a, mouse_b):
    first, *rest = report_mod.group_issues(mouse_a["result"]["events"])
    assert first["kind"] == "blur" and first["scope"] == "sample-wide" and first["tier"] == "major"
    imaging = lambda issues: [i for i in issues if i["kind"] not in PAIR_KINDS]  # noqa: E731
    assert all(i["tier"] != "major" for i in imaging(rest)), "the stripe is Mouse-A's only major imaging issue"
    issues = report_mod.group_issues(mouse_b["result"]["events"])
    major = [i for i in issues if i["tier"] == "major"]
    assert [i.get("tissue_end") for i in imaging(major)] == ["bottom"], "Mouse-B's only major imaging issue: its deep end"
    # Its seams are major too (docs/validation.md, Seams), and rank after it.
    assert [i["kind"] in PAIR_KINDS for i in major] == sorted(i["kind"] in PAIR_KINDS for i in major)
    # Its z-steps have by far the highest score (a steady spacing estimate) but only a modest change.
    z_step = next(i for i in issues if i["kind"] == "z_step")
    assert z_step["severity"] == max(i["severity"] for i in issues) and issues[0] is not z_step


def test_evidence_on_the_reference_data(mouse_a, mouse_b, tmp_path):
    from liconn_err.attribution import VISIBLE
    from liconn_err.evidence import gather

    for name, rep in (("mouse_a", mouse_a), ("mouse_b", mouse_b)):
        (tmp_path / name).mkdir()
        gather(tmp_path / name, rep, report_mod.group_issues(rep["result"]["events"]), log=lambda _: None)
    logs = []
    gather(tmp_path / "mouse_b", mouse_b, report_mod.group_issues(mouse_b["result"]["events"]), log=logs.append)
    assert not logs, "the second run reads every check from the cache"
    stripe = next(
        i
        for i in report_mod.group_issues(mouse_a["result"]["events"])
        if i["scope"] == "sample-wide" and i["kind"] == "blur"
    )
    assert stripe["verdict"] == "depth", "real blur, seen by the neighbouring tiles too"
    frames = next(i for i in report_mod.group_issues(mouse_a["result"]["events"]) if i["kind"] == "unrelated_frame")
    assert frames["verdict_counts"] == {"acquisition": 30} and "left-right" in frames["verdict_text"], (
        "every first frame is slice 0 written mirrored"
    )
    issues = report_mod.group_issues(mouse_b["result"]["events"])
    deep = next(i for i in issues if i.get("tissue_end") == "bottom")
    assert deep["verdict"] == "acquisition" and deep["tier"] == "major", "tile 359 is worse than its neighbours"
    z_steps = [i for i in issues if i["kind"] == "z_step"]
    assert {i["verdict"] for i in z_steps} == {"tissue"} and len(z_steps) == 2, "normal spacing at the tile edges"
    assert all(i["tier"] is None and i["looks"] == ("note" if i["effect"] < VISIBLE else "minor") for i in z_steps), (
        "not an error has no tier; how it looks (1.33x spacing is faint, 1.64x visible) only orders them"
    )
    assert issues.index(z_steps[0]) > issues.index(deep), "not-an-error problems come after the real ones"
