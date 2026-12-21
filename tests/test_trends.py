import json
import shutil

import numpy as np
from typer.testing import CliRunner

from liconn_err.cli import app
from liconn_err.report import build_report
from liconn_err.trends import (
    TrendConfig,
    longest_run,
    seam_drift,
    shared_lines,
    spikes,
    stack_lines,
    strongest_line,
    summary,
    trends,
)


def _series(n=2000, period=None, amp=0.0, seed=0):
    """Brightness along depth: a slow bump the size of a cell passing through, noise, and a repeating pattern."""
    rng = np.random.default_rng(seed)
    z = np.arange(n)
    x = 500 + 10 * np.exp(-(((z - n / 2) / 40) ** 2)) + rng.normal(0, 0.1, n)
    return x + (amp * np.sin(2 * np.pi * z / period) if period else 0)


def test_a_repeating_pattern_too_small_to_flag_is_a_line():
    line = strongest_line(_series(period=2.51, amp=0.05))  # half the noise, 0.01% of the brightness
    assert abs(line["period"] - 2.51) < 0.01 and line["ratio"] > 20
    assert abs(line["amplitude"] - 0.05) < 0.01
    # Noise and the tissue's slow changes alone give no line; a short stack is not judged.
    assert max(strongest_line(_series(seed=s))["ratio"] for s in range(8)) < TrendConfig().line_min_ratio
    assert strongest_line(_series(n=800, period=2.51, amp=0.05)) is None


def test_a_line_is_the_instruments_when_most_stacks_share_it():
    per_stack = {}
    for s in range(6):
        period = 2.51 if s < 4 else None  # four of six stacks
        m = {"mean": _series(period=period, amp=0.05, seed=s), "shift_x": _series(seed=10 + s) - 500}
        per_stack[s] = stack_lines(m, np.ones(2000, dtype=bool), px_um=0.6)
    (line,) = shared_lines(per_stack)
    assert line["column"] == "mean" and (line["stacks"], line["of"]) == (4, 6)
    assert abs(line["period"] - 2.51) < 0.01 and abs(line["rel"] - 1e-4) < 3e-5
    # In one of three it is that stack's own.
    assert shared_lines({s: v for s, v in per_stack.items() if s >= 4 or s == 0}) == []


def test_longest_run():
    assert longest_run(np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)) == (3, 6)
    assert longest_run(np.zeros(4, dtype=bool)) == (0, 0)


COLUMNS = ["za", "zb", "tissue_a", "tissue_b", "r_registered", "r_best", "dy_um", "dx_um", "dz", "at_limit"]


def _samples(n=20, dy_per=0.002, dx_per=-0.001, bad=()):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        z = 100 * i
        row = [z, z, 1, 1, 0.9, 0.9, dy_per * z + rng.normal(0, 0.03), 0.5 + dx_per * z + rng.normal(0, 0.03), 0, 0]
        if i in bad:  # nothing matched there: the search's offset is noise
            row[5], row[6], row[7] = 0.1, 9.0, -9.0
        rows.append(row)
    return rows


def test_stacks_sliding_past_each_other_is_a_line_through_the_overlap_offsets():
    fit = seam_drift(_samples(bad=(3, 11)), COLUMNS)
    assert fit["samples"] == 18 and fit["slices"] == 1900
    assert abs(fit["dy_um"] - 3.8) < 0.1 and abs(fit["dx_um"] + 1.9) < 0.1
    assert abs(fit["total_um"] - np.hypot(3.8, 1.9)) < 0.15 and fit["scatter_um"] < 0.06
    still = seam_drift(_samples(dy_per=0, dx_per=0), COLUMNS)
    assert still["total_um"] < 0.1
    assert seam_drift(_samples(n=5), COLUMNS) is None and seam_drift([], COLUMNS) is None
    # A sample at the search's limit is not an offset.
    limited = [[*r[:9], 1] for r in _samples()]
    assert seam_drift(limited, COLUMNS) is None


def test_a_slice_unlike_both_neighbours_that_no_rule_flagged():
    n = 600
    m = {"z": np.arange(n) + 10, "mean": _series(n), "frc_cutoff": _series(n, seed=1), "ncc1_low": _series(n, seed=2)}
    m["frc_cutoff"][300] += 5  # one slice, in a measure no rule reads
    m["mean"][300] -= 4
    valid = np.ones(n, dtype=bool)
    found = spikes(m, valid, valid)
    assert [r["z"] for r in found] == [310]
    assert [x["column"] for x in found[0]["measures"]] == ["frc_cutoff", "mean"]
    assert found[0]["measures"][1]["rel"] < 0  # darker than its neighbours
    # The cell passing through (10 brighter over 80 slices) is not one; a flagged range nearby explains the slice.
    assert spikes(m, valid, valid, flagged=np.arange(n) == 300) == []
    # Where a bright object passes through, slices differ from their neighbours by more than the stack's usual:
    # there a slice has to stand out from the slices around it.
    rng = np.random.default_rng(5)
    busy = {"z": np.arange(n), "std": 14 + rng.normal(0, 0.1, n)}
    busy["std"][200:280] += 150 + rng.normal(0, 8, 80)
    assert spikes(busy, valid, valid) == []
    busy["std"][240] += 200
    assert [r["z"] for r in spikes(busy, valid, valid)] == [240]
    # A measure between two slices is not judged where one of the pair is mostly empty.
    m["ncc1_low"][100] += 5
    pair = valid.copy()
    pair[100] = False
    assert [r["z"] for r in spikes(m, valid, pair)] == [310]


def test_trends_of_an_analysis(analyzed, tmp_path):
    _, src = analyzed
    out = tmp_path / "run"
    shutil.copytree(src, out)
    build_report(out, volumes=False, pictures=False)
    t = trends(out)
    assert set(t) >= {"config", "lines", "stack_lines", "spikes"} and "drift" not in t  # no seams.json
    assert any("no seams.json" in line for line in summary(t))
    json.dumps(t)
    res = CliRunner().invoke(app, ["trends", str(out)])
    assert res.exit_code == 0 and (out / "trends.json").exists(), res.output
    assert "repeats:" in res.output and "no rule:" in res.output
    (out / "events.json").unlink()
    assert CliRunner().invoke(app, ["trends", str(out)]).exit_code != 0
