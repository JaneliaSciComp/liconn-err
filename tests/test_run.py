import json
import re
import shutil

import numpy as np
import pytest
from conftest import SYNTH_RUN

from liconn_err.run import (
    RunConfig,
    analyze_dataset,
    available_cpus,
    default_out,
    is_current,
    load_patches,
    patches_path,
)


@pytest.fixture
def copy(analyzed, tmp_path):
    xml, out = analyzed
    dst = tmp_path / "out"
    shutil.copytree(out, dst)
    return xml, dst


def test_patch_grids_are_saved(analyzed):
    _, out = analyzed
    p = load_patches(patches_path(out, 100))
    assert p["z"].shape == (160,)
    assert p["hf"].shape == p["mean"].shape == (160, 1, 1)


def test_is_current_tracks_outputs_and_run_config(copy):
    _, out = copy
    assert is_current(out, 100, RunConfig(level=0, block=64)), "block size does not change results"
    assert not is_current(out, 100, RunConfig(level=1))
    patches_path(out, 101).unlink()
    assert not is_current(out, 101, SYNTH_RUN)
    csv = out / "metrics" / "tile_102.csv"
    header, *rows = csv.read_text().splitlines()
    csv.write_text("\n".join([header.replace(",patch_hf", ""), *rows]))
    assert not is_current(out, 102, SYNTH_RUN), "a CSV missing a current metric is stale"


def test_subset_run_keeps_the_full_tile_list(copy):
    xml, out = copy
    listed = analyze_dataset(xml, out, SYNTH_RUN, setups=[100], workers=1, log=lambda _: None)
    assert listed == [100, 101, 102]
    assert json.loads((out / "run.json").read_text())["setups"] == [100, 101, 102]


def test_run_json_refuses_other_datasets_and_configs(copy, tmp_path):
    xml, out = copy
    run = json.loads((out / "run.json").read_text())
    run["xml"] = str(tmp_path / "other.xml")
    (out / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="holds results for"):
        analyze_dataset(xml, out, SYNTH_RUN, workers=1, log=lambda _: None)
    run["xml"] = str(xml.resolve())
    (out / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="analyzed with"):
        analyze_dataset(xml, out, RunConfig(level=0, threshold_samples=5), workers=1, log=lambda _: None)


def test_default_out_names_experiment_variant_and_level():
    xml = "/data/lab/Scope/20260101_MouseA/intensity_correct/dataset.xml"
    assert str(default_out(xml, 2, "/data/x/qc")) == "/data/x/qc/20260101_MouseA/intensity_correct/s2"
    split = "/data/lab/Scope/20260101_S4/basic_correct/dataset.split.xml"
    assert str(default_out(split, 0, "/r")) == "/r/20260101_S4/basic_correct/dataset.split/s0"


def test_available_cpus_follows_the_lsf_allocation(monkeypatch):
    monkeypatch.setenv("LSB_DJOB_NUMPROC", "8")
    assert available_cpus() == 8
    monkeypatch.delenv("LSB_DJOB_NUMPROC")
    assert available_cpus() >= 1


def test_analyze_cli_writes_under_root(analyzed, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from liconn_err.cli import app

    xml, out = analyzed
    monkeypatch.setenv("LICONN_ERR_ROOT", str(tmp_path))
    dst = default_out(xml, SYNTH_RUN.level, tmp_path)
    shutil.copytree(out, dst)  # already analyzed: the command only has to find it
    res = CliRunner().invoke(app, ["analyze", str(xml), "--level", str(SYNTH_RUN.level), "--no-report"])
    assert res.exit_code == 0, res.output
    assert f"writing to {dst}" in res.output
    monkeypatch.delenv("LICONN_ERR_ROOT")
    # Wide and plain, or the error box is cut to the terminal width (CI) and coloured.
    res = CliRunner().invoke(app, ["analyze", str(xml), "--no-report"], env={"COLUMNS": "300", "NO_COLOR": "1"})
    assert res.exit_code == 2 and "--root" in re.sub(r"\x1b\[[0-9;]*m", "", res.output), res.output


def test_analyze_cli_takes_the_root_from_the_config_file(analyzed, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from liconn_err.cli import app

    xml, out = analyzed
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'root = "{tmp_path / "shared"}"\n')
    monkeypatch.setenv("LICONN_ERR_CONFIG", str(cfg))
    dst = default_out(xml, SYNTH_RUN.level, tmp_path / "shared")
    shutil.copytree(out, dst)
    res = CliRunner().invoke(app, ["analyze", str(xml), "--level", str(SYNTH_RUN.level), "--no-report"])
    assert res.exit_code == 0 and f"writing to {dst}" in res.output, res.output


def test_is_current_wants_every_patch_field(copy):
    _, out = copy
    p = load_patches(patches_path(out, 100))
    np.savez_compressed(patches_path(out, 100), **{k: v for k, v in p.items() if k != "nc"})
    assert not is_current(out, 100, SYNTH_RUN), "grids from before a patch field existed are stale"


def test_analyze_cli_refuses_a_level_the_stacks_lack(analyzed, tmp_path):
    from typer.testing import CliRunner

    from liconn_err.cli import app

    xml, _ = analyzed
    env = {"COLUMNS": "300", "NO_COLOR": "1"}
    res = CliRunner().invoke(app, ["analyze", str(xml), "--out", str(tmp_path / "o"), "--level", "9"], env=env)
    assert res.exit_code == 2 and "no level 9" in re.sub(r"\x1b\[[0-9;]*m", "", res.output), res.output
    assert not (tmp_path / "o").exists()  # refused before anything is written
    args = ["analyze", str(xml), "--out", str(tmp_path / "o"), "--level", str(SYNTH_RUN.level)]
    res = CliRunner().invoke(app, [*args, "--z-start", "20", "--z-stop", "10"], env=env)
    assert res.exit_code == 2 and "--z-stop" in re.sub(r"\x1b\[[0-9;]*m", "", res.output), res.output


def test_float_data_has_no_saturation_level():
    from liconn_err.run import _dtype_max

    assert _dtype_max(np.dtype("uint16")) == 65535.0
    assert _dtype_max(np.dtype("float32")) is None
