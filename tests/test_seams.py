import json

import numpy as np
from conftest import isotropic_field, noisy, write_dataset

from liconn_err import seams
from liconn_err.detect import DetectConfig


def test_best_alignment_finds_a_known_shift_and_depth():
    vol = isotropic_field((9, 80, 120), seed=5).astype(np.float32)
    m, d = 6, 2
    a = vol[4, 20:60, 20:100]
    # The other stack's view, m px wider each way, at d slices either side of where the registration puts slice 4: it
    # is centred 3 px too high, 2 px too far right and one slice too shallow, so the tissue of `a` sits 3 px lower,
    # 2 px to the left and one slice deeper in it.
    views = np.stack([vol[z, 20 - 3 - m : 60 - 3 + m, 20 + 2 - m : 100 + 2 + m] for z in range(3 - d, 3 + d + 1)])
    r_reg, r_best, dy, dx, dz, limit = seams.best_alignment(seams.ncc_maps(a, views))
    assert (round(dy), round(dx), dz, limit) == (3, -2, 1, False)
    assert r_best > 0.99 > r_reg


def _pair(tmp_path, shift_x=3, shift_z=2):
    """Two stacks cut from one field, overlapping by 64 px in x; the second's registration is off by `shift_x` px
    and `shift_z` slices (it says the stack starts further right and deeper than it does)."""
    field = isotropic_field((80, 96, 192), seed=7)
    tiles = {1: noisy(field[:, :, :128], seed=1), 2: noisy(field[:, :, 64:], seed=2)}
    xml = write_dataset(tmp_path / "data", tiles, {1: (0.0, 0.0, 0.0), 2: (64.0 + shift_x, 0.0, float(shift_z))})
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({"xml": str(xml), "setups": [1, 2], "run": {"level": 0}}))
    return out


CFG = seams.SeamConfig(every=20, max_shift_um=1.5, max_dz=4, detail_um=0.4, min_strip_um=3.0, min_length_um=5.0)


def test_measure_finds_the_registration_error(tmp_path):
    out = _pair(tmp_path)
    result = seams.measure(out, CFG, workers=1, threads=1, log=lambda _: None)
    (pair,) = result["pairs"]
    assert (pair["a"], pair["b"]) == (1, 2)
    rows = [dict(zip(result["columns"], r, strict=True)) for r in pair["samples"]]
    assert len(rows) >= 2
    for r in rows:
        # Tissue of stack 1 sits 3 px (0.47 um at 0.157 um) to the right, and 2 slices deeper, in stack 2's view.
        assert abs(r["dx_um"] - 3 * 0.157) < 0.1 and abs(r["dy_um"]) < 0.1 and r["dz"] == 2
        assert r["r_best"] > r["r_registered"] + 0.1
    # Kept on a second run with the same settings.
    assert seams.measure(out, CFG, workers=1, threads=1, log=lambda _: None)["pairs"] == result["pairs"]


def test_a_seam_needs_a_visible_offset_in_consecutive_usable_samples(tmp_path):
    out = _pair(tmp_path)
    result = seams.measure(out, CFG, workers=1, threads=1, log=lambda _: None)
    n = 80
    ok = {"valid": np.ones(n, bool), "is_blur": np.zeros(n, bool)}
    scores, z = {1: dict(ok), 2: dict(ok)}, {1: np.arange(n), 2: np.arange(n)}
    # Two slices in depth (2 um at 1 um slices), with 2 as the minimum: one seam over the sampled slices.
    (e,) = seams.seam_events(result, scores, z, 1.0, DetectConfig(seam_min_dz=2))
    assert (e.kind, e.setup, e.detail["pair"], e.detail["dz"]) == ("seam", 1, [1, 2], 2)
    assert e.detail["misfit_um"] == 2.0 and not e.detail["unmatched"]
    # With 3 slices needed it lines up well enough; blurry slices in stack 2 are not compared at all.
    assert seams.seam_events(result, scores, z, 1.0, DetectConfig(seam_min_dz=3, seam_min_um=1.0)) == []
    blurry = {**scores, 2: {"valid": np.ones(n, bool), "is_blur": np.ones(n, bool)}}
    assert seams.seam_events(result, blurry, z, 1.0, DetectConfig(seam_min_dz=2)) == []
    assert seams.summary(result, scores, z, 1.0, DetectConfig(seam_min_dz=2))["lined_up"] == 0.0


def test_seam_picture_shows_the_cut_and_the_overlay(tmp_path):
    from liconn_err.dataset import Dataset

    out = _pair(tmp_path)
    result = seams.measure(out, CFG, workers=1, threads=1, log=lambda _: None)
    n = 80
    ok = {"valid": np.ones(n, bool), "is_blur": np.zeros(n, bool)}
    (e,) = seams.seam_events(result, {1: dict(ok), 2: dict(ok)}, {1: np.arange(n), 2: np.arange(n)}, 1.0,
                             DetectConfig(seam_min_dz=2))  # fmt: skip
    ds = Dataset.from_xml(json.loads((out / "run.json").read_text())["xml"])
    info = seams.seam_picture(ds, e.to_dict(), 0, tmp_path / "seam.png")
    assert info["panels"][0].startswith("as registered") and info["panels"][1].startswith("lined up: stack 2 moved")
    png = (tmp_path / "seam.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png[25] == 2  # colour type 2: RGB


def test_saved_scores_and_adopting_another_xml(tmp_path):
    """The comparison of two XMLs uses the usable slices the last report saved; adopting one is a small file."""
    from liconn_err import seams

    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "tile_3.csv").write_text("z,valid,score,is_blur\n0,1,0.5,0\n1,0,2.5,1\n")
    scores, zs = seams.saved_scores(tmp_path, [3, 4])  # stack 4 has no saved scores: left out
    assert list(scores) == [3] and zs[3].tolist() == [0, 1]
    assert scores[3]["valid"].tolist() == [True, False] and scores[3]["is_blur"].tolist() == [False, True]
    assert "score" not in scores[3]

    xml = tmp_path / "dataset.split.xml"
    seams.adopt(tmp_path, xml)
    assert json.loads((tmp_path / seams.USE).read_text())["xml"] == str(xml)
    seams.adopt(tmp_path, None)
    assert not (tmp_path / seams.USE).exists()
