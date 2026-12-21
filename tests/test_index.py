import json
import re
import shutil

from typer.testing import CliRunner

from liconn_err.cli import app
from liconn_err.index import find_runs, summarize, write_index
from liconn_err.report import build_report


def test_index_lists_every_analysis_under_the_root(analyzed, tmp_path):
    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    a = tmp_path / "20260101_ExpA" / "intensity_correct" / "s0"
    b = tmp_path / "20260202_ExpB" / "raw" / "s2"
    shutil.copytree(out, a)
    shutil.copytree(out, b)
    (a / "volumes" / "x.ome.zarr").mkdir(parents=True)  # not searched
    assert find_runs(tmp_path) == [a, b]
    page = write_index(tmp_path).read_text()
    assert page.count('<article class="run linked"') == 2 and page.count('title="all stacks">3 of 3 stacks<') == 2
    # relative (works via Fileglancer too), and changed by every rebuild so a browser does not reuse an old one
    assert re.search(r'href="20260101_ExpA/intensity_correct/s0/report\.html\?v=\d+"', page)
    assert '<span class="variant">intensity_correct</span>' in page and '<span class="level">s2</span>' in page
    assert "major" in page and "fine detail" in page  # tier counts and the issues' reasons
    assert page.index("ExpB") < page.index("ExpA"), "newest experiment first"
    assert "2 experiments · 2 analyses" in page
    # Each problem links to itself in its report; notes for assistants list the analyses with their worst problems.
    assert re.search(r'<a class="plink" href="20260101_ExpA/intensity_correct/s0/report\.html\?v=\d+#problem=1"', page)
    notes = page[page.index('<section id="for-assistants"') : page.index("</section>")]
    assert re.search(r'report\.html\?v=\d+#problem=1">P1</a>: less fine detail · minor · fine detail', notes)
    # First the worst across every analysis, ranked as within one (the two copies' problems interleave), then each
    # analysis with its own worst.
    top, each = notes.split("Every analysis on this page")
    assert top.count("<li>") == 6 and each.count("<li>") == 2  # 3 problems each, under the 10 listed
    assert [m for m in re.findall(r"#problem=(\d+)", top)][:4] == ["1", "1", "2", "2"]
    # Ask Claude reads every analysis and its problems, worst first, each linked into its report.
    data = json.loads(re.search(r'<script id="index-data" type="application/json">(.*?)</script>', page, re.S)[1])
    assert [a["analysis"] for a in data] == ["ExpB", "ExpA"] and all(a["worst"] for a in data)
    assert re.match(r"20260101_ExpA/intensity_correct/s0/report\.html\?v=\d+#problem=1$", data[1]["worst"][0]["link"])
    assert "function makeChat(" in page and 'makeChat(document.getElementById("ask")' in page
    # It is told the page's filters and searches within them: each problem carries what the filters test.
    assert "function pageFilters()" in page and "indexTools(() => INDEX, {filters: pageFilters, shown: shownOnPage})" in page
    row = re.search(r'<tr [^>]*data-tier="([^"]*)" data-kind="([^"]*)" data-verdict="([^"]*)"', page)
    assert any(p["on_page"][:3] == list(row.groups()) for a in data for p in a["worst"])
    assert all(len(p["on_page"]) == 6 for a in data for p in a["worst"]) and data[1]["experiment"]
    # Its tour, with the report's tour code, points at parts of the page.
    assert "function makeTour(" in page and "__TOUR_" not in page
    tour = page[page.index("const TOUR = [") : page.index("\n];", page.index("const TOUR = ["))]
    for name in re.findall(r"#([\w-]+)", tour):
        assert f'id="{name}"' in page, name
    for name in re.findall(r"\.([a-z][\w-]*)", tour):
        assert re.search(rf'class="([^"]* )?{name}[ "]', page), name


def test_report_under_the_root_updates_its_index(analyzed, tmp_path, monkeypatch):
    _, out = analyzed
    run = tmp_path / "20260101_ExpA" / "v" / "s0"
    shutil.copytree(out, run)
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'root = "{tmp_path}"\n')
    monkeypatch.setenv("LICONN_ERR_CONFIG", str(cfg))
    res = CliRunner().invoke(app, ["report", str(run), "--no-volumes", "--no-pictures"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "index.html").exists() and "20260101_ExpA" in (tmp_path / "index.html").read_text()
    # The report links the how-it-works page written beside the index.
    assert 'id="howto" href="../../../how-it-works.html"' in (run / "report.html").read_text()
    assert (tmp_path / "how-it-works.html").exists()
    (tmp_path / "index.html").unlink()
    res = CliRunner().invoke(app, ["index"])
    assert res.exit_code == 0 and (tmp_path / "index.html").exists(), res.output


def test_index_lists_the_worst_issues_with_short_verdicts(analyzed, tmp_path):
    from liconn_err.index import _short

    assert _short("saved mirrored (left-right): flipped back, it matches slice 1") == "saved mirrored (left-right)"
    assert _short("x" * 100) == ""
    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    shutil.copytree(out, tmp_path / "ExpA" / "v" / "s0")
    page = write_index(tmp_path).read_text()
    assert page.count('<table class="problems">') == 1 and '<tr data-tier="' in page
    assert '<select data-f="tier">' in page and '<select data-f="verdict">' in page  # filter menus
    assert '<select id="sort"' in page and 'value="worst"' in page and 'data-effect="' in page  # sort menu and keys
    assert "no pictures: the report was built without them" in page  # each problem says why it has no picture
    assert '<div class="sub">depth ' in page  # where: the depth under the stack count
    assert "<th>what</th><th>where</th><th>how bad</th><th>cause check</th><th>picture</th>" in page
    assert "no check for this kind" in page or "not checked" in page or "inconclusive" in page  # a cause state per row


def test_index_shows_each_problems_worst_place(analyzed, tmp_path):
    _, out = analyzed
    dst = tmp_path / "ExpA" / "v" / "s0"
    shutil.copytree(out, dst)
    build_report(dst, volumes=False, evidence=False)
    page = write_index(tmp_path).read_text()
    assert (
        page.count('<a class="pic" href="ExpA/v/s0/thumbs/event_') >= 1 and "<span class=flagged>flagged</span>" in page
    )
    assert "_frame</b>" not in page  # kinds shown with spaces


def test_index_shows_tile_coverage(analyzed, tmp_path):
    import json

    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    full = tmp_path / "ExpA" / "v" / "s0"
    part = tmp_path / "ExpB" / "v" / "s0"
    shutil.copytree(out, full)
    shutil.copytree(out, part)
    events = json.loads((part / "events.json").read_text())
    events["tiles_analyzed"] = events["tiles_analyzed"][:1]
    (part / "events.json").write_text(json.dumps(events))
    run = json.loads((part / "run.json").read_text())
    run["run"]["z_start"], run["run"]["z_stop"] = 10, 100
    (part / "run.json").write_text(json.dumps(run))
    page = write_index(tmp_path).read_text()
    assert '<span class="cov" title="all stacks">3 of 3 stacks</span>' in page
    assert '<span class="cov partial" title="z 10-100">1 of 3 stacks · z 10-100</span>' in page


def test_not_an_error_has_no_how_bad_in_the_index(analyzed, tmp_path):
    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    run = tmp_path / "20260101_ExpA" / "raw" / "s2"
    shutil.copytree(out, run)
    result = json.loads((run / "events.json").read_text())
    for e in result["events"]:
        if e["kind"] == "blur":
            e["evidence"] |= {"verdict": "tissue", "verdict_text": "softer-looking tissue, not blur"}
    (run / "events.json").write_text(json.dumps(result))
    row = summarize(run, tmp_path)
    blur = [i for i in row["issues"] if i["kind"] == "blur"]
    assert blur and all(i["tier"] is None for i in blur)
    assert sum(row["tiers"].values()) == len(row["issues"]) - len(blur), "not counted in any tier"
    page = write_index(tmp_path).read_text()
    cells = re.findall(r'<tr data-tier="" data-kind="blur".*?</tr>', page)
    assert cells and not any('class="tier' in c for c in cells), "no badge, only the measurement"
    assert f"of {len(row['issues'])} problems" in page or len(row["issues"]) <= 4, "still counted as problems"


def test_the_pages_scripts_parse(analyzed, tmp_path):
    """Every inline script of a report and of the index is valid JavaScript (node --check), as a Python string
    template can silently swallow an escape (a \\" in the index's page became a bare quote once)."""
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to check the pages' scripts with")
    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    run = tmp_path / "20260101_ExpA" / "raw" / "s2"
    shutil.copytree(out, run)
    pages = {"report": (run / "report.html").read_text(), "index": write_index(tmp_path).read_text()}
    pages["how it works"] = (tmp_path / "how-it-works.html").read_text()
    for name, page in pages.items():
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        assert scripts, name
        for k, code in enumerate(scripts):
            js = tmp_path / f"{name}_{k}.js"
            js.write_text(code)
            done = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
            assert done.returncode == 0, f"{name} script {k}: {done.stderr[:500]}"


def test_how_it_works_page_quotes_the_codes_own_numbers(analyzed, tmp_path):
    """Written with the index and linked from it, every number filled in from the code's defaults (so it cannot drift
    from what the reports use), and every section in its contents."""
    from liconn_err.attribution import OBVIOUS_AT
    from liconn_err.detect import DetectConfig

    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    shutil.copytree(out, tmp_path / "ExpA" / "v" / "s0")
    assert 'id="howto" href="how-it-works.html"' in write_index(tmp_path).read_text()
    page = (tmp_path / "how-it-works.html").read_text()
    assert "{{" not in page
    dc = DetectConfig()
    assert f"<b>short</b>, {dc.short_window} slices" in page and f"<b>long</b>, {dc.long_window} slices" in page
    assert f"score over {dc.threshold:g}, and at least {100 * dc.blur_min_loss:g}% of the fine detail gone" in page
    assert f"at least {100 * dc.min_tissue_cov:g}% of its patches are tissue (4 of 40)" in page
    assert f"at least {100 * dc.min_usable_cov:g}% of their patches to be tissue (20 of 40)" in page
    assert f"more than {dc.jitter_min_um:.2f} µm" in page
    assert f"<td>{100 * (1 - OBVIOUS_AT['blur']):g}% left</td>" in page  # how bad: blur is obvious at half left
    for name in re.findall(r'<a href="#([\w-]+)">', page[page.index("<nav") : page.index("</nav>")]):
        assert f'<section id="{name}"' in page, name
    # Words marked in the text have a glossary entry, and each entry's section link exists.
    for key in re.findall(r'data-t="([\w-]+)"', page):
        assert f'<dt id="g-{key}"' in page, key
    for see in re.findall(r'data-see="#([\w-]+)"', page):
        assert f'<section id="{see}"' in page, see


def test_an_analysis_that_cannot_be_read_does_not_cost_the_index_the_others(analyzed, tmp_path):
    _, out = analyzed
    build_report(out, volumes=False, pictures=False)
    good, cut, bare = (tmp_path / f"2026010{k}_Exp{k}" / "v" / "s0" for k in (1, 2, 3))
    for run in (good, cut, bare):
        shutil.copytree(out, run)
    (cut / "events.json").write_text((cut / "events.json").read_text()[:200])  # another job is writing it
    (bare / "summary.md").unlink()
    said = []
    page = write_index(tmp_path, log=said.append).read_text()
    assert page.count('<article class="run') == 2 and "Exp2" not in page.split('class="unread"')[0]
    assert "<code>20260102_Exp2/v/s0</code>: JSONDecodeError" in page and len(said) == 1 and "Exp2" in said[0]
    assert "20260103_Exp3/v/s0/report.html" in page and "20260103_Exp3/v/s0/summary.md" not in page
    assert "20260101_Exp1/v/s0/summary.md" in page
    assert not [p.name for p in tmp_path.iterdir() if p.name.startswith(".")], "no half-written file is left"


def test_the_root_given_to_the_command_gets_its_index(analyzed, tmp_path, monkeypatch):
    _, out = analyzed
    run = tmp_path / "20260101_ExpA" / "v" / "s0"
    shutil.copytree(out, run)
    res = CliRunner().invoke(app, ["report", str(run), "--no-volumes", "--no-pictures"])
    assert res.exit_code == 0 and "no output root is set" in res.output and not (tmp_path / "index.html").exists()
    monkeypatch.setenv("LICONN_ERR_ROOT", str(tmp_path))
    res = CliRunner().invoke(app, ["report", str(run), "--no-volumes", "--no-pictures"])
    assert res.exit_code == 0 and (tmp_path / "index.html").exists(), res.output
    assert 'id="howto" href="../../../how-it-works.html"' in (run / "report.html").read_text()
    monkeypatch.setenv("LICONN_ERR_ROOT", str(tmp_path / "elsewhere"))
    res = CliRunner().invoke(app, ["report", str(run), "--no-volumes", "--no-pictures"])
    assert res.exit_code == 0 and "is not under the output root" in res.output


def test_bad_input_is_an_error_message_not_a_traceback(analyzed, tmp_path):
    xml, _ = analyzed
    for args, hint in (
        (["analyze", str(xml), "-o", str(tmp_path / "o"), "--crop", "0:10"], "--crop"),
        (["analyze", str(xml), "-o", str(tmp_path / "o"), "--crop", "10:0,0:5"], "--crop"),
        (["analyze", str(xml), "-o", str(tmp_path / "o"), "--tiles", "100,x"], "--tiles"),
        (["analyze", str(xml), "-o", str(tmp_path / "o"), "--tiles", "100,99"], "no stack 99"),
        (["link", str(xml), "--tile", "99"], "no stack 99"),
    ):
        res = CliRunner().invoke(app, args, env={"COLUMNS": "300", "NO_COLOR": "1"})
        assert res.exit_code == 2 and hint in re.sub(r"\x1b\[[0-9;]*m", "", res.output), (args, res.output)
    assert not (tmp_path / "o").exists()
