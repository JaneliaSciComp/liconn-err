"""An index page for an output root: one row per analysis under it, linking to its report.

`write_index(root)` finds every directory under `root` with a run.json and an events.json (`analyze` and `report`
write them), summarizes its issues by tier (report.group_issues) and writes `root/index.html`. Links are relative,
so the page works from disk and through a Fileglancer data link covering the root alike.
"""

from __future__ import annotations

import html
import json
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from . import how_it_works
from .attribution import TIERS, kind_name, scope_label, tier_label
from .config import write_text_atomic
from .dataset import Dataset
from .evidence import TESTED_KINDS, VERDICT_LABEL
from .report import ASSISTANT_WORDS, event_key, group_issues, issue_rank, with_shared

INDEX = "index.html"
VERDICTS = ("acquisition", "depth", "sample", "tissue", "unclear", "unchecked", "notest")


def verdict_key(i: dict) -> str:
    """A problem's cause, or why it has none: "notest" (no cause check for its kind), "unclear" (the check ran on
    its flagged ranges but settled nothing: nothing to compare with) or "unchecked" (the check didn't reach it)."""
    if i.get("verdict"):
        return i["verdict"]
    if i["kind"] not in TESTED_KINDS:
        return "notest"
    return "unclear" if i.get("checked") else "unchecked"


# Directories inside an analysis that hold no further analyses (and, for volumes, many small files).
_SKIP = {"metrics", "scores", "volumes", "thumbs"}


def find_runs(root: Path) -> list[Path]:
    """Analysis directories under `root` (those with run.json and events.json), sorted by path."""
    runs = []
    for d, dirs, files in os.walk(root):
        if "run.json" in files and "events.json" in files:
            runs.append(Path(d))
            dirs[:] = []  # an analysis holds no other analyses
        else:
            dirs[:] = sorted(x for x in dirs if x not in _SKIP and not x.endswith(".zarr"))
    return sorted(runs)


def coverage(run: Path, analyzed: int) -> dict:
    """How much of its dataset an analysis covers: tiles analyzed of the dataset's (None if its dataset.xml is
    gone), and the z range and crop it was limited to, if any."""
    info = json.loads((run / "run.json").read_text())
    try:
        total = len(Dataset.from_xml(info["xml"]).tiles)
    except (OSError, ValueError, KeyError):
        total = None
    cfg = info.get("run", {})
    limits = []
    if cfg.get("z_start") is not None or cfg.get("z_stop") is not None:
        limits.append(f"z {cfg.get('z_start') or 0}-{'end' if cfg.get('z_stop') is None else cfg['z_stop']}")
    if cfg.get("crop"):
        y0, y1, x0, x1 = cfg["crop"]
        limits.append(f"crop y {y0}-{y1}, x {x0}-{x1}")
    return {"analyzed": analyzed, "total": total, "limits": limits}


SHOWN_ISSUES = 4  # issues listed per analysis, worst-looking first
PIC_H = 72  # px: each crop of a problem's picture, shown square
WHY_NONE = {
    "unchecked": "past the check limit: each problem's 3 worst flagged ranges, up to 300 per report",
    "unclear": "nothing to compare with",
}
"""Under a cause badge when the check gave no result (the "no check for this kind" badge says it all)."""


def _short(text: str | None, limit: int = 90) -> str:
    """The first clause of a cause's reason ("saved mirrored (left-right)"), if it is short."""
    head = re.split(r"[:;]", text or "")[0].strip()
    return head if len(head) <= limit else ""


def _versioned(path: Path, rel: tuple[str, ...]) -> str:
    """Relative link to `path` (under the analysis directory `rel`) with ?v=<when it was written>."""
    return "/".join((*rel, path.name)) + f"?v={int(path.stat().st_mtime)}"


def _picture(result: dict, e: dict, rel: tuple[str, ...]) -> dict:
    """The picture `report` wrote of flagged range `e` (its file, relative to the root, and crop labels), or why
    there is none ({"why"})."""
    key = list(event_key(e))
    for p in result.get("pictures") or []:
        if p["kind"] == "event" and list(p["issue"]) == key:
            return {"file": "/".join((*rel, p["file"])), "panels": p["panels"]}
    if "pictures" not in result:
        return {"why": "no pictures: the report was built without them"}
    why = next((g["why"] for g in result.get("picture_gaps") or [] if list(g["issue"]) == key), None)
    return {"why": f"no picture: {why or 'made by an older version; rebuild the report'}"}


def _panel_label(text: str) -> str:
    """A crop's label, short enough for the index: "flagged", "normal", "other tissue", "unflagged", "flipped back"
    or "slice 1829"."""
    if "(flagged)" in text:
        return "flagged"
    if "flipped back" in text:
        return "flipped back"
    if "other tissue" in text:
        return "other tissue"
    if "normal sharpness" in text:
        return "normal"
    if "unflagged" in text:
        return "unflagged"
    return text.split(":")[0]


def summarize(run: Path, root: Path) -> dict:
    """One index row: where the analysis is, how much of the dataset it covers, issue counts per tier and its
    worst-looking issues."""
    result = json.loads((run / "events.json").read_text())
    issues = group_issues(result["events"])
    rel = run.relative_to(root).parts
    verdicts = {v: sum(i.get("verdict") == v for i in issues) for v in VERDICTS}
    exp = rel[0] if rel else run.name
    m = re.match(r"(\d{4})(\d{2})(\d{2})_(.+)", exp)
    return {
        "experiment": exp,
        "date": f"{m[1]}-{m[2]}-{m[3]}" if m else "",
        "sample": m[4] if m else exp,
        "verdicts": verdicts,
        "variant": "/".join(rel[1:-1]),
        "level": rel[-1] if len(rel) > 1 else f"s{result['level']}",
        "coverage": coverage(run, len(result["tiles_analyzed"])),
        "events": len(result["events"]),
        "tiers": {t: sum(i["tier"] == t for i in issues) for t in TIERS},
        "single": sum(len(i.get("tiles") or []) == 1 for i in issues),
        "issues": [
            {
                **{k: i.get(k) for k in ("tier", "kind", "scope", "reason", "verdict", "verdict_text", "effect")},
                **{k: i[k] for k in ("global_z", "stack_end", "tissue", "features", "fine_over_mid", "blur_margin") if k in i},
                "stacks": len(i.get("tiles") or []),
                "picture": _picture(result, result["events"][i["worst"]], rel),
                "verdict_short": _short(i.get("verdict_text")),
                "rank": list(issue_rank(i)),  # to rank problems across analyses as within one
                "checked": any(result["events"][k].get("evidence", {}).get("checks") for k in i["events"]),
            }
            for i in issues
        ],  # fmt: skip
        "tile_findings": len(result.get("tile_findings", [])),
        "lined_up": (result.get("seams") or {}).get("lined_up"),  # how well its stacks' overlaps line up
        # ?v=<when written>: Fileglancer sends no cache headers, so a browser may reuse a report it opened days
        # ago for hours; a link that changes with every rebuild fetches the new one.
        "report": _versioned(run / "report.html", rel) if (run / "report.html").exists() else None,
        "summary": _versioned(run / "summary.md", rel) if (run / "summary.md").exists() else None,
        "updated": datetime.fromtimestamp((run / "events.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
    }


def write_index(root: str | Path, log: Callable[[str], None] | None = None) -> Path:
    """Write `root`/index.html listing every analysis under `root`, and the how-it-works page beside it; returns the
    index's path. An analysis that cannot be read (its report being rewritten by another job, a file cut short) is
    left out, named at the foot of the page and to `log`: one of them does not cost the index the others."""
    root = Path(root)
    rows, unread = [], []
    for run in find_runs(root):
        try:
            rows.append(summarize(run, root))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as err:
            unread.append((run.relative_to(root).as_posix(), f"{type(err).__name__}: {err}"))
            if log:
                log(f"index: left out {run} ({unread[-1][1]}); rebuild its report")
    write_text_atomic(root / INDEX, render_index(rows, root.name, unread))
    path = root / INDEX
    how_it_works.write(root)
    return path


def _coverage(c: dict) -> tuple[str, str, bool]:
    """(tiles text, note, partial) for an analysis's coverage."""
    tiles = f"{c['analyzed']} of {c['total']}" if c["total"] is not None else f"{c['analyzed']} of ?"
    partial = c["total"] is None or c["analyzed"] < c["total"] or bool(c["limits"])
    note = ", ".join(c["limits"]) or ("all stacks" if not partial else "partial")
    return tiles, ("dataset.xml not found" if c["total"] is None else note), partial


def _issue_html(i: dict, extra: bool, stacks: int, link: str | None = None) -> str:
    """One problem as a table row: what (a `link` to it in its report), where (of `stacks` analyzed), how bad, its
    cause, and a picture of its worst flagged range."""
    e = html.escape
    measure = i["reason"].split(" · ")[0]  # e.g. "fine detail 20% of normal"; the rest is why it has its tier
    n = i.get("stacks") or 0
    z = i.get("global_z")
    where = f"{n} of {stacks} stacks" if n > 1 else f"{n} stack"
    at = f"every stack's {i['stack_end']} slice" if i.get("stack_end") else f"depth {z[0]}–{z[1]}" if z else ""
    v = verdict_key(i)
    cause = f'<span class="cause {e(v)}">{e(VERDICT_LABEL.get(v, v))}</span>'
    why = e(i.get("verdict_short") or WHY_NONE.get(v, ""))
    pic = i.get("picture") or {}
    if "file" in pic:
        k = len(pic["panels"])
        labels = [_panel_label(x) for x in pic["panels"]]
        heads = "".join(f"<span{' class=flagged' if t == 'flagged' else ''}>{e(t)}</span>" for t in labels)
        pic = (
            f'<a class="pic" href="{e(pic["file"])}" target="_blank" rel="noopener" style="width:{PIC_H * k + 3 * (k - 1)}px" '
            f'title="{e(" · ".join(pic["panels"]))}"><span class="heads" style="grid-template-columns:repeat({k},1fr)">'
            f'{heads}</span><img src="{e(pic["file"])}" alt="{e(" · ".join(pic["panels"]))}" loading="lazy"></a>'
        )
    else:
        pic = f'<span class="muted nopic">{e(pic.get("why", ""))}</span>'
    cls = ' class="extra"' if extra else ""
    name = f"<b>{e(kind_name(i['kind']))}</b>"
    if link:
        name = f'<a class="plink" href="{e(link)}" title="this problem in the report">{name}</a>'
    # Not an error (no tier): no badge, only its measurement.
    badge = f'<span class="tier {e(i["tier"])}">{e(tier_label(i["tier"]))}</span>' if i["tier"] else ""
    data = (
        f'data-tier="{e(i["tier"] or "")}" data-kind="{e(i["kind"])}" data-verdict="{e(v)}" '
        f'data-effect="{i.get("effect") or 0:.3f}" data-tissue="{i.get("tissue", 1):.3f}" data-features="{i.get("features", 1):.3f}" data-blur="{i.get("blur_margin", 1):.2f}"'
    )
    return (
        f"<tr {data}{cls}><td>{name}</td>"
        f'<td title="{e(scope_label(i["scope"]))}">{where}<div class="sub">{e(at)}</div></td>'
        f'<td>{badge}<div class="sub">{e(measure)}</div></td>'
        f'<td>{cause}<div class="sub" title="{e(i.get("verdict_text") or "")}">{why}</div></td><td>{pic}</td></tr>'
    )


def _run_html(r: dict) -> str:
    e = html.escape
    tiles, note, partial = _coverage(r["coverage"])
    n = len(r["issues"])
    issues = "".join(
        _issue_html(i, k >= SHOWN_ISSUES, r["coverage"]["analyzed"], r["report"] and f"{r['report']}#problem={k + 1}")
        for k, i in enumerate(r["issues"])
    )
    issues = issues or '<tr><td colspan="5" class="muted">no problems</td></tr>'
    single = f" ({r['single']} in single stacks)" if r.get("single") else ""
    more = (
        f'<span class="muted more">the worst {SHOWN_ISSUES} of {n} problems{single}: the report has them all</span>'
        if n > SHOWN_ISSUES
        else ""
    )
    href = e(r["report"]) if r["report"] else ""
    cover = f'<a class="cover" href="{href}" aria-label="open the report" tabindex="-1"></a>' if href else ""
    open_ = f'<a class="btn primary" href="{href}">open report →</a>' if href else ""
    return f"""<article class="run{" linked" if href else ""}" data-name="{e(r["experiment"].lower())}" data-date="{e(r["date"])}">{cover}
  <header><h2>{e(r["sample"])}</h2>
    <span class="meta"><span class="date">{e(r["date"])}</span> · <span class="level">{e(r["level"])}</span>
      <span class="variant">{e(r["variant"])}</span> · <span class="cov{" partial" if partial else ""}" title="{e(note)}">{tiles} stacks{"" if note == "all stacks" else " · " + e(note)}</span></span>
    <span class="spacer"></span>{open_}</header>
  <table class="problems">
    <colgroup><col class="c-what"><col class="c-where"><col class="c-tier"><col><col class="c-pic"></colgroup>
    <thead><tr><th>what</th><th>where</th><th>how bad</th><th>cause check</th><th>picture</th></tr></thead>
    <tbody>{issues}</tbody>
  </table>
  <footer>{more}<span class="spacer"></span>
    <span class="muted">{r["events"]} flagged ranges · updated {e(r["updated"])}</span>
    {f'<a href="{e(r["summary"])}">summary</a>' if r["summary"] else ""}</footer>
</article>"""


NOTE_ISSUES = 3
"""Problems per analysis in the index's notes for assistants."""
NOTE_WORST = 10
"""Problems in the index's notes ranked across every analysis."""


def index_notes(rows: list[dict]) -> str:
    """Plain text at the top of index.html for AI assistants reading the page (as `report.assistant_notes`): what
    the index is, the words, and each analysis with its worst problems, linked to them in its report."""
    e = html.escape

    def line(r: dict, k: int, i: dict) -> str:
        z = i.get("global_z")
        stacks = i.get("stacks") or 0
        bits = [kind_name(i["kind"]), tier_label(i["tier"]) if i["tier"] else VERDICT_LABEL["tissue"],
                i["reason"].split(" · ")[0], f"cause check: {VERDICT_LABEL[verdict_key(i)]}",
                f"{stacks} stack{'s' * (stacks != 1)}", *([f"depth {z[0]}-{z[1]}"] if z else [])]  # fmt: skip
        text = e(" · ".join(bits))
        return (
            f'<a href="{e(r["report"])}#problem={k + 1}">P{k + 1}</a>: {text}' if r["report"] else f"P{k + 1}: {text}"
        )

    ranked = sorted(((r, k, i) for r in rows for k, i in enumerate(r["issues"])), key=lambda x: x[2]["rank"])
    top = "".join(f"<li>{e(r['sample'])} ({e(r['level'])}) {line(r, k, i)}</li>" for r, k, i in ranked[:NOTE_WORST])
    items = []
    for r in rows:
        head = f"{r['sample']} ({r['date']}, {r['variant']}, {r['level']})"
        head = f'<a href="{e(r["report"])}">{e(head)}</a>' if r["report"] else e(head)
        n = len(r["issues"])
        worst = "; ".join(line(r, k, i) for k, i in enumerate(r["issues"][:NOTE_ISSUES]))
        seams = f", overlaps line up at {100 * r['lined_up']:.0f}%" if r.get("lined_up") is not None else ""
        items.append(f"<li>{head}: {n} problem{'s' * (n != 1)}, {r['tiers']['major']} major, "
                     f"{r['verdicts']['acquisition']} imaging errors{seams}{'. Worst: ' + worst if worst else ''}</li>")  # fmt: skip
    return (
        '<section id="for-assistants" class="for-assistants" aria-label="Notes for AI assistants">'
        "<h2>Notes for AI assistants</h2>"
        "<p>This is the index of liconn-err analyses: problems found in LICONN light-microscopy datasets. "
        "Each card is one analysis (a dataset at one pyramid level) with its worst problems; open report opens its "
        "report, and each problem's name links to that problem in it (report.html#problem=P, P1 the worst). In a "
        "report, the hash shows any problem, flagged range or slice (its own notes say how).</p>"
        f"<p>{e(ASSISTANT_WORDS)}</p><p>The {min(NOTE_WORST, len(ranked))} worst problems across every analysis on "
        "this page, ranked as within a report (how bad it looks, then how visible, then how many slices in all), so "
        f"the first is the worst problem in any dataset:</p><ol>{top}</ol>"
        f"<p>Every analysis on this page, newest first, with its own worst problems:</p><ol>{''.join(items)}</ol></section>"
    )


def index_data(rows: list[dict]) -> str:
    """Every analysis and its problems, compact, as JSON for the index's Ask Claude (its tools read it)."""
    out = []
    for r in rows:
        problems = []
        for k, i in enumerate(r["issues"]):
            z = i.get("global_z")
            problems.append({
                "problem": f"P{k + 1}", "link": f"{r['report']}#problem={k + 1}" if r["report"] else None,
                "what": kind_name(i["kind"]), "how_bad": tier_label(i["tier"]) if i["tier"] else "none (not an error)",
                "measure": i["reason"].split(" · ")[0], "cause": VERDICT_LABEL[verdict_key(i)],
                "stacks": i.get("stacks") or 0, "depth": z, "rank": i["rank"],
                **({"fine_against_mid_size_detail": i["fine_over_mid"]} if "fine_over_mid" in i else {}),
                # what the page's filters test (as the row's data- attributes), not passed on to Claude
                "on_page": [i["tier"] or "", i["kind"], verdict_key(i), round(i.get("tissue", 1), 3), round(i.get("features", 1), 3), i.get("blur_margin", 1)],
            })  # fmt: skip
        out.append({
            "analysis": r["sample"], "experiment": r["experiment"], "date": r["date"], "variant": r["variant"], "level": r["level"],
            "stacks": r["coverage"]["analyzed"], "problems": len(r["issues"]), "major": r["tiers"]["major"],
            "imaging_errors": r["verdicts"]["acquisition"], "flagged_ranges": r["events"],
            "lined_up": None if r.get("lined_up") is None else f"{100 * r['lined_up']:.0f}%",
            "report": r["report"], "worst": problems,
        })  # fmt: skip
    return json.dumps(out, separators=(",", ":")).replace("</", "<\\/")


def render_index(rows: list[dict], title: str, unread: list[tuple[str, str]] | None = None) -> str:
    """The index page of `rows` (`summarize`); `unread` are (directory, why) of analyses that could not be read."""
    rows = sorted(rows, key=lambda r: (r["date"], r["experiment"], r["variant"], r["level"]), reverse=True)
    body = "\n".join(_run_html(r) for r in rows) or '<p class="muted">No analyses yet.</p>'
    if unread:
        items = "".join(f"<li><code>{html.escape(d)}</code>: {html.escape(why)}</li>" for d, why in unread)
        body += (
            f'\n<section class="unread"><p class="muted">Not listed, because {len(unread)} analys'
            f"{'is' if len(unread) == 1 else 'es'} could not be read (rebuild with <code>liconn-err report</code>):</p>"
            f'<ul class="muted">{items}</ul></section>'
        )
    experiments = len({r["experiment"] for r in rows})
    major = sum(r["tiers"]["major"] for r in rows)
    acq = sum(r["verdicts"]["acquisition"] for r in rows)
    stats = (
        f"{experiments} experiment{'s' * (experiments != 1)} · {len(rows)} analys{'is' if len(rows) == 1 else 'es'} · "
        f'<b id="n-major">{major}</b> major problem{"s" * (major != 1)} · '
        f'<b id="n-acq">{acq}</b> imaging error{"s" * (acq != 1)}'
    )
    latest = max((r["updated"] for r in rows), default="")
    issues = [i for r in rows for i in r["issues"]]

    def menu(key: str, label: str, values: list[tuple[str, str]]) -> str:
        count = {v: sum((verdict_key(i) if key == "verdict" else i.get(key)) == v for i in issues) for v, _ in values}
        opts = "".join(
            f'<option value="{html.escape(v)}">{html.escape(text)} ({count[v]})</option>'
            for v, text in values
            if count[v]
        )
        return f'<label>{label} <select data-f="{key}"><option value="">any</option>{opts}</select></label>'

    kinds = sorted({i["kind"] for i in issues})
    filters = (
        menu("tier", "how bad", [(t, tier_label(t)) for t in TIERS])
        + menu("kind", "what", [(k, kind_name(k)) for k in kinds])
        + menu("verdict", "cause check", [(v, VERDICT_LABEL[v]) for v in VERDICTS])
    )
    return (
        with_shared(_PAGE)
        .replace("__NOTES__", index_notes(rows))
        .replace("__TITLE__", html.escape(title))
        .replace("__FILTERS__", filters)
        .replace("__STATS__", stats)
        .replace("__SHOWN__", str(SHOWN_ISSUES))
        .replace("__LATEST__", html.escape(latest))
        .replace("__BODY__", body)
        .replace("__WORDS__", json.dumps(ASSISTANT_WORDS))
        .replace("__INDEX_DATA__", index_data(rows))
    )


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>liconn-err · __TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root { color-scheme: dark; --page: #0a0b0c; --surface-1: #111315; --surface-2: #1a1d20; --rule: #25282c;
  --text: #ebe8e1; --text-2: #a8a59d; --muted: #77746d; --link: #f0b460;
  --major: #e66767; --minor: #c98500; --sample: #c98500; --tissue: #199e70;
  --text-primary: var(--text); --text-secondary: var(--text-2); --text-muted: var(--muted); --axis: #3a3e43; }
:root[data-theme="light"] { color-scheme: light; --page: #f3f1ea; --surface-1: #fbfaf6; --surface-2: #e9e6dc;
  --rule: #dcd8cc; --text: #17160f; --text-2: #4e4b43; --muted: #7c786e; --link: #8a4700;
  --major: #e34948; --minor: #a86b00; --sample: #a86b00; --tissue: #1b8f63; --axis: #b8b3a5; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text);
  font: 14px/1.5 "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 28px 16px 56px; }
a { color: var(--link); text-decoration: none; } a:hover { text-decoration: underline; }
.mono, .level, .cov, .tier, .date, .btn, .filters button, .n {
  font-family: "IBM Plex Mono", ui-monospace, monospace; }
.muted { color: var(--muted); font-size: 12px; }
.top-bar { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); padding-bottom: 16px; }
.brand { font: 600 13px "IBM Plex Mono", ui-monospace, monospace; letter-spacing: 0.12em; color: var(--link); }
h1 { font-size: 20px; font-weight: 500; margin: 0; }
.top-bar .spacer { flex: 1; }
.theme { font: 11px "IBM Plex Mono", ui-monospace, monospace; letter-spacing: 0.06em; text-transform: uppercase; background: none;
  color: var(--text-2); border: 1px solid var(--rule); border-radius: 3px; padding: 4px 10px; cursor: pointer; }
.stats { color: var(--text-2); font-size: 13px; margin: 14px 0 0; }
.stats b { color: var(--text); font-weight: 600; }
details.legend { color: var(--text-2); font-size: 13px; margin: 8px 0 0; max-width: 820px; }
details.legend summary { cursor: pointer; color: var(--muted); font-size: 12px; }
details.legend p { margin: 6px 0; }
.keys { display: flex; gap: 28px; flex-wrap: wrap; margin: 8px 0; }
.keys table { border-collapse: collapse; font-size: 12px; }
.keys th { text-align: left; font: 500 10px "IBM Plex Mono", ui-monospace, monospace; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--muted); padding: 0 0 4px; }
.keys td { padding: 3px 12px 3px 0; vertical-align: top; }
.keys td:first-child { white-space: nowrap; }
.filters { display: flex; gap: 6px; flex-wrap: wrap; margin: 18px 0 4px; align-items: center; }
.filters button { font-size: 11px; background: none; color: var(--text-2); border: 1px solid var(--rule); border-radius: 3px;
  padding: 3px 9px; cursor: pointer; }
.filters label { font-size: 12px; color: var(--muted); }
.filters .brk { flex-basis: 100%; height: 0; }
.filters .lim { display: inline-flex; align-items: center; gap: 8px; margin-right: 14px; }
.filters .lim input { width: 150px; margin: 0; padding: 0; border: 0; background: none; }
.filters .lim output { min-width: 3ch; }
.filters .sort { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; }
.filters select { font: 12px "IBM Plex Mono", ui-monospace, monospace; background: var(--surface-1); color: var(--text);
  border: 1px solid var(--rule); border-radius: 3px; padding: 2px 6px; margin-left: 4px; }
.filters .c { color: var(--muted); }
.filters .sep { width: 1px; align-self: stretch; background: var(--rule); margin: 0 2px; }
.filters input { font: 12px "IBM Plex Mono", ui-monospace, monospace; background: var(--surface-1); color: var(--text);
  border: 1px solid var(--rule); border-radius: 3px; padding: 3px 8px; width: 150px; }
table.problems tr[hidden], .more[hidden] { display: none; }
.sort { margin-left: auto; font-size: 12px; color: var(--muted); }
.sort select { font: 12px "IBM Plex Mono", ui-monospace, monospace; background: var(--surface-1); color: var(--text);
  border: 1px solid var(--rule); border-radius: 3px; padding: 2px 6px; }
.run { position: relative; background: var(--surface-1); border: 1px solid var(--rule); border-radius: 6px; margin: 12px 0;
  padding: 12px 16px 10px; }
.run[hidden] { display: none; }
.run.linked:hover { border-color: var(--link); }
.run .cover { position: absolute; inset: 0; z-index: 0; }
.run a:not(.cover) { position: relative; z-index: 1; }
.run header { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.run h2 { font-size: 16px; font-weight: 600; margin: 0; }
.meta { color: var(--text-2); font-size: 12px; }
.spacer { flex: 1; }
.level { color: var(--text); }
.cov.partial { color: var(--minor); }
.tier { font: 500 11px "IBM Plex Mono", ui-monospace, monospace; border: 1px solid currentColor; border-radius: 3px;
  padding: 0 5px; display: inline-block; min-width: 46px; text-align: center; }
.ends { display: inline-flex; flex-direction: column; vertical-align: top; }
.endrow { display: flex; justify-content: space-between; font-size: 10px; opacity: 0.7; line-height: 1.2; }
.tier.major { color: var(--major); } .tier.minor { color: var(--minor); } .tier.note, .tier.unjudged { color: var(--muted); } .tier.unjudged { border-style: dashed; }
table.problems td .tier { min-width: 0; }
table.problems { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 10px 0 8px; font-size: 13px; }
table.problems col.c-what { width: 15%; } table.problems col.c-where { width: 15%; }
table.problems col.c-tier { width: 20%; } table.problems col.c-pic { width: 240px; }
table.problems a.pic { display: block; } table.problems a.pic img { display: block; width: 100%; border-radius: 2px; }
table.problems a.pic .heads { display: grid; gap: 3px; font: 10px "IBM Plex Mono", ui-monospace, monospace; color: var(--muted);
  white-space: nowrap; overflow: hidden; margin-bottom: 2px; }
table.problems a.pic .heads span { overflow: hidden; text-overflow: ellipsis; }
table.problems a.pic .heads .flagged { color: var(--major); }
table.problems .nopic { font-size: 12px; }
table.problems th { text-align: left; font: 500 10px "IBM Plex Mono", ui-monospace, monospace; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--muted); padding: 0 10px 6px 0; border-bottom: 1px solid var(--rule); }
table.problems td { padding: 7px 10px 7px 0; vertical-align: top; border-bottom: 1px solid var(--rule); }
table.problems tbody tr:last-child td { border-bottom: none; }
table.problems .sub { color: var(--text-2); font-size: 12px; margin-top: 1px; }
table.problems td.why { color: var(--text-2); font-size: 12px; }
.cause { font-weight: 500; } .cause::before { content: "● "; font-size: 10px; vertical-align: 1px; }
.cause.acquisition { color: var(--major); } .cause.depth { color: var(--minor); } .cause.sample { color: var(--sample); }
.cause.tissue { color: var(--tissue); } .cause.unclear, .cause.unchecked, .cause.notest { color: var(--muted); }
@media (max-width: 760px) { table.problems col.c-what { width: 30%; } table.problems col.c-where, table.problems col.c-pic,
  table.problems th:nth-child(2), table.problems td:nth-child(2), table.problems th:nth-child(5), table.problems td:nth-child(5) { display: none; } }
.run footer { display: flex; gap: 10px; flex-wrap: wrap; align-items: baseline; border-top: 1px solid var(--rule);
  padding-top: 8px; font-size: 12px; }
.n.major { color: var(--major); } .n.minor { color: var(--minor); } .n.note { color: var(--muted); }
.btn { font-size: 12px; font-weight: 500; letter-spacing: 0.04em; border: 1px solid var(--link); border-radius: 3px;
  padding: 5px 14px; background: var(--link); color: var(--page); white-space: nowrap; }
.btn:hover { text-decoration: none; filter: brightness(1.1); }
.top-bar .theme + .theme { margin-left: -6px; }
.for-assistants { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: normal; }
table.problems a.plink { color: inherit; } table.problems a.plink:hover { color: var(--link); }
/*__TOUR_CSS__*/
/*__CHAT_CSS__*/
</style>
<script>try { const t = localStorage.getItem("liconn-err-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) {}</script>
</head>
<body>__NOTES__<main>
<div class="top-bar"><span class="brand">LICONN-ERR</span><h1>analyses</h1><span class="muted">updated __LATEST__</span>
  <span class="spacer"></span><a class="theme" id="howto" href="how-it-works.html" title="Every check, from one line to its math">how it's measured</a>
  <button class="theme" id="ask" type="button" title="Questions across every analysis, with your own Anthropic API key">ask claude</button>
  <button class="theme" id="tour" type="button" title="Walk through the parts of this page">tour</button>
  <button class="theme" id="theme" type="button">light</button></div>
<p class="stats">__STATS__ · click an analysis to open its report</p>
<details class="legend"><summary>how to read this</summary>
<p>Each card is one analysis (a dataset at one pyramid level) with its worst problems. The report has every problem,
with pictures and a 3D viewer; <b>summary</b> is a plain table.</p>
<div class="keys">
<table><thead><tr><th colspan="2">the words</th></tr></thead><tbody>
<tr><td><b>stack</b></td><td>one xy position of the microscope, imaged through all its depths: a pile of slices</td></tr>
<tr><td><b>slice</b></td><td>one image in a stack</td></tr>
<tr><td><b>depth</b></td><td>a slice's height in the whole sample, in slices from the shallowest stack's first slice</td></tr>
<tr><td><b>flagged</b></td><td>every slice of every stack is measured (sharpness, shift, spacing, brightness, …); a slice is flagged when it is unusual for its own stack</td></tr>
<tr><td><b>flagged range</b></td><td>one stack's consecutive flagged slices of one kind, e.g. stack 139, slices 241–389</td></tr>
<tr><td><b>problem</b></td><td>one row: the flagged ranges that belong together, i.e. the same kind at the same depth in neighbouring stacks, or of one kind in single stacks</td></tr>
<tr><td><b>cause check</b></td><td>for the worst problems, the full-resolution images are read again: the overlap with the neighbouring stack (the same tissue imaged twice), the sharpest edges, the whole image against one region, a slice flipped back. Its result is the <b>cause check</b> column</td></tr>
<tr><td><b>fine detail 19% of normal</b></td><td>the slice has 19% of the fine detail its stack normally has</td></tr>
</tbody></table>
<table><thead><tr><th colspan="2">how bad: how visible, over how many slices, and where</th></tr></thead><tbody>
<tr><td><span class="tier major">major</span></td><td>obvious over 10 or more slices (all its stacks together), or a bad slice in the middle of a stack</td></tr>
<tr><td><span class="tier minor">minor</span></td><td>visible up close; obvious in under 10 slices; a bad slice only at a stack's first or last slice; or its size not measured</td></tr>
<tr><td><span class="tier note">faint</span></td><td>barely visible</td></tr>
<tr><td><span class="tier unjudged">can't judge</span></td><td>not a level of how bad: measured at the tissue surface, or on a slice that is mostly empty or mostly haze, so it is not rated</td></tr>
<tr><td class="muted">no badge</td><td>not an error: the cause check found the tissue's look, so how bad does not apply and it is not counted</td></tr>
</tbody></table>
<table><thead><tr><th colspan="2">cause check: what it found</th></tr></thead><tbody>
<tr><td><span class="cause acquisition">imaging error</span></td><td>the microscope recorded it badly: the neighbouring stack images the same tissue fine, even the sharpest edges are blurred, or a slice was saved wrong</td></tr>
<tr><td><span class="cause depth">neighbours have it too</span></td><td>the neighbouring stack, imaging the same tissue, is just as affected: the sample or the light path at this depth, or the tissue itself having less small structure there; not one stack's recording. Re-imaging one stack won't change it</td></tr>
<tr><td><span class="cause sample">sample moved</span></td><td>part of the tissue shifted on its own; a stage move shifts the whole image</td></tr>
<tr><td><span class="cause tissue">not an error</span></td><td>the image is as sharp as usual (its sharpest edges are intact); the tissue just has less fine texture there</td></tr>
<tr><td><span class="cause unclear">inconclusive</span></td><td>the check ran but settled nothing: its comparisons disagree, or there was nothing to compare with</td></tr>
<tr><td><span class="cause unchecked">not checked</span></td><td>a check exists, but it only runs on each problem's 3 worst flagged ranges, up to 300 per report</td></tr>
<tr><td><span class="cause notest">no check for this kind</span></td><td>only blur, spacing jumps, sideways shifts and bad slices have a cause check so far</td></tr>
</tbody></table>
</div>
<p><b>picture</b>: the problem's worst flagged range, its worst slice next to a normal one (or, for a bad slice, the
slices around it), at one contrast; click it for full size. Hover a cause for the numbers. The stack count turns
amber when only part of a dataset was analyzed.</p>
</details>
<div class="filters" role="group" aria-label="Show problems">
  <input type="search" id="q" placeholder="experiment…" aria-label="filter experiments by name">
  __FILTERS__
  <span class="brk"></span>
  <label class="lim" title="Keeps the problems whose worst (pictured) range was measured, at its worst slice, where at least this much of the slice was tissue; the rest are hidden (the share of its 40 patches that are tissue; for a check between two slices, the lower of the two). Shared with the reports.">keep problems on slices with at least
    <input type="range" id="tissue-min" min="0" max="100" step="5" value="0"> <output id="tissue-out">0%</output> tissue</label>
  <label class="lim" title="Keeps the problems whose worst (pictured) range was measured, at its worst slice, where at least this share of the slice's patches had features; the rest are hidden. Features (structure at the mid sizes, not smooth haze). Shared with the reports.">and structure in at least
    <input type="range" id="features-min" min="0" max="100" step="5" value="0"> <output id="features-out">0%</output> of the slice</label>
  <label class="lim" title="Optional: tells blur from a change of tissue, for the problems of less fine detail only. Blur removes the fine detail (2 to 4 µm) before the mid-size detail (4 to 13 µm); other tissue changes both alike. Blur-like by 20% means that at the problem's worst slice the fine detail fell 20% further than the mid-size detail. This keeps the problems that are blur-like by at least the chosen amount. Problems with under 25% of their fine detail left always stay (too little left to compare), and so do all other kinds. A hint, not validated against cases judged by eye. Shared with the reports.">Hide “less fine detail” problems that look like different tissue, not blur. How strict:
    <span class="ends"><input type="range" id="blur-min" min="0" max="40" step="5" value="0"><span class="endrow"><span>off: hides none</span><span>strictest: keeps only clear blur</span></span></span> <output id="blur-out">0%</output></label>
  <span class="muted" id="shown"></span>
  <label class="sort">sort <select id="sort" aria-label="sort analyses">
    <option value="date">newest first</option>
    <option value="worst">worst first</option>
    <option value="problems">most problems</option>
    <option value="acquisition">most imaging errors</option>
    <option value="name">name</option>
  </select></label>
</div>
<div id="runs">
__BODY__
</div>
<script id="index-data" type="application/json">__INDEX_DATA__</script>
</main>
<script>
// Filters: issues by tier, kind and evidence (several in one group: any of them; across groups: all), experiments
// by name. Without an issue filter each card shows its first four issues; with one, every matching issue, and
// cards without any are hidden.
const SHOWN_ISSUES = __SHOWN__;
const F = {tier: "", kind: "", verdict: ""};
// The tissue and features sliders are shared with the reports (same browser): a problem stays when its worst (pictured) range
// has at least this share of tissue patches, and of patches with features.
const LIMITS_KEY = "liconn-err-limits";
const L = {tissue: 0, features: 0, blur: 0};
function readLimits() {
  try { const l = JSON.parse(localStorage.getItem(LIMITS_KEY)) || {}; L.tissue = Math.max(0, Math.min(1, +l.tissue || 0)); L.features = Math.max(0, Math.min(1, +l.features || 0)); L.blur = Math.max(0, Math.min(1, +l.blur || 0)); } catch (e) {}
}
readLimits();
const limitOk = li => +li.dataset.tissue >= L.tissue - 1e-9 && +li.dataset.features >= L.features - 1e-9 && +li.dataset.blur >= L.blur - 1e-9;
function syncLimits() {
  const t = Math.round(L.tissue * 100), f = Math.round(L.features * 100), b = Math.round(L.blur * 100);
  document.getElementById("blur-min").value = b; document.getElementById("blur-out").textContent = `${b}%`;
  document.getElementById("tissue-min").value = t; document.getElementById("tissue-out").textContent = `${t}%`;
  document.getElementById("features-min").value = f; document.getElementById("features-out").textContent = `${f}%`;
}
function filterRuns() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const active = Object.values(F).some(Boolean);
  const limited = L.tissue > 0 || L.features > 0 || L.blur > 0;
  const match = li => limitOk(li) && Object.entries(F).every(([k, v]) => !v || li.dataset[k] === v);
  let shown = 0, major = 0, acq = 0, left = 0, all = 0;
  document.querySelectorAll(".run").forEach(run => {
    let hits = 0, listed = 0;
    run.querySelectorAll("table.problems tr[data-kind]").forEach(li => {
      const ok = match(li);
      hits += ok;
      all++;
      if (limitOk(li)) { left++; major += li.dataset.tier === "major"; acq += li.dataset.verdict === "acquisition"; }
      li.hidden = active ? !ok : !(ok && listed++ < SHOWN_ISSUES);
    });
    const more = run.querySelector(".more");
    if (more) more.hidden = active || hits <= SHOWN_ISSUES;
    run.hidden = (active || limited) && !hits || (q && !run.dataset.name.includes(q));
    shown += !run.hidden;
  });
  document.getElementById("n-major").textContent = major;
  document.getElementById("n-acq").textContent = acq;
  syncLimits();
  const total = document.querySelectorAll(".run").length;
  const parts = [shown === total ? "" : `${shown} of ${total} analyses`, limited ? `${left} of ${all} problems shown` : ""];
  document.getElementById("shown").textContent = parts.filter(Boolean).join(" · ");
}
document.querySelectorAll(".filters select[data-f]").forEach(sel => sel.addEventListener("change", () => {
  F[sel.dataset.f] = sel.value;
  applyFilters();
}));
document.getElementById("q").addEventListener("input", applyFilters);
for (const [id, key] of [["tissue-min", "tissue"], ["features-min", "features"], ["blur-min", "blur"]]) {
  document.getElementById(id).addEventListener("input", ev => {
    L[key] = (Number(ev.target.value) || 0) / 100;
    try { localStorage.setItem(LIMITS_KEY, JSON.stringify(L)); } catch (e) {}
    applyFilters();
  });
}
window.addEventListener("storage", ev => { if (ev.key === LIMITS_KEY) { readLimits(); applyFilters(); } });
// Sorting counts only the problems the filters show: with "blur" picked, "worst first" ranks by the worst blur.
// Worst first: the most major, then minor, then faint, then can't-judge problems, then the worst-looking one.
const TIER_ORDER = ["major", "minor", "note", "unjudged"];
function sortKey(run, by) {
  const active = Object.values(F).some(Boolean);
  const shown = [...run.querySelectorAll("table.problems tr[data-kind]")].filter(li => !active || !li.hidden);
  if (by === "worst") return [...TIER_ORDER.map(t => -shown.filter(li => li.dataset.tier === t).length),
    -Math.max(0, ...shown.map(li => +li.dataset.effect))];
  if (by === "problems") return [-shown.length];
  if (by === "acquisition") return [-shown.filter(li => li.dataset.verdict === "acquisition").length, -shown.length];
  if (by === "name") return [run.dataset.name];
  return [run.dataset.date ? -Date.parse(run.dataset.date) : 0, run.dataset.name];
}
function applySort() {
  const by = document.getElementById("sort").value;
  const host = document.getElementById("runs");
  const cmp = (a, b) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1; return 0; };
  [...host.querySelectorAll(".run")].map(r => [sortKey(r, by), r]).sort((x, y) => cmp(x[0], y[0]))
    .forEach(([, r]) => host.appendChild(r));
  try { localStorage.setItem("liconn-err-sort", by); } catch (e) {}
}
try { const s = localStorage.getItem("liconn-err-sort"); if (s) document.getElementById("sort").value = s; } catch (e) {}
document.getElementById("sort").addEventListener("change", applySort);
function applyFilters() { filterRuns(); applySort(); }
applyFilters();
const btn = document.getElementById("theme");
const paint = () => { btn.textContent = document.documentElement.dataset.theme === "light" ? "dark" : "light"; };
btn.addEventListener("click", () => {
  const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("liconn-err-theme", t); } catch (e) {}
  paint();
});
paint();
// ---- Tour: as in the report, each step outlines one part of the page and says what it does.
const TOUR = [
  [".stats", "Everything at a glance",
   "How many experiments and analyses there are, and how many <b>major</b> problems and <b>imaging errors</b> they " +
   "have in all. An analysis is one dataset at one pyramid level."],
  ["details.legend", "What the words mean",
   "Open it for stack, slice, flagged range and problem, for how bad (major, minor, faint; or can't judge) and for the causes."],
  [".filters", "Find and sort",
   "Find an experiment by name, show only some problems (how bad, what, cause), and sort the analyses: newest, " +
   "worst or most imaging errors first. Sorting counts only the problems shown."],
  [".run:not([hidden])", "One analysis",
   "A dataset with its worst problems, worst first: what it is, where (stacks and depth), how bad, its cause and a " +
   "picture of its worst flagged range (click it for full size). Click anywhere else on the card to open the report."],
  [".run:not([hidden]) .btn", "The report",
   "Every problem, charts of every score by stack and depth, pictures, and a viewer at full resolution. It has its " +
   "own tour. <b>summary</b>, at the bottom of the card, is the same as a plain table."],
  ["#ask", "Ask Claude",
   "Questions across every analysis in your own words (“which dataset has the most imaging errors?”, “take me to " +
   "the worst blur in Fly-B”), answered from this page's data; it can open a report at a problem. It needs your own " +
   "Anthropic API key, kept in this tab only."],
  ["#howto", "How it's measured",
   "Every check explained, from one line (\u201cblur = fine detail lost against the stack's normal\u201d) to its math, " +
   "with the numbers the reports use. Link a section to explain it to someone."],
  ["#theme", "Light or dark", "Switch the page between dark and light."],
];
/*__TOUR_JS__*/
makeTour(TOUR, document.getElementById("tour"));
/*__CHAT_JS__*/
// ---- Ask Claude: the index's tools (chat.js: indexTools, shared with the reports), from the analyses' data below.
const INDEX = JSON.parse(document.getElementById("index-data").textContent);
const INDEX_WORDS = __WORDS__;  // report.ASSISTANT_WORDS
// The page's filters, for Claude: which are on, in words ("" for none), and whether a problem passes them (as
// filterRuns above: the menus, the two sliders and the name box).
function pageFilters() {
  const bits = [];
  document.querySelectorAll(".filters select[data-f]").forEach(sel => {
    if (sel.value) bits.push(`${sel.parentElement.firstChild.textContent.trim()}: ${sel.selectedOptions[0].textContent.split(" (")[0]}`);
  });
  if (L.tissue > 0) bits.push(`slices at least ${Math.round(L.tissue * 100)}% tissue`);
  if (L.features > 0) bits.push(`structure in at least ${Math.round(L.features * 100)}% of the slice`);
  if (L.blur > 0) bits.push(`less fine detail only where blur-like by at least ${Math.round(L.blur * 100)}% (its fine detail fell that much further than its mid-size detail), or where under 25% of the fine detail is left`);
  const q = document.getElementById("q").value.trim();
  if (q) bits.push(`experiment name contains "${q}"`);
  return bits.join("; ");
}
function shownOnPage(a, p) {
  const [tier, kind, verdict, tissue, features, blur = 1] = p.on_page;
  const q = document.getElementById("q").value.trim().toLowerCase();
  return (!F.tier || tier === F.tier) && (!F.kind || kind === F.kind) && (!F.verdict || verdict === F.verdict) &&
    tissue >= L.tissue - 1e-9 && features >= L.features - 1e-9 && blur >= L.blur - 1e-9 && (!q || String(a.experiment).toLowerCase().includes(q));
}
const ACROSS = indexTools(() => INDEX, {filters: pageFilters, shown: shownOnPage});
const INDEX_SYSTEM = `You are the assistant on the index of liconn-err analyses, a web page someone is reading: it lists
every analysis (a LICONN light-microscopy dataset at one pyramid level) with its problems. Answer their questions
across the analyses and open a report for them.

${INDEX_WORDS}

How to work:
- Every fact (numbers, problems, causes) comes from the tools; never guess one. Within an analysis, problems are
  P1, P2, ... worst first; find_problems ranks them across analyses the same way.
- A question may start with <on_screen>: the filters the reader has set on the page. While any is on, find_problems
  searches only the problems the page shows, and says so (page_filters, hidden_by_page_filters): say in your reply
  that the answer is within those filters. Pass ignore_page_filters when the reader asks about everything.
- When the reader wants to see something, call open_report: the report opens in this tab, at that problem, once you
  have replied; say what it will show.
- Reply briefly and plainly: a few sentences or a short list, with the numbers that answer the question. Write each
  problem as a link with its link field exactly, e.g. [sample_A P17](its link).`;
const chat = makeChat(document.getElementById("ask"), {system: INDEX_SYSTEM, tools: ACROSS.tools,
  run: async (name, q) => { const r = await ACROSS.run(name, q); if (r === undefined) throw new Error(`no tool ${name}`); return r; },
  context: () => { const f = pageFilters(); return f ? `Filters on the page: ${f}. ${document.getElementById("shown").textContent}` : ""; },
  placeholder: "Ask across every analysis…", intro: "Ask across every analysis, e.g. “what's the worst error in any " +
    "dataset?”, “which dataset's stacks line up worst?” or “take me to the worst imaging error in Fly-B”.",
  ours: url => INDEX.some(a => a.report && new URL(a.report, location.href).pathname === url.pathname),
  // The report opens a moment after the reply, with the conversation and the key (chat.js: handOff).
  done: () => { const url = ACROSS.take(); if (url) setTimeout(() => chat.handOff(url), 1500); }});
</script>
</body></html>
"""
