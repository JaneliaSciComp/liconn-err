# Getting started

## Install

```bash
git clone https://github.com/JaneliaSciComp/liconn-err.git
cd liconn-err
uv sync --frozen
```

## Try it without data

```bash
uv run liconn-err demo demo/
```

This simulates three small stacks with five known errors, analyzes them in
about five minutes, and writes `demo/report/report.html`
([CLI](reference/cli.md#liconn-err-demo)). Its result is here:
[the report](demo/simulated/report/report.html) and
[the index page](demo/index.html).

## Analyze a dataset

The input is a BigStitcher project: a `dataset.xml` with its stacks as
OME-Zarr (v0.5, zarr v3) or N5 ([Input layout](data.md#input-layout)).

```bash
uv run liconn-err analyze /path/to/<experiment>/dataset.xml --out results/sample
```

| option | what it does |
|---|---|
| `--level 2` | pyramid level to analyze (default 2: about 0.63 µm pixels) |
| `--workers 6 --threads 2` | stacks in parallel, and threads for each |
| `--tiles 124,125` | only these stacks (ids from the `dataset.xml`) |
| `--z-start`, `--z-stop`, `--crop` | only part of each stack |
| `--overwrite` | measure again; otherwise finished stacks are skipped |
| `--no-report` | measure only |

**How long.** About 5 slices per core-second: a 4096 × 2560 × 2501 stack is
about 8 core-minutes, and 30 stacks take about 20 minutes with six workers.
For hundreds of stacks, see [Running on a cluster](cluster.md).

**Seams.** To also check that neighbouring stacks line up where they overlap,
run `uv run liconn-err seams results/sample` afterwards
([Seams between stacks](detection.md#seams-between-stacks)).

**Many datasets.** Set a shared `root` in the
[config file](data.md#local-configuration) instead of `--out`. Each dataset
gets its own directory there, and `ROOT/index.html` lists every analysis.

**Images in the viewer.** The report's embedded Neuroglancer viewer loads the
stacks through Fileglancer data links, also set in the config file. Without
them the viewer is empty; everything else works.

## What it writes

```
results/sample/
  report.html     the report: open it in a browser
  summary.md      the same problems as text
  events.json     every flagged range, as data
  metrics/        per-slice measurements, one CSV per stack
  scores/         per-slice scores and flagged-slice masks
  thumbs/         the pictures
  volumes/        error volumes for the viewer
  run.json, evidence.json, seams.json, trends.json   settings and caches
```

## Reading the report

The **tour** button (top right) walks through the page. **what the words
mean**, above the problems, defines each term. In short:

- A **flagged range** is one stack's run of flagged slices of one kind.
- A **problem** is the flagged ranges that belong together, counted once
  however many stacks it shows in. Problems are numbered P1, P2, … worst
  first.
- **How bad**: major, minor or faint. **Can't judge** means too little tissue
  to rate it ([Ranking](detection.md#ranking-how-bad-it-looks-not-how-high-it-scores)).
- **Cause**: imaging error, neighbours have it too, sample moved, not an
  error, or not checked
  ([Cause check](detection.md#cause-check-imaging-error-sample-or-tissue)).
- **Less fine detail** names what was measured. Blur gives it, and so does
  tissue with less small structure. The cause says which, where it can.

The page has five parts:

| part | what it shows |
|---|---|
| Stack map | the stacks as placed; a selected problem's stacks light up |
| Problems | one card per problem: what, where, how bad, cause, a picture |
| Scores | stacks × depth heatmaps of each score, with the flagged ranges outlined |
| Stack outliers | stacks unlike the others as a whole |
| Every flagged range | a sortable table |

Things to click:

- A problem, a heatmap cell, a picture or a **show** button jumps the viewer
  there.
- **prev** / **next** (or `n` / `p`) step through every flagged range, worst
  first.
- The buttons above the problems filter by how bad, kind and cause.
- Drag across a chart to zoom into a depth range.

Three sliders hide problems that say little:

| slider | keeps |
|---|---|
| at least … tissue | problems measured where that much of the slice is tissue |
| structure in at least … of the slice | problems measured on structure, not smooth haze |
| hide tissue-like "less fine detail" | problems that look like blur, not a change of tissue ([Blur or other tissue?](detection.md#flagged-ranges-and-their-kinds)) |

The sliders are shared between the index and every report in the same
browser.

## Sharing a place

The address bar follows what you look at, so copying it shares it:

| address | opens at |
|---|---|
| `report.html#problem=3` | problem P3's worst slice (`&at=first`, `&at=last`) |
| `report.html#range=31` | flagged range #31 |
| `report.html#stack=448&slice=6347` | a stack and slice |

Filters go in the address too: `&kind=blur,seam`,
`&bad=major,minor,faint,unjudged`, `&cause=acquisition`,
`&tissue=70&features=50&blur=15`, `&depths=200-450`.

## Ask Claude

**Ask Claude** (top right of a report and of the index) opens a chat that
answers from the page's own data and can jump the viewer: "which problems are
imaging errors?", "take me to the worst seam".

- It needs your own Anthropic API key, billed per question.
- Your questions and what Claude looks up on the page go to Anthropic, and
  nowhere else.
- The key stays in the browser tab. On a site shared with others, such as
  Fileglancer, another page of that site could read it: give the key a spend
  limit.
- It searches only the problems the filters show; ask "in all problems" for
  everything.

The pages also carry hidden notes for AI assistants that read web pages, so
a browser assistant can answer the same questions without a key.

## See the errors in 3D

```bash
uv sync --frozen --extra serve
uv run liconn-err serve results/sample
```

This serves the scores as volumes over the stacks, computed on the fly, with
the report at the printed `/report` address
([Live error overlays](data.md#live-error-overlays)).

## Re-run detection only

```bash
uv run liconn-err report results/sample
```

`report` reads the saved measurements and small crops of the images: 1 to 5
minutes for 30 stacks, 40 to 60 minutes for 400 to 550 stacks.

## Links for any path

```bash
uv run liconn-err link /path/to/<experiment>/dataset.xml --tile 124 --z 1500
```
