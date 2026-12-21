# For developers

For whoever changes the code. Read [Getting started](getting-started.md) and run
it on one dataset first, then this page, then [Metrics](metrics.md) and
[Detection](detection.md) for what each number means.

## What you need besides the repository

- **A local config file**, `liconn-err.toml` (gitignored): the output `root`,
  Fileglancer data links (directory → key) and file shares
  ([Local configuration](data.md#local-configuration)). Paths and keys are
  never committed: code, tests and docs use made-up paths (`/path/to/...`).
- **Read access to the acquisitions**, and a Fileglancer data link for them and
  one for `root`, made in Fileglancer by someone who can read that directory.
  Without links the reports still work, but the viewer has no stacks and no
  overlays.
- **The reference analyses** of Mouse-A (a blurry stripe) and Mouse-B (clean)
  under `root`, for `tests/test_realdata.py` ([Validation](validation.md)).
- `CLAUDE.md` holds the conventions for AI-assisted sessions; a gitignored
  `CLAUDE.local.md` beside it can hold where the datasets and results are.

## How it fits together

```
dataset.xml
  │ analyze      run.py → analyzer.py (+ spectral.py), one stack per worker, one slice at a time
  ▼
metrics/tile_<s>.csv            per-slice metrics           (Metrics)
metrics/tile_<s>_patches.npz    per-patch grids
metrics/tile_<s>.json, run.json settings used
  │ report       report.build_report, from the saved metrics only (plus small reads below)
  ├─ qc.tile_metrics            patch metrics again, over tissue patches (tissue floor)
  ├─ detect.detect              per-stack scores and flagged ranges  → scores/tile_<s>.csv
  ├─ seams.seam_events          seams between stacks, from seams.json when `seams` has been run
  ├─ attribution.attribute      how far each spreads, usual causes, how bad; stack outliers
  ├─ report.group_issues        problems
  ├─ evidence.gather            the cause check: reads crops of the images  → evidence.json (cache)
  ├─ preview                    pictures                                    → thumbs/
  ├─ qc.write_volumes, write_flagged  error volumes                         → volumes/
  └─ events.json, summary.md, report.html (report_template.html + one JSON blob)
seams.py     `liconn-err seams`: each pair of overlapping stacks' strips compared through the registration → seams.json
trends.py    `liconn-err trends`: repeating patterns, stacks sliding with depth, slices no rule flagged → trends.json
index.py     ROOT/index.html from every analysis under root
how_it_works.py, how_it_works.html  ROOT/how-it-works.html, written with the index: the template, numbers from the defaults
tour.js, tour.css  the tour of the report and the index
chat.js, chat.css  Ask Claude in the report and the index: Deep Chat draws it, Anthropic's SDK runs the conversation
demo.py      a simulated dataset with known errors (`liconn-err demo`)
serve.py     the same report, with the volumes computed on demand (chunkmirage)
links.py     Neuroglancer states and Fileglancer URLs;  config.py  the local config;  dataset.py  reading stacks
```

`report.html` is `report_template.html` with one JSON object (`DATA`) filled
in by `report.render_html`. All of the page's behaviour is JavaScript in the
template: filters, the stepper, pictures, and the viewer states it builds for
each jump. A few functions exist twice, once in Python for the links in
`events.json` and once in the template, and change together:
`links.readout_layer` and `readoutLayer`, `report.step_order` (the template
takes its order from `DATA.steps`), and the kind colours
(`links.CATEGORICAL`, `DATA.viewer_colours`).
The notes for AI assistants at the top of each page (`report.assistant_notes`,
`index.index_notes`) restate the glossary (`report.ASSISTANT_WORDS`) and the
links the page reads from its hash (`goToHash` in the template); change them
together.
Ask Claude (`chat.js`, `chat.css`) is shared the same way. `makeChat` draws
the panel with Deep Chat and runs each question with Anthropic's SDK in the
page: the page's tools go with it, and each tool use is answered by the
page's own `run` function until Claude replies. Each page gives its own
instructions and tools: the report's are `CHAT_SYSTEM`, `CHAT_TOOLS` and
`chatRun` in the template (built from `DATA`, including `DATA.assistant`), the
index's `INDEX_SYSTEM` in `index.py`. The tools across analyses (list them,
find problems across them, open a report at a problem) are `indexTools` in
`chat.js`, over `index.index_data`: the index uses them directly, and a report
fetches the index beside it (`DATA.assistant.index`) the first time Claude
uses one, so it can open another dataset's report, or the index again (`open_index`). Each page tells Claude
its filters in words (`pageFilters`, in each question's `<on_screen>`), and a search keeps to the problems the page
shows while any is on (`shownIssues` in the report; `shownOnPage` on the index, over each problem's `on_page` in
`index_data`, the same values as its row's `data-` attributes) unless Claude passes `ignore_page_filters`. A new question about the page usually needs a tool, not
more text in the instructions. Deep Chat and the SDK load from jsDelivr at
the exact versions in `CHAT_LIBS`; check them when upgrading (an SDK version
at least two weeks old). `tests/test_index.py` runs every inline script of
both pages through `node --check`, when node is installed.
The tour's code is `tour.js` and `tour.css`, shared by the report and the
index (`report.with_shared` puts both into each page). Each page lists its own
steps (`TOUR`), naming the parts it outlines by their ids and classes;
`tests/test_report.py` and `tests/test_index.py` check that each still exists.

## Words in the code and on screen

The pages use plain words; the code, `events.json` and the Python API keep
the older names.

| code, `events.json` | on screen |
|---|---|
| tile, `setup` | stack |
| event | flagged range |
| issue (`group_issues`, `events_per_issue`) | problem |
| `severity` | how unusual |
| `tier`: `major`, `minor`, `note`; `unjudged` | how bad: major, minor, faint; can't judge (not rated) |
| `verdict`: `acquisition`, `depth`, `sample`, `tissue`, `unclear`, `unchecked`, `notest` | cause check: imaging error, neighbours have it too, sample moved, not an error, inconclusive, not checked, no check for this kind (`evidence.VERDICT_LABEL`) |
| scope `tile-local`, `regional`, `multi-tile`, `sample-wide` | one stack, two neighbouring stacks, a group of stacks, most stacks at this depth (`attribution.SCOPE_LABEL`) |
| kind `blur`, `directional_blur` | less fine detail, less fine detail along one axis: what is measured; blur is one cause (`attribution.KIND_NAME`) |
| `likely_source` | usual causes |
| `global_z` | depth |
| frame (`dropped_frame`, `duplicate_frame`, `unrelated_frame`) | slice (blank, repeated, mismatched; `attribution.KIND_NAME`) |
| `valid` | tissue slices away from the surfaces ([Scores](detection.md#scores)) |

## Where the thresholds live

| what | where |
|---|---|
| per-slice metrics: bands, patch size, limits (changing them needs a re-analysis) | `AnalyzerConfig` (`analyzer.py`) |
| flagging: baselines, thresholds per kind, tissue slices | `DetectConfig` (`detect.py`) |
| too little tissue or structure to rate a problem (can't judge) | `THIN_TISSUE`, `THIN_FEATURES` (`attribution.py`) |
| how far a range spreads, stack outliers | `AttributionConfig` (`attribution.py`) |
| how bad | `attribution.OBVIOUS_AT`, `attribution.MAJOR_SLICES` |
| blur or other tissue: the fine detail left under which the third slider keeps a problem | `report.STRONG_LOSS` |
| one-sided blur | `report.one_sided` (arguments) |
| the cause check: crops, budgets, edge calibration | `EvidenceConfig`, `evidence.EDGE_CALIBRATION` |
| seams: what is flagged | `DetectConfig.seam_*` |
| seams: how overlaps are sampled and searched (changing them means running `seams` again) | `SeamConfig` (`seams.py`) |
| trends: lines, sliding, spikes | `TrendConfig` (`trends.py`) |
| tissue patches (structure, floor), local motion and decorrelation | `analyzer.TISSUE_MAX_HF`, `qc.DATASET_FLOOR_FRAC`, `qc.LOCAL_MOTION_UM`, `qc.LOCAL_WINDOW`, literals in `qc.local_summaries` |
| pictures and their comparison slice | `preview.TISSUE_LIMITS`, `preview.COARSE_UM`, `EvidenceConfig.reference_margin` |
| blur's full-resolution pictures: crop size, when the neighbour's view is shown | `preview.CLOSEUP_UM`, `evidence.SOFT_STRIP` |
| overlay display ranges, shared with the report's charts | `qc.DISPLAY` |

They were set by hand: the Mouse-A stripe must be found as one problem, Mouse-B
must stay quiet, and each false alarm found on the other datasets was traced
and fixed. [Validation](validation.md) records those cases, and
`tests/test_realdata.py` pins the main ones. No labelled set exists yet
([Roadmap](roadmap.md)).

No command-line option changes them. From Python:

```python
from liconn_err.detect import DetectConfig
from liconn_err.report import build_report

build_report("/path/to/results/mouse_a", detect_config=DetectConfig(threshold=5.0))
```

## What reruns and what is reused

- **`analyze` skips a stack** whose metrics file has every current column and
  was made with the same run settings (`run.is_current`). It does not see a
  changed formula: after changing how a metric is computed, re-analyze with
  `--overwrite`.
- **`report` redoes everything else** from the saved metrics: scores, flagged
  ranges, problems, pictures and volumes. Flagged ranges may be renumbered.
- **Seam samples are kept** in `seams.json`, per pair, while `SeamConfig`, the
  dataset and the level are unchanged; `seams --overwrite` samples again.
  `report` only reads them, so changing what counts as a seam (`DetectConfig`)
  needs no new samples.
- **The cause check's measurements are cached** in `evidence.json`, per flagged
  range (its kind, stack, first, last and worst slice, and worst spot: a range
  detected again with any of them changed is checked again), and dropped when
  `EvidenceConfig` changes. Its causes are worked out
  again from them on every run. After changing what a check measures, delete
  `evidence.json`.
- **Browsers keep old copies.** Fileglancer sends no `Cache-Control` header,
  so a rewritten report or volume may need a hard refresh. Links from the
  index carry the report's modification time, so they always load the new one.

## Rebuilding every report

After a change to detection or the report, rewrite every analysis under
`root` (each `report` also rewrites the index):

```bash
for d in $(find /path/to/shared/results -name run.json -printf '%h\n'); do
  nice uv run liconn-err report "$d"
done
```

A rebuild takes 1 to 5 minutes for a dataset of 30 stacks and 40 to 60 minutes for one of 400 to
550 stacks. On a shared
workstation, run one at a time under `nice`, and cap the threads
(`OMP_NUM_THREADS=2`).

## Running on the cluster

See [Running on a cluster](cluster.md). Keep job scripts outside the repository (`results/` is
gitignored).

## Tests

`uv run pytest -q` runs on synthetic data. Two files need more and skip
without it:

- `tests/test_realdata.py` needs the reference analyses under `root`, named in a
  `[reference]` table of the config file (`mouse_a = "<dir under root>"`,
  `mouse_b = ...`), and read access to their `dataset.xml`.
- `tests/test_serve.py` needs chunkmirage (`--extra serve`).

`tests/test_docs.py` fails when a metric column, detection kind, scope or
  CLI command is missing from the docs.

## Conventions

- Arrays are (z, y, x); N5 stacks are transposed on read; BigStitcher affines
  are xyz.
- Sizes and frequencies are set in µm and converted per stack
  ([Metrics](metrics.md)).
- Whole-slice metrics come from one Fourier transform per slice, patch
  metrics from one batched transform over the patches. Keep new metrics to
  these two passes.
- High correlation between slices is not "good": blurry neighbours correlate.
  Read it with the band-limited correlations and the sharpness.
- For ad-hoc checks of tissue, use the detector's `valid` mask, not `fg_frac`:
  the noise in empty fly slices passes `fg_frac`.
- **Give every detection change a causal form.** The aim is to run detection
  during acquisition, judging each slice from the slices already taken: trailing
  baselines, nothing from later slices, no registration
  ([Roadmap](roadmap.md)).
