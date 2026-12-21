# Getting started

## Install

```bash
git clone https://github.com/JaneliaSciComp/liconn-err.git
cd liconn-err
uv sync --frozen
```

The input is a BigStitcher project: a `dataset.xml` with its stacks as OME-Zarr
(v0.5, zarr v3) or N5 on a filesystem this machine can read, with the pyramid
level to analyze present ([Input layout](data.md#input-layout)).

To see a report before pointing it at data, `uv run liconn-err demo demo/` simulates
a small tissue-like dataset with five known errors and analyzes it ([CLI](reference/cli.md#liconn-err-demo)).

## Analyze a dataset

The report's embedded viewer loads the stacks through Fileglancer data links,
set in the [config file](data.md#local-configuration) for the acquisitions and
for where results go. Without them the viewer is empty; the lists, charts and
pictures still work.

```bash
uv run liconn-err analyze \
  /path/to/<experiment>/intensity_correct/dataset.xml \
  --out results/mouse_a --level 2 --workers 6
```

- `--level 2` (4× xy downsampling, about 0.63 µm pixels, close to isotropic
  with the 1 µm z-step) is the default. It gets through about 5 slices per
  core-second, so a 4096×2560×2501 stack takes about 8 core-minutes. Six
  workers on a 20-core workstation finish 30 stacks in about 20 minutes.
  For hundreds of stacks see [Running on a cluster](cluster.md).
- Stacks whose outputs are complete and match the current metric set and run
  settings are skipped, so an interrupted run resumes. Running `--tiles` on a
  subset adds to the stacks already in the directory. Use `--overwrite` to
  recompute.
- `--tiles 124,125` (stack ids), `--z-start/--z-stop` and `--crop y0:y1,x0:x1` restrict
  the work.
- Instead of `--out`, set a shared `root` in the [config file](data.md#local-configuration)
  and each dataset gets its own directory there, `<experiment>/<variant>/s<level>`
  (see [CLI](reference/cli.md)).
- On a shared machine, cap the cores: `--workers 4 --threads 2` uses eight.
- To also check that neighbouring stacks line up where they overlap (seams in
  the stitched volume), run `uv run liconn-err seams results/mouse_a` afterwards
  (about 5–10 minutes for 30 stacks; [Seams between stacks](detection.md#seams-between-stacks)).
  The report then lists seams with the other flagged ranges and says in its
  header how well the overlaps line up.
- Under a configured root, `ROOT/index.html` lists every analysis with its
  coverage and its worst-looking problems: what, where (stacks and depth), how
  bad, the cause, and a picture of the worst flagged range (or why there is
  none); click a card to open its report. Its **tour** button walks through
  the page. It is rewritten on every `report`; `liconn-err index` rebuilds it
  by hand.
- Beside it, `ROOT/how-it-works.html` (**how it's measured**, in the index's
  and every report's header) explains each check at four levels: one line
  ("Blur = a slice has clearly less fine detail than normal for its stack"),
  plain words, then fold-outs with the steps and with the math. Its numbers
  are filled in from the code's defaults when it is written, so they match
  the reports. Words with a dotted underline (`patch_hf`, normal, score,
  flagged range, ...) show their meaning on hover or tap, and a glossary at
  the end lists them all. Each section and glossary entry has its own address
  (`how-it-works.html#blur`, `#g-normal`), and `?open` opens every fold-out,
  for showing someone.

When it finishes, the command prints the count ("N flagged ranges, K stack
outliers") and the files it wrote.

## Outputs

```
results/mouse_a/
  run.json              dataset path, stacks, run configuration
  metrics/tile_<id>.csv per-slice metrics (see Metrics)
  metrics/tile_<id>_patches.npz per-patch sharpness grids (for the error overlays)
  metrics/tile_<id>.json analyzer and run settings used for that stack
  scores/tile_<id>.csv  per-slice anomaly scores and flagged-slice masks
  events.json           every flagged range and stack outlier, with links
  evidence.json         the cause check's measurements (a cache)
  seams.json            how neighbouring stacks' overlaps line up (`liconn-err seams`)
  trends.json           repeating patterns, stacks sliding with depth, slices no rule flagged (`liconn-err trends`)
  thumbs/               the pictures
  volumes/              the error volumes and the flagged-range volume
  summary.md            the problems (P1, P2, … linked into the report), the stack outliers and the 50 most unusual flagged ranges
  report.html           problems, stack map, heatmaps, every flagged range and a viewer
```

Open `report.html` in a browser. Its header counts what was found: "N
problems (M in single stacks) · K flagged ranges · L stack outliers". The
**tour** button at the top right walks through the page: it outlines each part
in turn and says what it does (← → to move, Esc to close). Under
it, a bar that stays at the top of the window links to each section (stack
map, problems, scores, stack outliers, every flagged range, and the viewer when
a narrow window puts it below them) and underlines the one in view. Each
section is a card of its own. The page scrolls from section to section; the
problem list and the table of every flagged range are each at most about a
screen tall and scroll inside themselves, so the page moves past them in one
step and their filters and stepper stay in view above them. A
**flagged range** is one stack's consecutive flagged slices of one kind; a
**problem** is one thing that looks wrong, counted once however many stacks it
shows in: the flagged ranges that belong together, numbered **P1**, **P2**, …
worst first (a line under the Problems heading says so). The page leads with
the problems, so the Mouse-A stripe's 30 flagged ranges in 28 stacks are one
line ("less fine detail · 28 of 30 stacks · depth 172–440 · 30 flagged ranges"). Flagged
ranges that stay inside one stack are one problem per stack and kind, so the
header also says how many problems are in single stacks. Problems are ranked
by how bad they look, not by their score. Each says **how bad** (**major**,
**minor** or **faint**; or **can't judge** where there was too little tissue to rate it) and why ("fine detail 20% of normal · obvious, 3289
slices in all"; see
[Ranking](detection.md#ranking-how-bad-it-looks-not-how-high-it-scores)).
The faint problems, those that can't be judged, and those the cause check judged not an error, come last,
after a divider ("faint, can't judge, or judged not an error"). The list comes in pages of 25
(**per page** picks 10, 25, 50, 100 or all, remembered in your browser; ◀ ▶ turn
pages); the filters and the stepper go across pages, and stepping to a problem
on another page turns to it. Click a problem to jump the viewer to its worst
slice. Each problem has **first flagged slice**, **worst slice** and **last flagged slice** buttons
that jump the embedded Neuroglancer viewer to where it starts (its shallowest
flagged slice), where it looks worst, and where it ends (its deepest). To go
through everything, use **prev** / **next** above the problems (or the `n` and
`p` keys; type a number in the box to jump straight to that flagged range).
They step through every flagged range once, worst first, problem by problem in
the ranked order, and the viewer follows. The stepper reads "flagged range n
of N · problem k of M". With a filter on, n and N count the flagged ranges
shown, and the range's # in the table (the number the viewer reads out)
follows in brackets with its problem: "flagged range 1 of 30 (#31, P2)".

Under each problem's reason, a badge gives its **cause check**: imaging error,
neighbours have it too, sample moved, not an error, inconclusive, not checked or
no check for this kind, with the first words of why
([Cause check](detection.md#cause-check-imaging-error-sample-or-tissue)).
A problem called **less fine detail** names what was measured: the slices have
less fine detail than their stack usually has. Blur gives that, and so does
tissue with less small structure in it; the cause check says which where it
can, and its badge is the place to look before calling it blur. If the report
opens with the tissue or structure sliders set (they are shared with the index
and the other reports), the viewer starts at the worst problem those sliders
show, not at P1.
The check goes to every problem's worst flagged range first, worst problem
first, up to 300 per report; **not checked** means it ran out before this
problem. So a
problem shows what it is, how bad, its measurement, its cause in a few words,
and a picture with each crop labelled. **details** under it unfolds the rest:
how unusual it is, one-sidedness, the cause check in full, the usual causes
and what the picture shows. **what the words mean**, above the problems,
defines stack, slice, depth, flagged range, problem, how bad and cause check.
The buttons above the problems filter them by how bad (major, minor, faint, can't judge),
by kind and by cause; pick several to combine, **all** to clear. The slider **keep problems on slices with at least … tissue** keeps the problems whose worst flagged range (the one its picture shows) was measured where at least
that much of the slice was tissue, and hides the rest (the share of its 40 patches of 80 µm that are
tissue at the worst slice, the lower of the two for a check between two
slices; each problem's card shows that range's figure). Seams have no
such figure and stay. **and structure in at least … of the slice** does the same for the share of patches that have
features (structure at the mid sizes, cells and their edges), not smooth haze: a shift, a sudden
change or a blur measured on haze says little (Fly-A's deep slices, and the glow where tissue
ends, are haze). **Hide “less fine detail” problems that look like different tissue, not blur. How strict: …** (off at the left end, strictest at the right) is
optional and helps tell blur from a change of tissue. Blur takes the fine detail before the mid-size detail; other
tissue changes both alike. A problem of less fine detail is blur-like by 20% when its fine detail fell 20% further than
its mid-size detail (its card says by how much), and the slider keeps those that are blur-like by at least the chosen amount ( see [Blur or other tissue?](detection.md#flagged-ranges-and-their-kinds)). Problems with under 25% of the fine detail left
stay, and so do all other kinds. The three sliders change every count, the charts and the table, and are shared with the landing page and the other reports in the same browser: set on one, they hold on the others. The stepper then goes through the shown problems only.

Selecting a problem highlights its stacks on the **stack map** (stacks laid
out as placed, above the problems) and its depth range on every heatmap.

**The heatmaps colour more than what is flagged.** Each starts colouring below
the point where it flags, so near misses show too: on Mouse-A about 14% of the
tissue slices are coloured on the blur chart and 5% are flagged. The line under
each chart's title says from where it flags ("This chart flags above 4, or above
3 for 15+ slices in a row, when at least 15% of the fine detail is lost"). Each chart outlines only its own kind's flagged
ranges, in the kind's colour, labelled with their problem (P1 …) where the rows
are tall enough; colour without an outline is not flagged. Kinds with no chart
of their own (blank, repeated, mismatched and saturated slices, blur along one
axis, local changes and motion, seams between stacks) are filled in on a last
strip, **Other kinds of flagged ranges**, so every problem shows on exactly one
chart. Cells a chart does not
judge are grey: a blank or mismatched slice, and on the shift, mismatch and
spacing charts, which compare each slice with the one before, the slice after
it too (on Mouse-A the mirrored first slices made a bright diagonal there, 175
µm "shifts" that detection ignores). **Blur vs. other stacks at the same depth**
flags nothing: a stack lit at every depth there has less fine detail than the others
throughout, a stack outlier (● by its name), not a problem. **Fine detail lost
vs. the stack's usual** flags nothing either: it draws the plain measure
behind blur, the share of its stack's usual fine detail a slice has lost, with
a **cut-off** slider to compare a plain rule with the flags. Slices that lost at
least the cut-off are lit, the rest stays dark, and the line by the slider
counts the lit tissue slices, how many of them are in flagged blur ranges, and
how many flagged blur ranges never reach it
([Validation](validation.md#a-plain-fine-detail-cut-off)). The cut-off changes
nothing flagged; the browser keeps it, and clicking the chart shows
`QC: fine detail lost (%)` in the viewer from the cut-off up. Hovering a cell
gives its value and whether it is flagged: "flagged: less fine detail · #1 · P1", "a stack
outlier, not a problem", "not judged: the slice after a mismatched slice", or
"not flagged" with the chart's flagging point.

Hover over a heatmap cell for values; click it, a stack, or a flagged range's
**show** button to view it, with contrast set automatically per stack; a click on a picture
(a crop, a slice of a side view, a row of a one-sided picture) instead sets the contrast to the
range that picture was drawn with, so the viewer matches it. A line
under the viewer says what the jump shows and what to look for: the white box
is the flagged range, and its top and bottom edges in the side views are where
it starts and ends. Point at any spot in the viewer to see, in its layer bar,
whether a flagged range is there (its # in the table) and the scores there,
such as how much fine detail is lost
([What is at a spot](data.md#what-is-at-a-spot)). Click the sharpness balance chart to compare a stack's two
sides at that depth. A one-sided blur problem (the Mouse-A stripe) also shows
a picture: crops of the two sides of one slice, next to the same at a normal
depth. Other problems show their worst flagged range: a blurry spot next to
the same spot at a slice of normal sharpness and the same kind of tissue
([Comparison slice](detection.md#comparison-slice)), with a side view under
it (a cut down through the spot, depth left to right, the flagged slices
marked: the same structures run from normal tissue into the blur;
[Side view](detection.md#side-view)), or the slices before and after a bad
slice, a jump or a break. "Normal sharpness" means the comparison slice has
its stack's usual fine detail: it is the reference, not a second blurry slice.
The side view's caption gives the flagged slices (the white bar) and the worst
(the grey tick) by number. When the cause check found the flagged slice's
sharpest edges intact (**not an error**), the caption says so: it has less fine
texture, not blur. A blur problem's picture also shows what the cause check
compared, at full resolution: the worst spot's crops for the sharpest edges,
and the same tissue in the neighbouring stack where the blur reaches their
overlap ([Cause check](detection.md#cause-check-imaging-error-sample-or-tissue)).
The analysis-level crops are 4× coarser, so blur and smooth tissue can look
alike there; at full resolution, blur widens even the crispest borders. A slice saved mirrored also shows itself
flipped back. Hover a picture and the crop under the pointer is outlined, with
what a click shows; click it to jump the viewer to that crop's
stack and slice (on a side view, the slice under the pointer); in a
one-sided picture, click a row for that row's slice, with the whole stack in
view. A comparison crop, or a side view's normal part, is outside the flagged
range: the xy view shows no box there, and the line under the viewer says how
many slices away the range is (the box's edges are the white lines next to the
crosshair in the side views).

The charts share one depth window. Drag across any chart to zoom into a range,
use the strip above them to scroll through all depths, and shift+scroll or
ctrl/⌘+scroll to pan or zoom. Each heatmap's colour range can be edited in
its title (*fit view* stretches it over the values in view; *reset* restores it
and every depth). *reset view* restores every depth and every colour
range. Click a stack's name on a chart to highlight that stack: its row and
flagged ranges are outlined on every chart, it gets a dashed outline on the
stack map, and a note above the problems names it. Problems without it are
dimmed when it is in at least one problem (click the name again, *clear*, or
press Esc to clear). The page is dark by default, next to the black viewer;
the button at the top right switches to a light theme. The heatmap rows follow
the stack grid, row by row. They are stored packed, two characters a cell
(`report.pack_rows`, 4096 levels), and unpacked when the page loads: the fly
Fly-A's 546-stack page drops from 27 MB to about 13.

**Stack outliers**, under the charts, lists stacks that are unlike the others
as a whole: less fine detail than the other stacks, or with a spacing unlike theirs.

The **Every flagged range** table at the bottom lists each flagged range with
its number in the stepper (**#**), how bad its problem is, what it is, its
measure, its cause, stack, slices, depth, how unusual it is, a picture and a
**show** button. Filter it by what, how bad, cause or stack, and click a
column to sort by it (again to reverse). It is built when you first open it,
and its header row stays in view as it scrolls.

## Links to a place, and AI assistants

A report's address can say what to show. `report.html#problem=3` opens it at
problem P3's worst slice (add `&at=first` or `&at=last` for where it starts or
ends), `#range=31` at flagged range #31 (the stepper's and the table's number),
and `#stack=448&slice=6347` at a stack and slice. The page's state around it
follows: the filters (`&kind=blur,seam`, `&bad=major,minor,faint,unjudged`,
`&cause=acquisition`, `&tissue=70&features=50&blur=15`, by the codes `events.json` uses), the charts' depth
window (`&depths=200-450`), the fine-detail cut-off (`&cut=30`) and the viewer
switches unlike their defaults (`&show=overlay,colour`, `&hide=neighbours`); a
setting left out is left as it is. The address bar keeps all of it up to date
as you click, filter, zoom the charts and flip switches, so copying the address
shares what you are looking at, but for where you moved the viewer itself (it
is another site's page, which the report cannot read; its **open in new tab**
has the last jump in full). The key and the conversation of Ask Claude are
never in the address. On the index, each problem's name links to it in its
report, and `summary.md` numbers the problems P1, P2, … with the same links.

The report and the index also carry **notes for AI assistants**, first in the
page's text but not on screen (screen readers read them too). They say what
the page is, what its words mean ("neighbours have it too" means the neighbouring stack shows the same loss
on the same tissue, not "no error"), how to show a place, and the worst
problems (up to 40, `report.NOTE_PROBLEMS`) with their links. An assistant
that reads the page, such as Claude in Chrome (Anthropic's browser extension,
on a Claude plan, no API key), can then answer "take me to the worst imaging
error" by opening that problem's link, without clicking through the list. The
page itself sends nothing anywhere unless you use Ask Claude.

### Ask Claude

**Ask Claude**, at the top right of a report and of the index, opens a chat
with Claude in the page, as in chunkmirage's code panel. Paste your own
Anthropic API key (from [console.anthropic.com](https://console.anthropic.com/settings/keys);
it is billed to that key's account, per question) and ask in your own words:
"which problems are imaging errors?", "how blurry is stack 171 at depth 70?",
"take me to the worst seam". Claude answers from the page's own data through
tools that run in the page:

- **In a report:** find problems (by kind, how bad, cause, stack, depth), one
  problem in full (its flagged ranges, the cause check, the picture's
  full-resolution results), flagged ranges, a stack's chart values over a
  depth range, and three that act: **show** (a problem, a flagged range or a
  stack and slice, as the links above), filter the problem list, and zoom the
  charts to some depths. Each question also says what is on screen, so "this
  problem" works. Its answers link problems and places (`[P3](#problem=3)`):
  click one to go there. It also has the index's tools, reading the index
  beside the report: other datasets' problems, and **open** another dataset's
  report at a problem ("take me there"), with the conversation, or go back
  to the index ("take me back").
- **On the index:** every analysis and its problems, ranked across analyses
  as within a report, and **open** a report at a problem (it opens in the same
  tab once Claude has replied).

On both pages Claude is told which filters you have set (the menus or
buttons, the sliders, the name box) and searches only the problems the
page shows while any is on; its answer says so. Ask "in all problems" or
"ignoring the filters" for everything. A search across other datasets from
inside a report ignores that report's filters.

The conversation and the key go with you from page to page in the same tab
(for an hour; **new** starts another conversation, **change** removes the
key): a question asked on the index continues in the report it opened, where
the panel opens with what was said so far (what Claude looked up on the other
page stays there; it looks again with this page's tools). The key goes to
Anthropic and nowhere else. The key box is a small sign-in form: paste the key
and press **use** (or Enter), and the browser may offer to save it, labelled
"Anthropic API key", and fill it in next time (press **use**, or just ask).
Both are conveniences with the same catch: Fileglancer is one site for
everyone's files, so another Fileglancer page opened in the same tab could
read the key the tab holds, and one opened anywhere could get the key the
browser saved (filled into its own password box, once you click on it). A key,
unlike a password, has no second factor: give it a monthly spend limit in the
Anthropic console and revoke it if anything looks off. After **use**, the box
gives way to "Key in" and is emptied, so nothing reading the page later finds
the key in it. Drag the panel by
its title bar and resize it from the grip at its lower right corner; **–**
folds it to its title bar; it opens where you left it. Keys
typed in it stay in it (the page's `n` and `p` would otherwise step the
viewer). Your questions and
what Claude looks up on the page go to Anthropic too. The model box offers
`claude-opus-5-5` (the default), `claude-sonnet-5-5` and `claude-haiku-5-5`,
or any model name typed in. A question Claude declines is re-run on the model
Anthropic picks (the API's fallbacks; not for Haiku). The chat (Deep Chat) and
Anthropic's SDK load from jsDelivr the first time the panel opens.

## See the errors in 3D

```bash
uv sync --extra serve
uv run liconn-err serve results/mouse_a
```

This serves the scores as overlay volumes, computed on the fly, and the report
at the printed `/report` URL with those overlays in its viewer, including its
3D panel. See
[Live error overlays](data.md#live-error-overlays).

## Re-run detection only

`report` reads the saved metrics, plus small crops of the images for the
pictures and the cause check: 1 to 5 minutes for a dataset of 30 stacks,
and 40 to 60 minutes for one of 400 to 550 stacks (about 90 the first time,
before the cause check is cached):

```bash
uv run liconn-err report results/mouse_a
```

## Links for any path

```bash
uv run liconn-err link /path/to/<experiment>/intensity_correct/dataset.xml --tile 124 --z 1500
```
