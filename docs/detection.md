# Detection and attribution

Finding an error has two steps, and the report keeps their words apart:

1. **Flagging.** Every slice of every stack is measured. A slice is *flagged* when
   it is unusual for its own stack. The unit is a **flagged range**: one stack's
   consecutive flagged slices of one kind.
2. **Cause check.** For a problem's worst flagged ranges, the full-resolution
   images are read again. Its result is the problem's **cause**.

A **problem** is one row of the report: the flagged ranges that belong together.

## Scores

Each metric series is compared, per stack, with a robust rolling baseline
(median filter). The residual is divided by a MAD-based sigma, which is
iteratively clipped so that a long anomalous run does not inflate it. There are
two baselines:

- **short** (`short_window`, default 31 slices): sudden changes such as jitter
  spikes, single bad slices, or the onset of a stripe;
- **long** (`long_window`, default 801 slices): sustained deficits such as a
  blurry stripe hundreds of slices thick. It only works while the stripe covers
  less than half the window.

The **blur score** is the mean of the oriented z-scores of the patch metrics
`patch_hf`, `patch_mf` and `patch_dcts`, where positive means blurrier. The
whole-slice ratios mistake vessels for blur; see
[Metrics](metrics.md#whole-slice-vs-patch-sharpness). Power ratios are scored
in log space, because blur and content change them multiplicatively.

Only **tissue slices** are scored: the score column `valid`
(`detect.tissue_mask`). A slice is out of tissue when too little of it is
tissue, by either of two measures: `fg_frac` (pixels above the stack's Otsu
threshold) under `min_fg_frac` (5%), or `tissue_cov` (patches with structure
above the stack's tissue floor; [Tissue patches](metrics.md#tissue-patches))
under `min_tissue_cov` (10%). The `edge_margin` (40) slices
next to an out-of-tissue slice, and blank slices (`std` = 0), are left out
too. At a tissue surface the axial PSF smears the edge, which looks like
blur. Both floors are absolute: blur lowers contrast and therefore `fg_frac`,
so a rule relative to neighbouring slices would mask the stripes themselves.
`tissue_cov` does not move with blur at all, since a patch's mean stays the
same.

Measures **between two slices** (the shift, the mid-band correlation with the
slice before, the spacing, and the local changes) need more: both slices need
at least `min_usable_cov` (50%: 20 of the 40 patches) tissue, and so does the
slice for the x/y balance of fine detail (blur along one axis). A slice that is
mostly noise or empty space inside an otherwise good stack is still scored for
blur and for what one slice can show otherwise, but a shift, a correlation or
a spacing taken between it and a neighbour measures the noise, so it is skipped
for those, and its values stay out of their baselines. Without `tissue_cov` (no
patch grids) the rule does not apply.

## Flagged ranges and their kinds

A **flagged range** is one stack's consecutive flagged slices of one kind, for
example "stack 139, slices 241–389". `events.json` stores them under `events`,
with the kind's key below. The report shows each kind by a plainer name
(`attribution.KIND_NAME`); a kind without one is shown with spaces.

| kind | shown as | rule (defaults) | detail fields |
|---|---|---|---|
| `dropped_frame` | blank slice | `zero_frac` > 0.5 or `std` = 0 | |
| `duplicate_frame` | repeated slice | `ncc1_high` > 0.98: the noise is identical, so the slice is a repeat of the one before | |
| `saturation` | saturation | `sat_frac` > 1e-3 | |
| `intensity` | brightness jump | short-baseline \|z\| > 4 and relative change > 15% | `rel_change` |
| `blur` | less fine detail | short blur score > 4, or long blur score > 3 for ≥ 15 consecutive slices, and at least 15% of the fine detail lost at the range's worst slice (`blur_min_loss`: `detail_rel` ≤ 0.85; below) | `sustained`, `detail_rel` |
| `jitter` | sideways shift | shift residual (vs rolling median shift) z > 4 and > 0.31 µm (`jitter_min_um`; half a pixel at level 2), with the tissue moving with it: at most half of the tissue patches not (`moving_frac` ≤ 0.5, `jitter_max_moving`; below) | `max_shift_px`, `max_shift_um` |
| `discontinuity` | sudden change between slices | drop in shift-compensated `ncc1_mid` with z > 4, **and** mid-band decorrelation (1 − ncc) ≥ 1.8× its rolling baseline, so tiny dips in a very stable series don't count | |
| `z_step` | spacing jump | `dz_um` short-baseline \|z\| > 4 and more than 30% off the long baseline | `dz_rel`, `dz_um` |
| `stripes` | stripes | **off by default** (`detect_stripes`; see below). `patch_sx` or `patch_sy` (in log) short-baseline z > 4, and at least 50% above its long baseline (`stripe_min_rel`) | `axis`, `rel_change` |
| `directional_blur` | less fine detail along one axis | `patch_an` (in log) short-baseline \|z\| > 4, and at least 50% off its long baseline either way (`aniso_min_rel`); not on blurry slices, where noise evens out the balance | `aniso_rel`, `softer_along` |
| `local_discontinuity` | sudden change in one region | at least `local_min_patches` (2) connected tissue patches whose content stops matching the slice before: decorrelation (1 − mid-band patch correlation, after undoing the slice's and the patch's own shift) 3× both its own baseline and the slice's median, correlation under 0.5, fine detail not halved (`qc.local_summaries`) | `patches`, `patch_row`, `patch_col` |
| `local_motion` | local motion | at least 2 connected tissue patches shifted 1.26 µm or more (`qc.LOCAL_MOTION_UM`; 2 px at level 2) beyond the whole slice's shift, and 4× their own baseline: part of the sample moved, not the stage | `patches`, `shift_px`, `shift_um` |
| `unrelated_frame` | mismatched slice | `ncc1_all` < 0.3 with the slice before and after (with the only neighbour at the first or last slice), both in tissue, and under half the stack's usual neighbour correlation there (`unrelated_rel`, rolling median over 31 pairs): in dim, noisy parts every pair correlates weakly (about 0.15 in Fly-B) and none is mismatched. Normal neighbours correlate at about 0.9. A one-sided drop is a `discontinuity` instead | `ncc_prev`, `ncc_next` |
| `seam` | seam between stacks | two stacks sharing an edge line up, where they overlap, only after a sideways shift of ≥ 1.5 µm (`seam_min_um`) or a depth offset of ≥ 3 slices (`seam_min_dz`) that raises their match by ≥ 0.2 (`seam_min_gain`), or match nowhere within the search (under 0.4, `seam_min_match`): running medians over 5 samples (`seam_window`), off in ≥ 2 consecutive samples (`seam_min_samples`); from `liconn-err seams` ([Seams between stacks](#seams-between-stacks)) | `pair`, `offset_um`, `dz`, `misfit_um`, `r_registered`, `r_best`, `unmatched` |

**Stripes are off by default.** On all six datasets every slice the stripe
rule flagged (82 flagged ranges) held a straight, bright vessel wall or tissue
edge along an image axis. These put power on the same spectral line that a
shadow cast along the light sheet does. Requiring the stripe to span a row of
patches does not separate them, because a long vessel wall crosses the whole
field too. Synthetic shadows score about 20× the usual, against 3–10× for
vessel walls, but no real light-sheet stripe has been seen yet to set a cut-off
from. The `patch_sx` / `patch_sy` columns and the stripe scores are still
computed; set `detect_stripes` to try it.

Blur, brightness jumps, blank slices and mismatched slices make shift,
correlation and spacing estimates unreliable. `jitter`, `discontinuity` and
`z_step` are therefore suppressed on those slices and on the slice after them.
A mismatched slice is also left out of every other score.

Baselines are rolling medians over tissue slices only (`valid`): empty slices
beyond the tissue, where `patch_hf` is about 14 against about 0.2 in tissue,
are left out and bridged by interpolation, so they cannot pull the baseline
near a surface. The short (31-slice) baselines pad the stack ends by mirroring, so an odd first
or last slice is compared with the slices next to it. Padding by repeating the
end slice made it its own baseline, so nothing at the first or last ~15 slices
could stand out. The long (801-slice) baseline keeps repeating the end value:
mirroring 400 slices would move the onset of a stripe near a stack end.
Consecutive flagged slices (gaps ≤ `merge_gap`) become one flagged range. Its
`severity` is the peak score, shown as **how unusual**. For most kinds that
is a robust z-score. For the others it is the measure the rule tests: 1 for a
blank slice, `ncc1_high` for a repeated one, `sat_frac` for saturation,
1 − the lower neighbour correlation for a mismatched slice, and the number of
patches (`local_discontinuity`) or the shift in pixels (`local_motion`) for
the local kinds. So "how unusual" compares flagged ranges of one kind, not
across kinds.

The flagging thresholds live in `DetectConfig`; the others (how far a range
spreads, how bad, the cause check) are listed in
[For developers](developer.md#where-the-thresholds-live).

**How unusual versus what you see.** The score says how unusual a slice is
*for its stack*: a robust z-score, in robust SDs of that stack's normal
variation (for a bad slice, how poorly it matches its neighbours). A very steady
stack can therefore score high for a small change. So each blur flagged range
also records `detail_rel`: the fine-detail power (`patch_hf`) at its worst
slice, divided by the median over the stack's other valid slices within
±`long_window`/2. In the report it reads "fine detail 21% of normal · obvious".
Below 50% the blur is obvious; 50–80% shows when zoomed in; above 80% it is
subtle and may be tissue content. On Mouse-A the stripe's flagged ranges range
from 21% to 72%.

**Blur or other tissue?** Each blur range also records `mid_rel`, the same
figure for the mid-size detail (`patch_mf`, 4 to 13 µm). Blur takes the fine
detail before the mid-size detail; a change of tissue takes both alike. The
report shows the two divided, on the problem's worst range, as "blur-like by 27% (fine ÷ mid-size detail = 0.73)": the fine detail fell
27% further than the mid-size detail (`report.fine_over_mid`). Well under 1 points to blur,
near 1 to tissue ("not blur-like"). It is a readout, not a rule, and changes no rating. The
pages' third slider ("Hide “less fine detail” problems that look like different tissue, not blur. How strict:") keeps the problems of less
fine detail that are blur-like by at least the chosen amount. Under a strong
loss the fine detail left is mostly noise, which blur leaves, and the figure
goes back toward 1, so a problem with under 25% of its fine detail left
(`report.STRONG_LOSS`) passes the slider whatever its figure. On the eight
reference analyses the problems rated major have a median of 0.73 and the
others 0.93; it has not been checked against cases judged by eye
([Validation](validation.md)).

**A blur range must also have lost at least 15% of its fine detail**
(`blur_min_loss`), at its worst-scoring slice: `detail_rel` at most 0.85. Every
other kind already needs a minimum size besides its score (a shift of 0.31 µm, a
30% spacing change, a 15% brightness change); blur needed only the score, so a
very steady stack flagged dips too small to see. Mouse-A's stack 188 varies by
4.6% from slice to slice, so one slice at 81% of its neighbours' fine detail
scored 4.3, though it kept 90% of the stack's usual: a faint problem of one
slice. The minimum removed it, and 113 of Fly-A's 835 blur ranges and 64
of Fly-B's 612; the other datasets' blur ranges all lost more. The rule is
applied in `detect.scores`, so the slices it unflags are no longer left out of
the other scores either.

The same measure is kept for every slice, as the score column
`fine_detail_rel`: fine detail against the median of the stack's valid slices
within ±`long_window`/2, leaving out every slice flagged for blur, so a long
blur does not lower its own normal level. It is a readout, not a rule: the
viewer's `QC: fine detail lost (%)` layer shows 100 × (1 − `fine_detail_rel`)
under the mouse ([What is at a spot](data.md#what-is-at-a-spot)), so a blurry
slice the rules miss still reads as blurry. The report's *Fine detail lost vs.
the stack's usual* chart draws the same values, with a cut-off that lights
every slice past it, to compare a plain rule with the flags
([Validation](validation.md#a-plain-fine-detail-cut-off)).

## Attribution: how far a flagged range spreads

Stacks are placed on a shared **depth** axis using the BigStitcher
registration (the composed calibration and stitching affines); the code and
`events.json` call it `global_z`. For each flagged range the detector counts
the stacks that cover the same depth (± `z_tolerance`) and how many of them
have the same kind flagged there. A stack covers a depth only where it has
tissue: one that is empty there cannot show the problem, so it does not count
against it. The result is the flagged range's **scope**:

| scope | rule |
|---|---|
| most stacks at this depth (`sample-wide`) | ≥ `min_tiles_for_sample_wide` stacks cover that depth and ≥ `sample_wide_fraction` (50%) of them are affected |
| a group of stacks (`multi-tile`) | not most stacks, but the affected stacks connected to this one through xy-neighbours number ≥ `min_cluster` (3) |
| two neighbouring stacks (`regional`) | this stack plus one affected neighbour |
| one stack (`tile-local`) | only this stack |
| undetermined | fewer than two stacks cover that depth (e.g. a single stack was analyzed) |

A stack covers a depth when it has tissue there, or shows the same kind of problem there: blank, repeated and
saturated slices are flagged in empty space too, so five stacks that each start with a blank slice are sample-wide.

The scope has no column or badge of its own. In the report it is a hover on a
problem's stack count and on a flagged range's stack; `summary.md` calls it
"how far it spreads". `events.json` (and the Python API) stores it as
`sample-wide`, `multi-tile`, `regional`, `tile-local` and `undetermined`
(the names in brackets above; the prose below uses sample-wide, multi-stack and
stack-local for short). "Most stacks at this depth" counts only the stacks
that have tissue there, so it can be a small share of the whole dataset.

### Usual causes

The table gives the **usual causes** by kind and scope (`likely_source` in
`events.json`), assuming an imaging error. When the cause check says **not an
error** or **sample moved**, the problem's usual causes follow the cause instead
(`attribution.verdict_source`): for example, a spacing jump that is not an
error reads "the tissue's structure changes there: not a stage step".

| kind | sample-wide / multi-stack | regional | stack-local |
|---|---|---|---|
| `blur` | sample preparation (the "blurry stripe"); light sheet when one-sided (below) | local sample defect or illumination obstruction | by fine detail left at the worst slice: below 50%, focus failure (usually fixable by re-imaging); 50–80%, possible focus problem or tissue content; above 80%, likely tissue content |
| `jitter` | systematic stage/scan behaviour | vibration / stage jitter | vibration / stage jitter during this stack |
| `z_step` | sample deformation or systematic z-stage behaviour | local deformation | z-stage step error; for one or two slices, "possible z-stage step between slices k−1 and k; unconfirmed" |
| `intensity` | labelling/absorption change at that depth | local labelling or obstruction | illumination/laser fluctuation |
| `discontinuity` | sample tear or deformation | local motion | sample or stage motion, possibly skipped slices |
| `stripes` | absorbing or scattering material in the light sheet's path at that depth (debris, bubbles, the gel surface) | something in the light sheet's path here | the same, in this stack |
| `directional_blur` | motion during the exposure (stage or sample), or astigmatism | | |
| `local_discontinuity` | a tear, local sample or gel motion, or something passing through (bubble, debris) | | |
| `local_motion` | sample or gel motion, not the stage | | |
| `dropped_frame`, `duplicate_frame`, `unrelated_frame` | camera / acquisition software | | |
| `saturation` | gain or laser power too high | | |

The multi-stack scope exists because real stripes are graded. In Mouse-A the
stripe is strongest along one edge of the sample (high-frequency power down to
11–40% of normal) and fades to about 85% on the far side. Fewer than half the
stacks cross the threshold, but they form one connected block at the same
depth.

**Blur where the tissue ends.** A blur flagged range within `surface_slices`
(70) slices of where the tissue ends (`to_surface_top` / `to_surface_bottom` in
its detail, counted to the nearest slice with `fg_frac` under the floor) is one
of two things, told apart by `coverage_rel`: how much of its worst slice is
tissue (`tissue_cov`), relative to the stack's usual.

- **Partly empty slices** (`coverage_rel` under `partial_coverage`, 0.9): a
  tilted surface. These get `evidence.at_surface` and the usual cause "partly
  empty slices at the tissue surface", are grouped per side and listed last.
- **Full slices:** real loss of detail where the tissue ends. These get
  `evidence.near_tissue_end` and a usual cause naming degradation deep in the
  sample (scattering, aberration) or damaged tissue at its edge. They are
  grouped per side but ranked like any other problem. On Mouse-B, stacks 358 and
  359 lose fine detail over the last ~100 slices of tissue, down to 10% of
  normal, while their slices stay full (see [Validation](validation.md)).

Neither is dropped: check in xz.

The blur row follows what the microscope team has seen: blur at the same
depth across many stacks is usually a sample-prep problem, while focus failures
localized to one stack are fixable. The other rows are heuristics to check
against real cases.

## One-sided blur across the field

Blur that is stronger on one side of every stack's field of view points to the
optics: a light sheet degrading as it crosses the tissue, or a focus tilt.
Blur built into the tissue at that depth would look the same everywhere in
the field. From the per-patch grids, each slice gets the fine-detail power
(`hf`) of the stack's low-x third (the third with the smallest image x, on the
left in the viewer) over its high-x third (right). It also gets the low-y
third (top) over the high-y third (bottom), from `qc.field_gradient`, smoothed
over `short_window`. 1× means both thirds are alike; above 1× the low side has
more fine detail. Only tissue patches count, at the stack's tissue floor
(`qc.tissue_mask`; see [Tissue patches](metrics.md#tissue-patches)). It used
only a test against the slice's own brightness, so once a slice was more than
half empty, the empty patches' noise read as fine detail: a fly stack's empty
third came out 133× "sharper" than its tissue third.

A single stack is too noisy to judge. Tissue differs across the field, so one
third can look 1.5× sharper at about a fifth of clean depths. The report
therefore only summarizes it across stacks:

- A cross-stack blur problem is **one-sided** when the median change from each
  stack's usual ratio (rolling median over `long_window`) is at least 1.3×, and
  at least 60% of the stacks agree (`report.one_sided`). It then reads, for
  example, "left has 2.43× the right's fine detail (usually 1.33×; low x vs
  high x); 25 of 28 stacks shift this way". Its usual causes then say the
  blur points to the light sheet degrading across the field rather than only
  the sample; its flagged ranges keep the table's text.
  Problems at the tissue surface are left out: partly empty slices are
  one-sided by nature.
- A one-sided problem shows a **picture** (`report.one_sided_pictures`, written
  by `report` under `thumbs/`). Each row shows two crops of ONE slice, from
  the low third and the high third, at the same contrast; the bottom row is
  the same stack at a depth where it is as usual, at least `long_window`/2
  slices away. Both crops come from one exposure, so only their place in the
  field differs. The stack is the problem's typical one at the depth of its
  worst-looking flagged range (its ratio closest to the median over the
  problem's stacks), not that flagged range's own stack, whose ratio can be
  inflated by tissue content. In Mouse-A that is stack 144 at depth 341
  (2.04×, median 2.19×) against depth 1757 (1.09×).
- Every picture is drawn at the 1st-99.5th percentile of its crops (`preview.window`) and keeps that range
  (`windows` in `events.json`'s pictures): a click on a crop, a slice of a side view or a row of a one-sided picture
  sets the viewer's contrast to the range that crop was drawn with, so the viewer shows what the picture does
  (the stacks' image layers only; seam pictures open nothing).
- Blur along one axis is pictured as its slice next to the nearest unflagged tissue slice, both
  around the tissue's centre (`preview.event_picture`).
- Flagged ranges get pictures too (`report.event_pictures`,
  `preview.event_picture`; up to 400 per report, `report.MAX_EVENT_PICTURES`),
  crops of 160 µm at one contrast: every problem's worst flagged range first,
  then the rest in the stepper's order (`report.picture_order`), so no problem
  goes without one because an earlier problem has many flagged ranges. A flagged range without
  a picture says why: past the limit, a kind with no picture yet (saturation,
  stripes), no normal slice with tissue near enough to
  compare with, or unreadable slices (`picture_gaps` in `events.json`). A
  problem shows its own picture (one-sided blur) or its worst flagged range's;
  stepping to another of its flagged ranges, or jumping to its first or last
  slice, shows that one's instead, and the **Every flagged range** table has a
  thumbnail of each. A blur flagged range shows its worst spot next to the
  same spot at its **comparison slice**: normal sharpness and the same kind of
  tissue (see [Comparison slice](#comparison-slice)), and under them a
  **side view** through the worst spot (see [Side view](#side-view)). The sharpest-edges part
  of the cause check compares with the same slice. Bad slices, sideways
  shifts, local changes, spacing jumps and brightness jumps show the slice
  before, the flagged slice and the slice after.
- The **sharpness balance** chart plots the median over stacks of both ratios
  by depth. Clicking it opens a typical stack at that depth, the one
  whose own ratio is closest to the median, whole in view, with its two
  compared thirds boxed in white over `short_window` slices.

## Cause check: imaging error, sample or tissue

A score says a slice is unusual for its stack, not why. Tissue can look unusual
too: a vessel (a dark lumen beside a bright wall), a dark region, a fibre tract
or the tissue's edge lowers fine detail or throws off the spacing estimate.
`report` therefore runs a **cause check** on the worst flagged ranges
(`evidence.gather`; which ones, under **not checked** below). It reads the
full-resolution images again, in small crops, and caches the results in
`evidence.json`. The check has four parts:

1. **Same tissue, two stacks** (blur; spacing jumps without the per-patch measures).
   Neighbouring stacks image the same strip of tissue in their overlap, at the
   same depth, from another part of their field and at another time. The
   change is measured in this stack's part of the strip and in the
   neighbour's view of it. A change the tissue causes shows in both; one from
   this stack's imaging does not. For a spacing jump, the strips also show whether
   the jump reaches the stack's edges: a stage step moves the whole image.
2. **Sharpest edges** (blur, anywhere in the stack). Real blur widens every
   edge, the sharpest included, while soft-looking tissue keeps sharp borders.
   At full resolution around the worst spot, the 99.5th percentile of
   the gradient over the intensity range is compared with the same spot at the
   [comparison slice](#comparison-slice): normal sharpness and the same kind
   of tissue, 20 or more slices outside the flagged slices. It is then
   compared with what blur of the same strength does to it: blurring clean
   Mouse-B tissue by 0.15–2 µm gives (`evidence.EDGE_CALIBRATION`):

    | fine detail left | 90% | 66% | 35% | 9% |
    |---|---|---|---|---|
    | sharpest edges | 0.90× | 0.73× | 0.56× | 0.40× |

3. **Whole image or one region** (spacing jumps, sideways shifts; from the
   per-patch measures, no reads). A stage step lowers the correlation in every
   patch (`field_frac`), and a stage jitter moves every patch together
   (`moving_frac`). Where the slice's shift was not its tissue's (`moving_frac`
   over `jitter_max_moving`, marked `misaligned`), the patches were compared
   misaligned and all decorrelate, so a spacing jump there is inconclusive
   unless the stack's edges decide. Detection already needs most of the tissue to move with a
   sideways shift (`jitter_max_moving`): in sparse tissue the slice's shift can
   follow one bright object while the tissue stays where it was (Fly-B stack
   308: shifts of 3–15 px on 40 slices, with 12 to 16 of its 13–17 tissue
   patches not moving).
4. **Mirrored slice** (mismatched slices, every one). With the coarse
   illumination removed (`mirror_highpass_um`, 10 µm), the flagged slice is
   correlated with the nearest unflagged slice, as recorded and
   flipped left–right, up–down and by 180°. Flipped back, a slice saved
   mirrored matches its neighbour as well as neighbouring slices match each
   other (at least `mirror_match`, 0.8, of it, and 0.3 above as recorded). The
   picture then adds the slice flipped back.

The check's result is the **cause** (`verdict` in `events.json`; shown as
`evidence.VERDICT_LABEL`):

- **imaging error** (`acquisition`): the microscope recorded it badly. The stack
  is blurrier than the neighbouring stack on the same tissue, or even its
  sharpest edges are blurred, or the whole image jumps (a spacing jump) or
  shifts (stage jitter), or a slice was saved wrong (mirrored, matching neither
  neighbour even flipped, repeated or blank).
- **neighbours have it too** (`depth`): the neighbouring stack is just as
  affected on the same tissue. So it is the sample or the light path at that
  depth, or the tissue itself having less small structure there (the
  neighbour images the same tissue, so it cannot tell these apart); not one
  stack's recording, and re-imaging one stack won't change it.
  The two can only be told apart when stacks start at clearly different
  heights, or by re-imaging. In Mouse-A the stacks start within 29 slices of
  each other.
- **sample moved** (`sample`): part of the image shifted on its own (a shift
  that is not the stage).
- **not an error** (`tissue`): the image is as sharp as usual there; the tissue
  just looks softer. The sharpest edges are intact, or a spacing jump is
  confined to one region. The problem has no tier (`tier` is null in
  `events.json`; `looks` keeps the one it would have): how bad applies to
  errors. It shows its measurement without a badge or "obvious", is left out
  of the major, minor and faint counts and filters (the report's and the
  index's), and is listed last (see
  [Ranking](#ranking-how-bad-it-looks-not-how-high-it-scores)).
- **inconclusive** (`unclear`): the check ran but settled nothing: its parts
  disagree, or there was nothing to compare with. For blur, that includes no
  [comparison slice](#comparison-slice) nearby.
- **not checked** (`unchecked`): a check exists for the kind
  (`evidence.TESTED_KINDS`), but the budget did not reach this problem. The
  budget (`evidence.pick_events`) goes to every problem's worst-looking
  flagged range first, in the problems' ranked order; then to up to 3 in all
  for each problem that spans several stacks (`events_per_issue`); up to 300
  flagged ranges per report (`max_events`), plus every bad slice up to 200
  (`max_frames`). So it reaches as many problems as it can, worst first,
  before it deepens any. On a large dataset (Fly-A) it still runs out,
  and the rest read not checked.
- **no check for this kind** (`notest`): only blur, spacing jumps, sideways
  shifts and bad slices have a check so far.

A problem's cause is the most common one among its checked flagged ranges. The
report shows it as a badge under the problem's reason, with the first clause
of why ("blurrier than the neighbouring stack on the same tissue", "softer-looking
tissue, not blur", "saved mirrored (left-right)"), and can filter by it.
**details** has the check in full, with how many flagged ranges said what.

For blur, the picture shows what the check compared, at full resolution, under
the analysis-level crops (`report.blur_closeups`). At the analysis level, 4×
coarser, blur that loses half the fine detail can look like smooth tissue; at
full resolution the borders tell them apart. Two pairs of crops, 80 µm across
(`preview.CLOSEUP_UM`, the edge test's crop) and each at its own contrast:

- **the sharpest-edge crops**: the worst spot at the flagged slice and at the
  comparison slice, with the edge result ("sharpest edges 0.35× as sharp as at
  the normal slice, where blur this strong would leave about 0.46×");
- **the same tissue in the neighbouring stack**, when the blur reaches their
  overlap (this stack's strip under 85% of its usual fine detail,
  `evidence.SOFT_STRIP`; the softest such neighbour): the overlap's square
  nearest the worst spot in both stacks at the same depth, with each one's fine
  detail there. Softer in this stack only: its imaging. As soft in both: the
  tissue, or that depth of the sample.

Only the flagged ranges the check measured have them (on Mouse-A, 4 of its 31
blur ranges, every blur problem's worst among them). Click a crop to view it in
the viewer, close up.
`summary.md` has a cause column, and the index shows each problem's cause.
For sample-wide and multi-stack problems, "blurrier than the neighbouring
stack" does not count: with one-sided blur, one stack's sharp side faces its
neighbour's soft side, so the comparison measures field position.

On the reference data the stripe is **neighbours have it too** ("the neighbouring
stack is just as blurry on the same tissue; even the sharpest edges are
blurred"). Its centre sits at the same depth across the whole 2.9 × 1.3 mm
sample, with no tilt, and it worsens steadily along x within stacks and across
the sample (stack worst-detail vs x: correlation −0.81). So it is not a fault
during some stacks' imaging. Whether the sample or the light sheet's path at
that height causes it is open. Mouse-B's deep end is an **imaging error**: stack
359 is much blurrier than its neighbours on the same tissue. Mouse-B's spacing
jumps are **not an error** (normal spacing at the stack edges), and so are the
small Mouse-A dips (edges intact). See [Validation](validation.md).

### Comparison slice

A blur flagged range's picture and its sharpest-edges check compare its worst
spot with the same spot at one other slice of the stack
(`preview.matched_reference`, through `evidence.reference_for`). That slice
must be like for like:

1. **Normal sharpness:** fine detail at least 0.8× the median over the stack's
   tissue slices within ±400 slices (±`long_window`/2, as `detail_rel`), and
   at least 20 slices outside the flagged slices.
2. **The same kind of tissue** at the worst spot. Each crop is described at
   12 µm (`preview.coarse_profile`, `COARSE_UM`): its smoothed 10th, 25th,
   75th and 90th percentiles over its median, the median's brightness, and its
   orientation coherence from a structure tensor. `preview.tissue_distance`
   compares two crops against `TISSUE_LIMITS`: 0.3 in spread, 0.6 in log
   brightness, 0.2 in coherence.

Of the 8 nearest slices at normal sharpness, the closest match wins.

This replaced the nearest unflagged slice with tissue at least 20 slices away
(`preview.reference_slice`, now only a fallback when a flagged range has no
worst spot). An unflagged slice can be soft too: one fly stack's comparison
slice had fine detail 0.015, itself blurry. And a change of tissue reads as
blur, because the fine-detail measure counts texture: a fly fibre tract
against a layer of cell bodies. The limits were tuned on reference pairs
([Validation](validation.md#comparison-slice)).

The picture's label says which slice it got:

- "slice N: normal sharpness, same kind of tissue, K slices away";
- "slice N: normal sharpness, but other tissue, K slices away", the nearest
  normal slice, when none matches; the caption says the picture alone can't
  show blur;
- "slice N: unflagged, K slices away", as before, when no slice is at normal
  sharpness or the flagged range has no worst spot.

With no like-for-like slice, the edge check returns `no_match`, and a blur
problem's cause is **inconclusive**: "no similar tissue at normal sharpness
nearby to compare its sharpness with". The exception is a stack blurrier than
its neighbour on the same tissue: that needs no comparison slice, and reads
**imaging error**. `EvidenceConfig.reference` names the rule, so cause checks
cached under the old one are redone.

### Side view

Even like for like, the comparison slice is other tissue, so a soft look can
be the tissue. A blur flagged range's picture therefore adds a cut down
through its worst spot (`preview.side_view`): the crop's width along the row
through the spot, depth left to right at true scale (each slice
`z_step / pixel size` columns wide, 1.6 at level 2), from 120 slices before
the flagged slices to 120 after (`SIDE_MARGIN`), at most 480 slices
(`SIDE_MAX`) around the worst one. A band under it marks the flagged slices
(white) and the worst one (grey). The same structures run from normal tissue
through the flagged slices into normal tissue, so where they smear is the
blur, with no other slice to compare with. Clicking it jumps the viewer to the
slice under the pointer. It is one row read through a few hundred slices,
about a second a picture.

Two other ways were tried on Mouse-A's blur and rejected. Sharpening the
flagged crop (a Wiener deconvolution of the blur measured between the two
crops) adds halos and cannot bring back lost detail: at fine detail 19% of
normal, the measure rises from 0.006 to 0.08 mostly as amplified noise.
Blurring the comparison crop until its fine detail (`patch_hf`) matches the
flagged crop's takes a Gaussian of only 0.3–0.9 µm, which leaves it looking
unchanged, while the flagged crop looks clearly hazier: the measure counts the
finest scale, but blur shows as haze and lost contrast at larger ones. It
would have shown such blur as harmless.

## Problems

The report and `summary.md` lead with **problems**: the flagged ranges that
belong together, merged (`report.group_issues`). A problem is one thing that
looks wrong, counted once however many stacks it shows in, so a cause belongs
to one thing. The report numbers them P1, P2, … in ranked order, and labels them
so on its charts:

- Flagged ranges of the same kind and the same cross-stack scope (sample-wide,
  multi-stack or regional) whose depth ranges overlap, within 25 slices, are
  one problem seen in several stacks. The Mouse-A stripe's 30 flagged ranges
  in 28 stacks are one problem ("28 of 30 stacks · depth 172–440 · 30 flagged
  ranges").
- Stack-local and undetermined flagged ranges of a kind are one problem per
  stack: a stack's own flagged ranges of that kind, whatever their depths,
  with a button per flagged range. (They used to be one problem per kind,
  whatever their stacks: "blur, stacks 171 and 188". Counts rose with the
  change, Mouse-A from 3 to 4 problems and Fly-B from about 67 to about 490.
  That is a changed definition, not more errors.) The report header and the
  index footer say how many problems are in single stacks: "487 problems (362
  in single stacks)".
- Two kinds are grouped by where they are instead of by depth: bad slices at a
  stack's first or last slice (stacks start at different depths), and blur at
  the tissue surface, one problem per side.

Nothing is re-scored; `events.json` still lists every flagged range.

### Ranking: how bad it looks, not how high it scores

A score says how unusual a slice is for its stack, so it can't rank problems: a
steady measurement scores high for a small change. Mouse-B's spacing jumps score
24.8 for a spacing 1.64× the usual, while the Mouse-A stripe, which leaves 20%
of the fine detail, scores 15.4. The score therefore only decides what is
flagged. Problems are ranked by their **effect** (`attribution.effect`), read
from each flagged range's own measurement on one 0–1 scale. The scale is
linear in the measurement: 0.2 is visible up close, and 0.5 is obvious, at
`OBVIOUS_AT`:

| kind | measurement | visible up close (0.2) | obvious (0.5) |
|---|---|---|---|
| `blur` | fine detail left (`detail_rel`) | 80% | 50% |
| `jitter` | shift (`max_shift_um`, at the analysis pixel size) | 0.4 µm | 1 µm |
| `intensity` | change | 20% | 50% |
| `z_step` | spacing off the usual | 0.4× | 1× (a skipped plane) |
| `saturation` | saturated pixels | 0.4% | 1% |
| `stripes` | axis-line power over its baseline | 1.4× | 2× |
| `directional_blur` | x/y fine-detail balance off its baseline | 1.3× either way | 2× either way |
| `local_discontinuity` | patches that stop matching | 2 | 4 (a 2 × 2 group, 160 µm at s2) |
| `local_motion` | the region's own shift | 0.4 µm | 1 µm |
| bad slices (`dropped_frame`, `duplicate_frame`, `unrelated_frame`) | | | always (a whole slice is wrong) |
| `discontinuity` | none yet: counted as visible | | |

Each problem is then rated for **how bad** it is (`attribution.tier`; `tier`
in `events.json`, where the lowest level is `note`, shown "faint"). It is how
visible the problem is and over how many slices. It says how the
problem looks only; the cause says what it is, and does not change the tier.
`reason` says why, for example "fine detail 20% of normal · obvious, 3289
slices in all":

- **major:** obvious over at least `MAJOR_SLICES` (10) stack-slices (slices
  summed over the problem's stacks), or a bad slice in the middle of a stack;
- **minor:** visible up close; obvious, but over fewer slices; a bad slice only
  at each stack's first or last slice (minor by position); or its size not
  measured;
- **faint:** barely visible.

**Can't judge** (`unjudged`) is not a fourth level but the lack of a rating:
the problem is at the tissue surface, or has too little to judge it by:
  the problem's worst flagged range was measured where under 50% of the slice
  is tissue (`attribution.THIN_TISSUE`) or under 25% of its patches have
  structure, the rest being haze (`THIN_FEATURES`). Fine detail, a shift or a
  change measured there says little. A problem's worst range is chosen among
  those that can be judged, so this applies only when all its ranges are
  such slices. Bad slices (blank, repeated, mismatched)
  and seams are exempt. The same two figures drive the report's sliders; this
  cap is the default, the sliders hide more. On the references it took 32 of
  the 47 major problems of the two fly datasets out of the rating (where the tissue
  ends, deep haze) and none of the 14 in the six mouse datasets.

Problems judged **not an error** come last, without a tier, ordered among
themselves by the tier they would have (`looks`). The rest are
ordered by how bad, seams after the imaging problems of their level (a
registration can be redone, an acquisition cannot), with surface problems last in their level, then by
visibility (obvious, visible up close, subtle), then by extent. In the report,
the faint, the can't-judge and the not-an-error ones come after a divider ("faint, can't judge, or
judged not an error"), and the list is paged (25 a page by default). On Mouse-A the stripe is
the only major problem. The mirrored first slices are minor, and the small dip
in stack 171 (82% of the fine detail left) is faint. Mouse-B's only major problem is the loss of detail where
its tissue ends (stacks 358 and 359). Its blur dips (52% at worst) come before
the spacing jumps, which are both visible up close but cover fewer slices.
A problem's **worst slice** button jumps to its worst-looking flagged range,
the one with the largest effect; **first flagged slice** and **last flagged slice** jump to
where the problem starts (shallowest) and ends (deepest).

The cut-offs are judgement calls, not yet calibrated against what the team
would re-image or what downstream tracing tolerates
([Roadmap](roadmap.md)).

## Stack outliers

Some problems don't show up along z within a stack, for example a stack that is
out of focus at every depth. For these, each blur metric is also compared
**across stacks at the same depth** (the median and MAD over stacks). Two kinds
of **stack outlier** result (`tile_findings` in `events.json`):

- `tile_blur`, shown "less fine detail than the other stacks": the stack's median
  cross-stack blur score is above `tile_outlier_z` (3). Usual causes: tissue
  content (for example many large nuclei) or a focus offset over the whole
  stack; compare it with its neighbours across the stack edges.
- `tile_z_step`, shown "spacing unlike the other stacks": the stack's median
  `dz_um` differs from the dataset median by more than `tile_dz_rel` (10%).

The "Blur vs. other stacks at the same depth" heatmap in `report.html` shows
the per-slice cross-stack score.

## Seams between stacks

Where two neighbouring stacks overlap, both image the same tissue, so through
the registration their overlaps should line up. Where they don't, the stitched
volume has a **seam**: structures break or double at the stack edge. A seam is
not an imaging error of either stack: the registration is off there, or the
sample moved or swelled between the two stacks' acquisitions. Every other kind is
flagged from one stack's own slices; a seam needs both stacks' images, so it has
its own command, `liconn-err seams DIR` ([CLI](reference/cli.md)), which writes
`seams.json`. `report` turns it into flagged ranges whenever that file is there.

**How it is measured** (`seams.measure`, `SeamConfig`). For each pair of
stacks sharing an edge, every 100 slices (`every`) of the depth they share, stack
*a*'s overlap strip is compared with stack *b*'s view of the same place,
resampled through both registrations (so rotations, shear and tilt, as in the
fly data, are followed). The comparison is the normalised cross-correlation of
fine detail (each image minus its 2.5 µm Gaussian blur), over sideways shifts of
up to 10 µm (`max_shift_um`) and depth offsets of up to 6 slices (`max_dz`), with
the peak refined to sub-pixel. Each sample records the match as registered and at
its best, the shift and depth offset of the best, the share of each strip that is
tissue (at the dataset's tissue floor), and whether the best sits at the edge of
the search (the true offset may be larger). Stacks that touch only at a corner
(an overlap under 100 µm long, `min_length_um`) are skipped: a small square gives
noisy estimates, and their edge-sharing neighbours show the same. It reads small strips of the images
at the analysis level: about 5–10 minutes for a 30-stack mouse dataset with four
workers; a fly dataset of 500 stacks belongs on the cluster.

**What is flagged** (`seams.seam_events`, thresholds in `DetectConfig`). Samples
count only where both strips are mostly tissue and neither slice is blurry, bad
or out of tissue, since blur alone lowers the match. Each pair is judged on
running medians over 5 consecutive samples (`seam_window`, 500 slices): a single
sample's best depth wanders by a slice or two, as slices 1 µm apart look alike,
while a registration error is a steady offset. A sample is off when the best
match needs a sideways shift of at least 1.5 µm (10 pixels at full resolution) or
a depth offset of at least 3 slices and is at least 0.2 better than as
registered, or when nothing matches 0.4 within the search. Two or more off
samples in a row of one pair make a seam flagged range, on the pair's
lower-numbered stack, from half a step before the first to half after the last;
its `pair` lists both stacks, and both count for how far it spreads and in the
problem's stacks. Its measure is `misfit_um`: the sideways or depth offset (one
slice taken as its spacing in µm), whichever is larger, or the search's 10 µm when
nothing matches; 3 µm is obvious. Its **how unusual** is the largest misfit, in
µm. The picture (`seams.seam_picture`) has two columns, as registered and lined
up (*b* moved by the measured offset), drawn twice as large, each stack at its own
contrast. Its top row is a cut straight down across the seam, depth downward at
true scale, stack *a* left of the white ticks and *b* right: as registered,
structures break or step at the ticks (a depth offset is a step); lined up, they
continue. Its bottom row is the overlap from above, *a* in magenta and *b* in
green: grey where they agree, doubled where they don't, which also shows offsets
along the seam, which the cut cannot. The viewer jump frames the two stacks'
whole overlap in the white box (`report.seam_place`), with the crosshair on the
join: the edge of the flagged stack, drawn on top, where its image ends, one
edge of the box (tick **colour stacks** to see the two stacks apart). The
samples themselves use a strip inside the overlap, the search's margin left
out.
The report header and `summary.md` also give the share of usable samples that
line up.

On the mouse datasets most overlaps line up within about 1 µm, and a seam runs
along one or two stack boundaries. The fly datasets have not been measured this
way yet; sampled Fly-A overlaps with tissue line up within about 1 µm
([Validation](validation.md#seams)).

## Trends: what no single slice shows

Every flagged range compares a slice with its stack's normal. Three things
escape that, and `liconn-err trends DIR` ([CLI](reference/cli.md)) looks for
them in the saved metrics and `seams.json`, without reading images
(`trends.py`, thresholds in `TrendConfig`). It writes `trends.json` and prints
a line each; nothing is added to the report or to the flagged ranges yet.

**A repeating pattern** (`trends.strongest_line`, `shared_lines`). A measure
that goes up and down every few slices, by too little for any slice to stand
out, is a narrow line in that measure's spectrum along depth. For brightness,
the two shifts, spacing, mid-band correlation and fine detail, each stack's
longest run of usable slices (as the checks between two slices,
`min_usable_cov`) has its rolling median over 61 slices taken out, and its
spectrum is averaged over half-overlapping 512-slice segments. A line is a
frequency whose power is at least 6 times the median of the bins 4 to 20 away
on both sides, at periods of 2.2 to 16 slices (noise alone stays under 4 with
five or more segments; shorter runs are not judged, and nearer the 61-slice
window the spectrum falls away and reads as a line). Its size is that of the
sine fitted at that frequency. The tissue differs from stack to stack, so a
line at the same frequency in at least half the stacks is the instrument's.

**Stacks sliding past each other** (`trends.seam_drift`). A seam is flagged
where two stacks' overlap lines up only after a shift of 1.5 µm. Whether that
offset is constant or grows with depth says more: a constant offset is the
registration, a growing one is the sample or the stage moving while the stacks
were taken. For each pair, a line is fitted (Theil-Sen, which a few bad samples
do not move) to the sideways offsets of its matching samples (best match at
least 0.4, not at the search's limit, at least 8 of them); the result is the
change over the depth sampled, per 1000 slices, and the samples' scatter about
the line. A pair slides when the change is at least 1.5 µm.

**Slices no rule flagged** (`trends.spikes`). Tissue changes smoothly from
slice to slice: a bright cell passing through raises a stack's brightness over
tens of slices, which a score against the stack's normal reads as very unusual
(thousands of such slices per dataset score over 8). A fault of one slice does
not. So every saved measure, also the ones no rule reads (`frc_cutoff`,
`spectral_slope`, the percentiles, the lag-2 correlations), is compared with
both the slice before and the slice after: a spike is above both or below
both, and its size is the smaller of the two differences (a step, such as the
edge of a bright object, differs from one neighbour only). That is taken over
the typical size of such differences, in the stack or in the 15 slices before
or the 15 after it, whichever is largest (where a bright object passes through, every
slice differs from its neighbours by more than the stack's usual). A slice at
10 or more, in tissue, with no flagged range within 5 slices, is listed with
the measures that stand out.

Each has a form for use during acquisition: the spectrum of the last 512
slices, the line through the overlap samples so far, and a slice judged when
the next one has arrived. What they found on the reference datasets is under
[Validation](validation.md#trends).

