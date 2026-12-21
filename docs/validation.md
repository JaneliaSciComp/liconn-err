# Validation

All runs use pyramid level 2 with default settings. The numbers below are for
the patch-based blur score.

## Synthetic data (tests)

`tests/test_report.py` builds a three-stack BigStitcher dataset from one
isotropic 3D random field with Poisson noise. It injects:

- a blurry stripe at the same depth in every stack → flagged in all three
  stacks, scope `sample-wide`, usual cause "sample preparation";
- extra blur in one stack only → stack-local, "focus failure";
- a 5/−4 px lateral jump in one slice → a sideways shift (`jitter`), stack-local.

`tests/test_spectral.py` checks that the z-step estimator recovers 1, 2 and
3 voxel spacings within 15%, and that sub-pixel shifts are recovered within
0.15 px.

## Mouse-A (known blurry stripe)

`20260101_MouseA/intensity_correct/dataset.xml`:
30 stacks, 4096 × 2560 × 2501, imaged August 2026. The team reported blur in
the upper part of the stack, visible in xz.

- **Stripe found at depth ≈ 180–440** (stack slices ≈ 230–420). It is flagged in
  28 of 30 stacks, and all 28 are `sample-wide`, usual cause "sample preparation". An xz
  render of stack 124 confirms visible smearing over the same range. (With
  whole-slice metrics it was flagged in only 18 stacks.)
- **The stripe is graded.** It is strongest in the x ≈ −6200 column of stacks
  and weakest on the opposite side (x ≈ −24000).
- **Correlation behaves as expected:** broadband adjacent-slice correlation
  rises inside the stripe (0.93 → 0.98 in stack 124).
- **No sideways shift:** no adjacent-slice shift above 0.25 px anywhere.
- **The first slice of every stack is a mismatched slice** (30 of 30
  stacks; `unrelated_frame`, one sample-wide problem). Slice 0 correlates at
  −0.01 to 0.12 with slice 1, while slices 1 and 2 correlate at 0.92–0.96 and
  no other pair of tissue slices drops below 0.89. It was invisible until the
  short baselines padded the stack ends by mirroring (see
  [Detection](detection.md#flagged-ranges-and-their-kinds)): slice 0 had been its own baseline.
  It is not stale: it is slice 0 written **mirrored left–right**. Flipped
  back, it correlates 0.93–0.97 with slice 1, as well as slices 1 and 2
  correlate, and its correlation with slices 1–4 falls off exactly as slice
  1's does with slices 2–5: a real exposure one step above slice 1. So the
  camera or the acquisition software flips the first slice of each stack; the
  data can be recovered by flipping it back. In four random stacks of each of
  the other five datasets, the first slice is normal. The cause check tries
  this on every mismatched slice; here the cause is an imaging error, "saved
  mirrored (left-right): flipped back, it matches slice 1".
- **z-step estimate:** `dz_um` ≈ 0.55 µm throughout (1.0 µm nominal). This is
  the expected low bias from axial blur; it is steady across depth and stacks.
- **1 other blur flagged range** (stack 171, z 36–65, 82% of the fine detail
  left; about 60 with whole-slice metrics), a faint problem of its own, so
  Mouse-A has 3 problems (1 in a single stack). A second, one slice of stack 188
  at z 502 with 90% left, scored 4.3 in a very steady stack; the blur minimum
  size (15% of the fine detail lost,
  [Detection](detection.md#flagged-ranges-and-their-kinds)) removed it. Four short blur flagged ranges that ended exactly
  `edge_margin` + 1 slices before the tissue runs out (tilted tissue surface)
  went away once baselines left out the empty slices beyond the tissue.
- **7 `tile_blur` stack outliers** (less fine detail than the other stacks: 124, 139,
  154, 169, 184, 170, 185). They
  form one contiguous column whose `patch_hf` is about half the other stacks'
  at every depth. At full resolution, stack 139 at mid-depth looks
  sharp but is dominated by large, smooth nuclei. So these most likely reflect
  tissue composition, not seven autofocus failures (known problem below).

## Mouse-B (reported clean)

`20260101_MouseB/intensity_correct/dataset.xml`:
36 stacks, 4096 × 2560 × 3900.

- **Vessel false alarms are gone.** Whole-slice metrics gave 147 flagged
  ranges, including 25 multi-stack blur ones. xz renders showed these were
  sharp tissue where large blood vessels cross neighbouring stacks. With patch
  metrics there are 33 flagged ranges, and none are at the old vessel depths.
- **Its deep end loses detail (major).** Stacks 358 and 359 lose fine detail
  over the last ~100 slices before the tissue ends, down to 10% of normal at
  depth ≈ 3556–3629. Their slices stay full of tissue all the way: every
  patch clears the stack's tissue floor. Slices of stack 359 at z 3400–3620 go
  from sharp to very blurry. This is not the tilted-surface artefact it was
  labelled as before. It could be degradation deep in the sample (scattering,
  aberration), or damaged tissue at its edge.
- **Tissue-bottom artefacts.** With empty slices in the baselines there were
  6 multi-stack blur flagged ranges at depth ≈ 3527–3708. Tissue-only baselines
  cut Mouse-B's blur flagged ranges from 28 to 15, and the stack tissue floor to 9. No
  partly empty surface slices remain.
- **4 `z_step` flagged ranges** (spacing jumps in stacks 274 and 275): single slices whose estimated
  spacing is 30–60% above the local baseline (e.g. 0.90 vs 0.58 µm), with
  small matching correlation dips. They are unconfirmed; the stage log would
  settle them. A fifth (stack 275, z 639) sat at exactly 1.30× the baseline and
  is 1.29× with tissue-only baselines, under the 30% rule.
- **6 stacks with short blur dips (52% of the fine detail at worst) and 6
  `tile_blur` stack outliers** (stacks 245–247, 260, 261, 275, again adjacent) remain
  as a review list.

## Error volumes

The `liconn-err serve` volumes (see [Live error overlays](data.md#live-error-overlays)),
with the default display floors. Measured before the baselines left out the
empty slices beyond the tissue: the surface flagged ranges named here are
gone from the current reports.

`QC: less fine detail, by patch` on Mouse-A:

- **The stripe is lit, the rest mostly dark.** Inside the boxes of the stripe's
  28 flagged ranges, 31–85% of tissue cells are lit (about two thirds in most). In the same stacks at
  other depths, 1.5–6% are lit.
- **Pooling is what makes it readable.** Count the slices the per-slice
  detector calls blurry (score ≥ 4). Unpooled per-patch scores light 33% of
  tissue patches there, and 6.7% in clean slices (score < 1). The 3 × 3
  pooled scores light 68% and 1.2%. Speckle along z barely changes with z
  smoothing (a 9-slice median only takes 14% down to 11% at floor 1.5), so
  pooling is lateral only.
- **The surface artefacts are dark.** The four short stack-local flagged
  ranges at the tissue bottom have 0% of cells lit.
- **The content column is dark.** The seven `tile_blur` stacks have 0.9–2.4%
  of cells lit outside the stripe.
- **`QC: less fine detail, by slice`** uses the *Blur vs. the stack's other depths* chart's range (from
  1.5), so it lights the slices the chart shows. At that floor it faintly
  lights 6.2% of clean slices, as the chart does; 1.8% are above 2 and 0.08%
  above 3.
- **Cost:** 12 s to score all 30 stacks when the server starts, then about
  3 ms per 64³ chunk. The report page is built from those scores in about
  9 s after start-up, and then served from memory.

`QC: less fine detail, by patch` on Mouse-B (reported clean):

- **Clean slices stay clear:** 1.4% of tissue patches are lit (Mouse-A: 1.2%),
  and 2.8% of all tissue cells.
- **The flagged ranges are mostly not confirmed by the patches.** In slices the
  per-slice detector calls blurry, 26% of patches light up (Mouse-A's stripe:
  68%). Most of the near-bottom surface flagged ranges have 0–14% of their box
  lit.
- **A few boxes are partly lit** and are worth a look in the viewer. These
  are stacks 359, 357 and 329 near the tissue bottom (35–49%), and stacks 317
  (z 831–854) and 260 (z 1657–1760) at mid-depth (22–42%).
- **The six `tile_blur` stacks** have 0.8–3.1% of cells lit, so they are not
  blurrier than their own baseline, as in Mouse-A.

## One-sided blur (Mouse-A stripe)

- **The stripe is one-sided.** It is sharper at low x than at high x (left
  vs right in the viewer) in 25 of its 28 stacks: 2.43× at the worst slices,
  against 1.33× usually.
- **The median over stacks shows the same depth range.** Low-x ÷ high-x rises
  from about 1.2× elsewhere to 2.2× in the stripe core (depth 250–380),
  while low-y ÷ high-y (top ÷ bottom) stays at 0.92–0.96× throughout.
- **The same tissue is imaged differently.** In the stack overlaps it is about
  2.2× sharper seen from a stack's low-x (left) edge than from its neighbour's
  high-x (right) edge at the stripe depths, and about 8% sharper elsewhere
  (overlap prototype).
- **Interpretation (unconfirmed).** Together these point to the light sheet
  entering from the low-x side and degrading as it crosses the tissue at those
  depths. The stripe would still be caused by the sample, but its blur would
  be optical. Illuminating from the other side, or from both sides, might
  reduce it.
- **Mouse-B has no one-sided problems.**

## Cause check (s2)

Before the cause check, scores alone ranked these. The causes it found
([Detection](detection.md#cause-check-imaging-error-sample-or-tissue)), measured when the edge check still
compared with the nearest unflagged slice. With the like-for-like comparison slice, the stripe and the mirrored
slices keep their causes; stack 171's dip compares at 0.86× instead (between blurred and intact), and as its
neighbour is sharper on the same tissue it now reads as a faint imaging error.

| problem | cause | why |
|---|---|---|
| Mouse-A stripe (28 stacks, 19% detail) | neighbours have it too | sharpest edges 0.51× (blur this strong gives 0.46×), and the neighbouring stacks are just as blurry on the same tissue; same depth across the sample, worse along x |
| Mouse-B deep end (stacks 358, 359) | imaging error | stack 359 loses far more than its neighbours on the same tissue (fine/coarse 0.00–0.10× against 0.11–0.23×); edges 0.34× |
| Mouse-B spacing jumps (stacks 274, 275; 1.33–1.64×) | not an error | spacing at the stack edges 0.95–1.14× usual: a stage step would move the whole image |
| Mouse-C S4 spacing jumps (5 stacks, 1.54×) | not an error | normal spacing at the stack edges |
| Mouse-A stack 171 dip (82% detail) | not an error (now imaging error, faint; see above) | sharpest edges 1.01× usual |
| Mouse-B stack 260 dip | not an error | sharpest edges 1.26× usual, and the neighbour sees the same tissue as equally soft |
| Mouse-C S3 stack 683 (48% detail) | neighbours have it too, mostly | the neighbour sees it equally soft (0.48× and 0.50×); edges 0.77×, between blur and intact |

With the per-patch measures (all six datasets re-analyzed at s2), the spacing
jumps' causes come from the whole image: at Mouse-B's and S4's spacing jumps only
0–10% of the tissue patches decorrelate, where a stage step would decorrelate
them all. The stack-edge strips gave the same answer.

**No local discontinuities or local motion in any dataset.** Across all stacks,
tissue patches correlate with the same patch of the previous slice at 0.86 or
more in 99.99% of cases (0.66 in Mouse-C S2), and at 0.62 or more everywhere.
The exceptions are Mouse-B stack 359's blurry deep end and one dim, nearly empty
patch at the top edge of S2 stack 1079 (0.24–0.37 over many slices: low, but
not a change). Their own shifts beyond the slice's stay under 0.9 px in 99.99%
of cases. The thresholds (correlation under 0.5 and 3× its own baseline; 2 px
and 4× its own baseline) sit well beyond that. The synthetic tests show they
fire on a region of new content or one that moved on its own.

Two of the blur spots looked "saturated" in the viewer. They are vessels: a
dark lumen beside a bright wall, which the viewer's contrast shows as white.
At most 0.016% of any flagged slice was at the camera's ceiling.

The edge calibration comes from blurring clean Mouse-B tissue at full resolution
with Gaussians of 0.15–2 µm (six stacks; spread under ±0.04 at each strength).
The calibration removes noise along with detail, while real blur keeps the
noise. Real blur may therefore read as a little sharper than the table says;
the margins (`edge_blur_margin` 0.1, `edge_tissue_margin` 0.25) allow for it.

## Comparison slice

The [comparison slice](detection.md#comparison-slice)'s limits were tuned on
reference pairs:

- **Real blur of the same tissue stayed within them:** Mouse-A's stripe, and a
  fly stack at 11% of its fine detail. Their orientation gaps were 0.10 or less.
- **Other tissue did not:** a fly fibre tract against a layer of cell bodies
  (orientation coherence 0.63 against 0.32), a vessel against plain tissue,
  and haze against tissue.
- **Orientation separates the tract from the cell layer.** Brightness
  statistics alone did not (0.11).

## A plain fine-detail cut-off

What the report's fine-detail cut-off lights (tissue slices that lost at least
that share of their stack's usual fine detail), against the flagged blur ranges:

| dataset | cut-off | tissue slices lit | of them flagged | flagged blur ranges that stay under it |
|---|---|---|---|---|
| Mouse-A | 20% | 6.8% (30 stacks) | 66% | 0 of 31 |
| Mouse-A | 30% | 3.8% (27 stacks) | 90% | 2 of 31 |
| Mouse-A | 50% | 1.2% (12 stacks) | 100% | 19 of 31 |
| Mouse-B | 20% | 2.7% (35 stacks) | 6% | 1 of 9 |
| Mouse-B | 30% | 0.6% (14 stacks) | 18% | 4 of 9 |
| Mouse-B | 50% | 13 slices (1 stack) | 100% | 8 of 9 |

No single cut-off does both jobs. One low enough to catch the whole stripe
lights much of Mouse-B (reported clean), mostly where nothing is flagged: tissue
changes fine detail too (nuclei, fibre bundles, the tissue edge), and a stack
that varies a lot crosses a plain cut-off often. One at 50% (obvious) lights
only flagged slices, but misses 18 of the stripe's 30 flagged ranges, whose
worst slices lose 26–49% (the stripe's median is 46%). The blur score weighs
the loss by how much each stack usually varies, so it flags the stripe and
stays quiet on Mouse-B; the cut-off is there to look at what a plain rule would
add or miss.

## Stripes and directional blur (all six datasets, s2)

- **No light-sheet stripes found.** With the stripe rule on, it flagged 82
  ranges: 30 in Mouse-A, 32 in Mouse-B, and 1–6 in each Mouse-C sample, some as
  major. In the worst slice of each dataset the patch that fired holds a
  straight bright vessel wall or tissue edge along an image axis, not a
  shadow. The rule is therefore off by default (see
  [Detection](detection.md#flagged-ranges-and-their-kinds)).
- **No directional blur.** Fine detail is a little weaker along x than along y
  in every dataset (`patch_an` median 0.62–0.89, most skewed in Mouse-C S3), at
  every depth. That is a property of the instrument, not an acquisition error.

## Seams

`liconn-err seams` on the six mouse datasets at s2 (every 100 slices, stacks
sharing an edge; [Seams between stacks](detection.md#seams-between-stacks)):

| dataset | samples that line up | seam ranges (pairs) | where |
|---|---|---|---|
| Mouse-A | 86% of 1034 | 16 (12) | the top row of stacks (184–189): 1.5–2.2 µm off its own neighbours sideways and 3–4 slices off the row below in depth; and 124/139, 125/140, about 1.9 µm |
| Mouse-B | 72% of 1778 | 54 (34) | the vertical neighbours, above all across rows 272–275 / 286–289 and 328–331 / 342–345: as registered their overlaps match at 0.01–0.04, shifted 1–3 µm or 2–3 slices at 0.61–0.82; at 275/289 the best is at the edge of the 10 µm search |
| Mouse-C S1 | 80% of 309 | 4 (4) | stack 1215 against its neighbours, not within the search |
| Mouse-C S2 | 100% of 339 | 0 | |
| Mouse-C S3 | 69% of 626 | 28 (16) | two column boundaries, about 3 µm and 4 slices |
| Mouse-C S4 | 92% of 682 | 9 (8) | about 2.5 µm and 4 slices, two boundaries |

Calibration, on Mouse-A. Most overlaps line up within 0.7 µm (median; 99th
percentile 2.2 µm per sample). A single sample's best depth wanders: 20% of
samples land 2 or more slices off, both ways, as slices 1 µm apart look alike, yet
the depth profile of the match is sharp (a well-registered pair drops from 0.90 to
0.57 within 3 slices), so a steady offset of a few slices is real. Judged per
sample with 1.5 µm or 2 slices, 80 ranges were flagged; on running medians over 5
samples, with 3 slices and edge-sharing stacks only (corner overlaps are small and
noisy), 16, every one matching at 0.12–0.43 as registered and 0.64–0.94 moved by its
offset. The seam pictures show it: as registered, structures break at the join in
the cut across the seam and show twice from above; lined up, they continue and turn
grey.

Mouse-B's unexplained spacing jumps (stacks 274 and 275) sit on its worst seam, so
both may come from the sample moving while that row was imaged. The fly datasets'
overlaps were not checked this way yet. A first survey of the Fly-A's strips found
most of them not matching, but those strips had no tissue: 102 samples of Fly-A
overlaps with tissue in both stacks (`seams.sample`, at three depths) all lined
up within about 1 µm.

## Trends

`liconn-err trends` on the eight s2 analyses
([Trends](detection.md#trends-what-no-single-slice-shows)):

| dataset | brightness repeats every 2.51 slices | pairs sliding 1.5 µm or more (not flagged as seams) | most | slices no rule flagged |
|---|---|---|---|---|
| Mouse-A | 30 of 30 stacks, 17×, 0.010% | 10 of 48 (3) | 4.3 µm, 170/185 | 0 of 70,306 |
| Mouse-B | 29 of 36, 10×, 0.006% | 32 of 59 (0) | 7.5 µm, 275/289 | 0 of 110,054 |
| Mouse-C S1 | 12 of 12, 53×, 0.019% | 0 of 14 | 0.7 µm | 0 of 23,631 |
| Mouse-C S2 | 14 of 14, 15×, 0.008% | 0 of 17 | 1.0 µm | 0 of 27,722 |
| Mouse-C S3 | 18 of 18, 50×, 0.015% | 16 of 25 (0) | 13.3 µm, 910/948 | 0 of 46,097 |
| Mouse-C S4 | 18 of 18, 32×, 0.011% | 14 of 23 (5) | 5.1 µm, 2918/2959 | 0 of 55,639 |
| Fly-B | 283 of 295, 14×, 0.007% | no `seams.json` | | 45 of 1,157,053 |
| Fly-A | 308 of 322, 28×, 0.018% | 67 of 694 (36) | 4.6 µm, 157/158 | 216 of 1,488,590 |

- **One line, everywhere.** Mean brightness has a line at 0.3981 cycles per
  slice (a period of 2.51 slices) in nearly every stack long enough to judge,
  of every dataset, mouse and fly, acquired from June to August: the
  instrument. It is 0.006 to 0.019% of the brightness, far below anything
  visible. Its cause is not known. Spacing and mid-band correlation have a
  weaker line at twice the period (5.02 slices, about 0.5% of the spacing) in
  a fifth to a half of the stacks, under the share that calls it the
  instrument's; Mouse-C S3 also has the sideways shift repeating every 4.24
  slices in 10 of 18 stacks (0.003 µm).
- **Stacks slide only across rows.** In the six mouse datasets, the 83 pairs of
  stacks that are neighbours along x keep their offset (0.4 µm at most over
  the depth). Of the 103 pairs that are neighbours along y, 72 slide 1.5 µm or
  more: every such pair of Mouse-B (median 4.3 µm), Mouse-C S3 (5.1 µm, up to
  13.3) and S4 (2.7 µm), in straight lines (the samples scatter 0.04 to 0.2 µm
  about them). So what `seams` flags there is not a constant registration
  offset but something moving steadily while the stacks were taken, at a rate
  that differs from row to row. Mouse-B, reported clean, has it in all 32
  vertical pairs. Which of sample and stage moved is not shown by this.
- **Slices no rule flagged.** None in the mouse datasets (333,449 tissue
  slices). Fly-A has a fault no rule covers: 167 single slices
  brighter than both neighbours by 0.3 to 1.1% (the median pixel rises with
  the mean, so the whole slice), in 82 stacks, none darker. A brightness jump
  needs 15% to be flagged. The Fly-A's other 49 and Fly-B's 45 are one-slice
  changes of the whole-slice fine-detail measures (`frc_cutoff`, `mf_ratio`,
  `hf_ratio`) and of the foreground share; no slice stands out in three or
  more measures. Two earlier forms found tissue. Scored against the stack's
  normal, thousands of slices per dataset stood out where a bright cell
  passes through (2% brighter over 20 slices). Scored against the mean of the
  two neighbours with the stack's typical difference alone, Fly-B stack 308
  gave 21 slices odd in three measures over slices 515 to 594: a very bright
  object whose outline changes from slice to slice. Hence above or below both
  neighbours, and the typical difference around the slice.
- **A steady sideways shift is not drift.** Every stack's median
  slice-to-slice shift is 0.04 to 0.18 µm in one direction (Mouse-A: from 0.04
  at one end of each row to 0.18 at the other). Summed over a stack that would
  be hundreds of µm, and stacks 124 and 125 would part by 190 µm; their
  overlap offset stays within 0.1 µm. So the shift between slices follows
  something slanted in the image (the tissue's grain or the imaging), not the
  sample moving, and a running sum of it cannot measure drift. The overlap
  offsets can.

## False positives fixed so far

| artefact | fix |
|---|---|
| Blur "stripe" where the stack leaves the tissue (the surface is smeared axially) | ignore slices within `edge_margin` of no-tissue slices |
| Relative tissue-coverage rule masked the stripe itself (blur lowers contrast and `fg_frac`) | use only an absolute `fg_frac` floor |
| Tiny `ncc1_mid` dips flagged as discontinuities (the series is very stable) | also require ≥ 1.8× baseline decorrelation |
| Jitter "detected" inside blurred slices (phase correlation locks onto noise) | suppress jitter where blur explains the change |
| Graded stripe labelled `regional` | multi-stack scope for connected groups of ≥ 3 stacks |
| Large vessels crossing neighbouring stacks read as multi-stack blur | blur score uses patch-wise metrics (`patch_hf`, `patch_mf`, `patch_dcts`) |
| Empty slices beyond the tissue pulled the baselines near the surfaces (Mouse-B: 28 → 15 blur flagged ranges; Mouse-A: all four at the bottom) | rolling medians over tissue slices only |
| The first and last ~15 slices could not stand out (end padding repeated the end slice into its own baseline) | mirror padding for the 31-slice baselines |
| Empty patches counted as tissue once a slice was more than half empty (the median patch was background), reading as blur or as fine detail many times normal (Mouse-C S1: "9521% of normal") | a per-stack tissue floor on patch means (`qc.tissue_mask`) |
| A stack of empty background had no brightness split, and its fallback floor sat below that background: every patch counted as tissue, and its noise read as fine detail and blur (fly data: patches 200–214, its own floor 127) | a dataset-wide minimum floor, 0.75× the median of the stacks' own floors (`qc.dataset_floor`): 271 there; under every stack's own floor in Mouse-A (240) and Mouse-B (211) |
| Noise counted as tissue where the empty background reaches the tissue floor (Fly-B: background 207–222, floor 213; 29% of its "tissue" patches had the spectrum of empty background), reading as fine detail, blur and its sharper side | tissue patches need structure as well as brightness: fine/coarse ratio under 2 (`analyzer.TISSUE_MAX_HF`; noise 5–30, tissue 0.02–1) |
| Slices with one or two tissue patches were scored (5% of 40 patches), so a slice's measures were what those patches held: aligned fibres read as directional blur (Fly-B stack 391, Fly-A stack 317) | slices need 10% of their patches tissue (`min_tissue_cov`, 4 of 40) |
| One-sided sharpness counted empty patches once a slice was more than half empty (a fly stack's empty third 133× "sharper" than its tissue third) | tissue patches only (`qc.field_gradient` uses `qc.tissue_mask`) |
| In sparse tissue the slice's shift followed one bright object while the tissue stayed (Fly-B stack 308, slices 515–613: shifts of 3–15 px, with 12 to 16 of its 13–17 tissue patches not moving). The patches too far off to measure were left out, so the one left, on the object, said the whole image moved: a 9.3 µm sideways shift, "an imaging error" | patches too far off to measure count as not moving with the slice (`moving_frac`), and a sideways shift needs at most half the tissue patches not moving with it (`jitter_max_moving`); a range's worst slice is one of its flagged slices. Fly-B: stack 308's 9.3 and 3 µm shifts gone (left: shifts of 0.4–1.2 µm that its tissue followed), the Fly-A one range fewer, the mouse datasets unchanged |
| Slices of mostly noise or empty space inside an otherwise good stack were measured like any other: 29 of the 36 flagged Fly-B shifts were under 0.45 µm and 22 sat in slices with under 20% of their pixels foreground, and in the report's pictures most of its flagged shifts, sudden changes and spacing jumps were camera noise, a dark corner or one bright edge | the checks between a slice and the one before it (shift, mid-band correlation, spacing, local changes) need both slices to have at least half their patches tissue (`min_usable_cov`, 20 of 40), as does the x/y balance of fine detail for its own slice; such slices stay out of those baselines. Re-detected from the saved metrics: Fly-B shifts 36 → 4, sudden changes 103 → 57, spacing jumps 278 → 122, local motion 8 → 4, blur along one axis 51 → 1; Fly-A's 7 → 3, 58 → 9, 220 → 63, 46 → 28, 61 → 23; Mouse-A, Mouse-B and Mouse-C S1–S4 unchanged. Not a cure: what is left in Fly-B includes a 0.96 µm shift (stack 176, slice 1060) whose images do not show it |
| Blur pictures and the edge check compared with the nearest unflagged slice, which could be soft too (a fly stack's had fine detail 0.015) or other tissue (a fibre tract against a layer of cell bodies) | a like-for-like comparison slice: normal sharpness and the same kind of tissue (`preview.matched_reference`) |
| Every blur flagged range near where the tissue ends called "partly empty slices", including Mouse-B's real loss of detail in full slices | the surface label needs a partly empty worst slice (`coverage_rel` < 0.9) |
| Stacks with no tissue at a depth counted against "sample-wide" | count only stacks with tissue at that depth |
| Problems measured where the tissue ends or in deep haze ranked among the worst: 32 of the 47 major problems of the two fly datasets had a worst flagged range on a slice under 50% tissue or with structure in under 25% of it (Fly-A's P1: 20% tissue, structure in 7.5%); none of the 14 major problems of the six mouse datasets | such a problem is not rated: "can't judge", too little to judge (`attribution.thin`); bad slices and seams are exempt. Fly majors 47 → 15, the mouse datasets unchanged in every tier |

## Known problems (not yet fixed)

- **Less fine detail is not always blur.** Tissue with larger, smoother structures measures the same as soft focus
  (Fly-A stack 388, slices 3349-3432: fine detail 46% of usual, all eight neighbours the same on the same tissue,
  the speckle at full resolution as crisp as on the comparison slice). The problem is shown as "less fine detail"
  for that reason. What was tried (2026-12-01):
    - Blurring clean Mouse-B slices by a known amount, at the analysis level (0.63 µm pixels): blur does take more of
      the fine band (4.2-1.8 µm) than of the mid band (12.6-4.2 µm). Left after a 0.3 µm Gaussian: fine 74%, mid
      95%; 0.5 µm: 35%, 84%; 0.75 µm: 12%, 69%; 1.0 µm: 3%, 55%. A change of tissue alone (226 slice pairs of
      Mouse-B stack 272) keeps fine left over mid left within 0.90-1.11 (10th to 90th percentile) and never takes
      fine below 60%.
    - On the 1,233 flagged ranges of the eight analyses that ratio does not separate the cause check's classes
      (median 0.98 imaging error, 0.99 neighbours have it too, 0.96 not an error). That does not rule it out: those
      classes are not ground truth, and under a strong blur the fine band is mostly noise, which blur does not
      remove, so the ratio goes back up (Mouse-B stack 359, blurrier than its neighbour on the same tissue: 1.04).
      The ratio can tell a mild or moderate blur; a strong loss is its own evidence.
    - Removing the noise at full resolution did not work on an 80 µm crop: the fine band is only 1.1-2.6 times the
      noise there, and tissue alone moves the corrected ratio between 0.66 and 1.50.
  Built from that (2026-12-02): each problem of less fine detail shows fine left over mid left at its worst range,
  and an optional slider hides those whose figure is not low enough (a problem with under 25% of its fine detail
  left stays). It changes no rating. On the eight analyses the problems rated major have a median of 0.73 (19
  problems), the others 0.93 (345). Not done: thresholds set from cases judged by eye. By eye at full resolution
  (Fly-A, one reader, with the report's figure): stacks 331 slice 6075 and 386 slice 6049 look blurred (0.57,
  0.81; both have under 25% of their fine detail left), stack 388 slice 3398 looks like other tissue (1.16), stacks
  301 slice 1669 and 303 slice 1622 are unclear (0.73, 0.72).

- Partly empty slices at a tilted surface are labelled and listed last, but
  not masked. `tissue_cov` could mask them, but that would also hide real loss
  of detail at the edge of the tissue.
- The analyzer's own patch metrics (in the CSVs) still use the slice-relative
  tissue test, with the structure test. `report` recomputes them over the
  stack's tissue patches.
- A bright, smooth glow without tissue (Fly-A's last slices, with dark
  debris drifting through it) counts as tissue: it is bright, and a smooth
  ramp has little fine detail, like tissue. Its debris read as local motion.
  Telling it from heavily blurred tissue needs each patch's contrast, which the
  patch grids do not keep ([Roadmap](roadmap.md)).
- In sparse tissue one bright object dominates the whole-slice measures (Fly-B
  stack 308, slices 510–615: a spacing jump of 11.9× where a bright blob
  appears). Sideways shifts are checked against the tissue patches, but
  spacing and sudden changes are not. There the patches were compared
  misaligned (lined up after the slice's shift, which was not theirs), so every
  one stops matching; the cause check marks such a spacing jump `misaligned`
  and calls it inconclusive ([Roadmap](roadmap.md)).
- A stack with very bright tissue can put its tissue floor between dim and
  bright tissue (Fly-B: floors 1.3× the background), so dim tissue is not
  counted. A floor 1.1× the background (each stack's noise-only patches)
  counted it, but added 4 blur ranges to Mouse-B from dim, smooth patches at the
  tissue's edge, so it was left out. Slices left with few tissue patches are
  not scored (`min_tissue_cov`).
- `tile_blur` stack outliers do not use the connected-cluster scope rules, and
  they do not control for tissue composition.
- Attribution counts any overlap with a flagged range's whole span. A flagged
  range spanning many slices in one stack can therefore absorb unrelated short
  ones in its neighbours and be labelled sample-wide.
