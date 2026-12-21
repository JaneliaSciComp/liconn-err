# Per-slice metrics

Every stack is analyzed one z-slice at a time. Each slice is mean-subtracted,
apodized with a Tukey window, and Fourier transformed once. Almost every metric
comes from that one spectrum, binned into concentric **rings** of spatial
frequency (cycles per pixel at the analyzed pyramid level). "Adjacent-slice"
metrics compare slice *z* with slice *z−k*, after the lateral shift between
them has been compensated.

**Everything is set in physical units** (`AnalyzerConfig`): frequency bands in
cycles per µm (`bands_um`), the patch side in µm (`patch_um`, 80 µm), and the
shift-search, DCT-entropy, direction and slope frequency limits. Each stack
turns them into pixels for its own pixel size (`AnalyzerConfig.resolved`;
`REFERENCE_PIXEL_UM` 0.628), so every pyramid level measures the same detail.
The defaults are what were tuned in pixels at level 2 of the 0.157 µm
stacks, so level 2 computes exactly what it did. At level 1 (0.314 µm)
the patches are 256 px, and at level 0 they are 512 px. A band past a level's
Nyquist limit (level 3 and coarser for `high`) is cut off there. The detection
thresholds on sizes are in µm as well (sideways shifts, local motion), and the
cause check's edge crops and overlap strips too.

| band | cycles/µm | periods | cycles/px at level 2 |
|---|---|---|---|
| `low` | 0.016–0.080 | 12.6–63 µm (cell bodies) | 0.01–0.05 |
| `mid` | 0.080–0.239 | 4.2–12.6 µm | 0.05–0.15 |
| `high` | 0.239–0.557 | 1.8–4.2 µm | 0.15–0.35 |

## Why correlation alone is not enough

Two blurry slices look alike. Blur removes fine detail, so what's left is
smooth, low-frequency content, and that correlates strongly between neighbours.
Plain Pearson correlation between adjacent slices (`ncc1_all`) therefore goes
**up** inside a blurry stripe. On Mouse-A stack 124 it rises from about 0.93 to
0.98.

The fix is to correlate **per frequency band**, i.e. Fourier Ring Correlation
(FRC) between neighbouring slices. In sharp data, fine structure persists from
one slice to the next, so the `mid`/`high` band correlations stay high. In
blurry data those bands contain only noise, which is independent between
slices, so their correlation falls. The detector never reads high correlation
as "good". It reads the band correlations together with the sharpness metrics.

## Whole-slice vs. patch sharpness

Whole-slice power ratios (`hf_ratio`, `mf_ratio`, `dcts`) respond strongly to
blur, but also to large objects. A blood vessel passing through the field adds
a lot of low-frequency power, and because it crosses neighbouring stacks at the
same depth it mimics a stripe. The detector therefore scores blur with the
**patch** metrics. Each slice is cut into 80 µm patches (128 px at level 2); within each patch,
fine-scale power is compared with the patch's own coarse-scale power, and the
median over tissue patches is kept. On real slices (affected ÷ reference
depth):

| metric | Mouse-A blurry stripe | Mouse-B vessel (sharp) |
|---|---|---|
| `hf_ratio` (whole slice) | 0.06–0.12 | 0.32–0.35 |
| `patch_hf` | 0.29–0.35 | 0.96–1.00 |
| `patch_mf` | 0.32–0.48 | 0.94–0.95 |
| `patch_dcts` | 0.69–0.77 | 0.96–0.97 |

**The one-image FRC does not see this blur at level 2,** so it is reported
but not scored. It splits a slice into two half-images (the even and the odd
pixels along both axes) and finds the frequency where their correlation falls
to 1/7: where detail sinks into noise. These images are bright enough that
the stripe's weakened fine detail stays above the noise down to the finest
scale level 2 holds. In Mouse-A stack 124 the cutoff sits at that limit
(2.55 µm periods) in clean and blurry slices alike, and at level 1 it is
1.28 µm against 1.32. Only at full resolution does it separate them: 0.83 µm
in clean slices, 1.05 µm in the stripe (19 and 5 slices sampled). The
patch measures see the stripe at level 2 (the table above).

Until this was fixed, the two half-images were moved half a pixel diagonally
apart instead of onto each other. The FRC then measured that misalignment:
`frc_cutoff` read about 0.12 cycles/px in every slice of every dataset, blurry
or not. Metrics computed before the fix keep those values until re-analyzed
with `--overwrite`; nothing in detection or the report reads them.

The per-patch values behind these medians are also saved, for every patch of
every slice, in `metrics/tile_<id>_patches.npz` (`hf`, `mf`, `dcts`, `mean`,
each shaped slices × patch rows × patch columns). The
[error overlays](data.md#live-error-overlays) are built from them.

## Metric columns

| column | definition | flags |
|---|---|---|
| `z` | slice index at the analysis level | |
| `mean` | mean intensity | illumination/laser changes, bleaching |
| `std` | intensity standard deviation | empty / blank slices (`0`) |
| `p01`, `p50`, `p99` | 1st/50th/99th intensity percentiles (2× subsampled) | dynamic range, background drift |
| `sat_frac` | fraction of pixels at the saturation value (dtype max unless configured) | detector saturation |
| `zero_frac` | fraction of pixels equal to 0 | blank slices |
| `fg_frac` | fraction of pixels above a per-stack Otsu threshold | out-of-tissue slices (excluded from detection) |
| `hf_ratio` | power in `high` ÷ power in `low` (radially averaged power spectrum) | blur |
| `mf_ratio` | power in `mid` ÷ power in `low` | blur |
| `spectral_slope` | slope of log power vs log frequency over 0.032–0.48 cycles/µm (0.02–0.3 cycles/px at level 2) | blur (steeper = blurrier), noise (flatter) |
| `dcts` | normalized DCT Shannon entropy (Royer et al. 2016, used for light-sheet autofocus) | blur |
| `frc_cutoff` | one-image FRC resolution: frequency where the FRC between the (even,even) and (odd,odd) pixel sub-lattices drops below 1/7, in cycles/px; at most about 0.25, the sub-lattices' limit | blur or loss of SNR (at full resolution; see above) |
| `frc_mid` | mean one-image FRC over the `mid` band | SNR at mid frequencies |
| `patch_hf` | median over tissue patches (`patch_um` 80 µm) of `high` ÷ `low` band power within the patch | **blur (primary)**: robust to large objects |
| `patch_mf` | same, `mid` ÷ `low` | **blur (primary)** |
| `patch_dcts` | median DCTS over tissue patches | **blur (primary)** |
| `patch_frac` | fraction of patches used (patches darker than 0.6× the median patch mean, e.g. vessel lumen or empty space, are skipped) | coverage of the patch metrics |
| `patch_sx`, `patch_sy` | per tissue patch, power on the spectrum's axis line (structure elongated along image x, resp. y) over the mean power at the same radii (0.032–0.56 cycles/µm, median over rings); the slice's 90th percentile over tissue patches | **stripes and shadows** along the light sheet (about 1 for tissue) |
| `patch_an` | per tissue patch, fine-detail power within 30° of the x frequency axis over that within 30° of the y axis; median over tissue patches | **directional blur** (motion, astigmatism): ordinary blur lowers both alike |
| `shift_y`, `shift_x` | lateral shift (px) of this slice relative to the previous one, by phase correlation (frequencies ≤ 0.48 cycles/µm, sub-pixel parabolic peak); the detector turns it into µm | sideways shifts (jitter), drift |
| `pc_peak` | normalized phase-correlation peak height (0–1) | reliability of the shift; low when slices are blurry or unrelated |
| `ncc{k}_all` | correlation with slice *z−k* over all frequencies (≈ Pearson), after shift compensation | see note above: high when blurry |
| `ncc{k}_low`, `ncc{k}_mid`, `ncc{k}_high` | band-limited correlation (coarse FRC) with slice *z−k* | sudden changes between slices, skipped slices, blur (high band) |
| `ncc{k}_<band>` for custom bands | same, for any extra band in `AnalyzerConfig.bands` | |
| `dz_um` | estimated spacing (µm) between this slice and the previous one (see below) | spacing jumps (z-step errors), stuck/skipped steps, stack-to-stack thickness differences |

`k` runs from 1 to `AnalyzerConfig.max_lag` (default 2).

Each patch is also compared with the same patch of the previous slice
(`analyzer.patch_pairs`, saved in the patch grids as `nc`, `ly`, `lx`). `ly`
and `lx` are its own shift beyond the whole slice's, by phase correlation. `nc`
is its mid-band correlation after undoing both shifts, so a region that only
moved still matches. Each patch counts on its own, so a bright or flat region
cannot outweigh the rest as it does in the whole-slice correlation. `report`
turns these into per-slice columns (`qc.local_summaries`):

- `local_dec_patches`, `local_motion_patches` (with the group's patch row and
  column), which flag `local_discontinuity` and `local_motion`;
- `dec_field_frac`, the share of tissue patches decorrelating 1.5× their own
  baseline. A stage step lowers the correlation everywhere;
- `moving_frac`, the share that did not move with the slice: shifted 1.26 µm or more (2 px at
  level 2) beyond the slice's shift, or too far to measure (beyond 8 px, where the patch's own
  shift is not kept). About 0 when the stage moved the whole field; most of the tissue when the
  slice's shift followed something else, such as one bright object in sparse tissue. A sideways
  shift is flagged only where it is at most `jitter_max_moving` (0.5).

The stripe measures are taken per patch, inside tissue, because a straight
tissue edge across a slice concentrates power on the same axis line. On the
reference data, slices give `patch_sx` 1.0–1.5 and `patch_sy` 0.7–1.0, and
single patches of aligned fibres reach 3–4. `patch_an` is 0.5–0.9 everywhere:
fine detail is a little weaker along x in every dataset.

### Tissue patches

`report` recomputes the patch metrics from the saved patch grids, over
each stack's **tissue patches** (`qc.patch_summaries`). A patch is tissue when
it has structure, and its mean is at least the stack's **tissue floor** as well
as 0.6× its slice's median (`qc.tissue_mask`).

**Structure, not noise alone.** A tissue patch's fine/coarse ratio (`hf`, the
patch's high over its low band) is under 2 (`analyzer.TISSUE_MAX_HF`). Noise
spreads its power over every frequency, so a patch of noise alone has a ratio
of 5–30 however bright it is. Tissue puts its power at coarse scales: 99% of
the tissue patches of the mouse datasets and Fly-A are at 1 or less, and
blur lowers the ratio further, so the test does not move with blur. Brightness alone let noise
through where the empty background reaches the tissue floor: in Fly-B the
background is 207–222 and the floor 213, and 29% of its "tissue" patches had
the spectrum of its empty background. In the other datasets at most 0.02% of
tissue patches reach 2. The test is per patch, so the streaming pass applies
it too (`analyzer.tissue_patches`). A stack's own floor (`qc.tissue_floor`) is the Otsu
split of the logs of every patch mean in the stack, when that split separates
empty space from tissue (the two groups at least 1.5× apart); in a stack that
is tissue throughout it is 0.6× the median patch mean. A patch's mean is the
same whether the patch is blurry or sharp, so unlike `fg_frac` the floor does
not move with blur. The slice-relative test alone, all a streaming pass can
apply, keeps empty patches once a slice is more than half empty, at a tilted
tissue surface. The noise in them then reads as blur, or as fine detail many
times above normal.

**The floor has a dataset-wide minimum.** A stack's floor is at least 0.75×
(`qc.DATASET_FLOOR_FRAC`) the median of all stacks' own floors
(`qc.dataset_floor`, `qc.tile_floor`). A stack of empty background has no
brightness split, and its fallback floor (a share of its own median) sits
below that background. Every patch then counted as tissue, and its noise read
as fine detail and blur. In the fly data such a stack's patches are all
200–214 and its own floor is 127; the dataset's median floor is 361, so its
minimum is 271. On the mouse references the minimum (240 in Mouse-A, 211 in
Mouse-B) is under every stack's own floor, so nothing changes there. The same
floor applies wherever the patch metrics are recomputed: the per-slice columns
(`qc.tile_metrics`, `qc.patch_summaries`), the local-blur volume
(`qc.patch_blur_scores`) and the one-sided measure (`qc.field_gradient`; see
[One-sided blur](detection.md#one-sided-blur-across-the-field)).

The same pass adds `tissue_cov`, the share of a slice's patches with structure
at or above the floor: how much of the slice is tissue. Slices under
`min_tissue_cov` (10%: 4 of a slice's 40 patches of 80 µm) are out of tissue,
like those under the `fg_frac` floor. On one or two patches the patch measures
are what those patches hold, not how the slice was imaged: two patches of
aligned fibres read as directional blur.
It also adds `feature_cov`, the share of the patches with features: those whose mid band
(detail 4 to 13 µm across) holds at least `analyzer.FEATURE_MIN_FS` (10) times the power per frequency bin
of the highest sizes, where only noise is (`fs`, a patch measure), after a quadratic surface
(brightness trends and glows) is fitted out of the patch. Smooth haze, such as Fly-A's
deep slices and the glow around the tissue, is bright and not noise, so it counts in
`tissue_cov`, but it keeps 0-5 (the slopes of its edges up to 10, their sharpest corners more); blurred cells keep 10 and up, the very softest 5-10, and sharp tissue has 50 and above
(random slices of four datasets: 5th percentile 51-85). The two earlier tries failed: the
mid/coarse power ratio (`mf`) called a patch with one bright blob smooth, and the mid band's
contrast over the brightness called bright cell bodies smooth. Analyses made before `fs` was
saved still use `mf` until they are re-run (`analyze --overwrite`). The noise band starts where the high band
ends, and no higher than 0.4 cycles/px (`analyzer.NOISE_BAND_FROM`), so that coarse pixels (from about 0.72 µm)
still have one; where no mid band is left below it (pixels of about 5 µm and up) `fs` is empty and `mf` is used. Detection does not use it
(strong blur lowers `fs` too, so gating the blur check on it would hide the blur); each flagged
range records it (``detail.features``, as ``detail.tissue``) and the report's "structure in at least … of the slice"
slider filters by it.
Measures between a slice and the one before it (shift, correlation, spacing,
local changes) need at least `min_usable_cov` (50%: 20 patches) of both slices,
and the x/y balance of fine detail of its own slice
([Detection](detection.md#flagged-ranges-and-their-kinds)).

## z-step ("thickness") estimate

Expanded tissue has, statistically, the same structure in every direction.
Under that assumption, the correlation between two slices a distance *d* apart
equals the lateral autocorrelation of one slice at a lateral distance *d*.
`dz_um` measures the full-band decorrelation `−ln(ncc1_all)` between adjacent
slices. It then finds the lateral distance at which the slices' own
autocorrelation decays by the same amount. That autocorrelation is the Hankel
transform of the ring power spectrum.

- The estimate recovers the true spacing in synthetic isotropic volumes (1, 2
  and 3 voxel steps within about 2% at high SNR; about 10–20% at low SNR).
- **Band-limited correlations must not be used for this.** Filtering in the
  lateral plane breaks the isotropy equivalence, and the low band
  overestimated spacing by 2.5× in tests.
- On real data the estimate is biased low. The light-sheet's axial blur makes
  adjacent slices look closer than they are (Mouse-A: about 0.55 µm against the
  1.0 µm nominal step). It is still useful **relatively**: along z within a
  stack (step errors) and across stacks (`tile_z_step`).
- Blur also changes it, so a z-step is not flagged on slices where blur or an
  intensity change already explains it.
