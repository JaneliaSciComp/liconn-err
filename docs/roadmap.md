# Roadmap

- **Detection during acquisition.** Judge each slice as it arrives, so the
  operator can refocus or re-image while still on that stack. The analyzer
  already works one slice at a time with a short history. At about 7.4
  slices per second, about two cores keep up with the microscope at level 2.
  What has to change, from replays of saved metrics in acquisition order:
    - **Trailing baselines** instead of centred ones. They flag the Mouse-A
      stripe 0–22 slices after it starts; the centred detector, run live,
      could not flag it for 122–138 slices.
    - **A reference from the neighbouring stacks** at the same depth, not only
      the stack's own past. A stack that starts badly makes a bad baseline. In
      a Fly-A stack whose first slices are noisy tissue edge (fine detail
      about 40× real tissue's), a trailing rule kept them as its normal and
      flagged 96% of the stack.
    - **Tissue from the slice alone.** The tissue floor uses the whole stack
      and the whole dataset ([Tissue patches](metrics.md#tissue-patches)); live,
      it has to come from the slices so far, or from the neighbours. The
      structure test (tissue or noise alone) is per patch already. A stack's
      background, the mean of its noise-only patches, is a camera offset
      (176–234 in these datasets) steady to a few percent, so the first slices
      give it. A floor relative to it would also count dim tissue, but needs a
      way to leave out the dim, smooth patches at the tissue's edge, which
      read as blur in Mouse-B.
    - **Seams live.** Stage positions can stand in for the registration: as
      a stack is acquired, compare its overlap with the neighbour already
      taken at the same depth (`seams.sample`), which catches the sample moving
      or drifting in depth between stacks.
    - A fine-detail rule run live (start under 50% of the trailing normal,
      continue under 70%) caught 11 of Mouse-A's 31 long blur flagged ranges,
      a median 47 slices after they started, and flagged 1.1% of Mouse-B's tissue
      slices.
- **Patch contrast.** Keep each patch's coarse contrast (its low-band power over
  its mean squared) in the patch grids, so that a bright, smooth glow without
  tissue (Fly-A's last slices) can be told from tissue, blurred or not.
  This needs a re-analysis.
- **Spacing from the tissue.** The spacing and sudden-change measures, and the
  shift the patches are lined up after, are taken on the whole slice, so in
  sparse tissue one bright object decides them (Fly-B stack 308: a spacing
  jump of 11.9× where it appears). Sideways shifts are checked against the
  tissue patches, and such spacing jumps are left inconclusive; a spacing
  estimate per tissue patch (each patch's correlation at two lags) would stop
  flagging them. This needs a re-analysis.
- **Noise-corrected correlations.** Divide adjacent-slice band correlations by
  each slice's own SNR factor (from the one-image FRC), so that a dim slice
  doesn't look like a spacing jump or a sudden change between slices.
- **Full-resolution spot checks.** Re-analyze flagged slices at level 0. There
  the one-image FRC separates the Mouse-A stripe (1.05 µm against 0.83 µm in
  clean slices), which it cannot at level 2
  ([Metrics](metrics.md#whole-slice-vs-patch-sharpness)).
- **Absolute blur reference.** A sample-wide stripe is only detectable against
  the stack's own long baseline. A per-tissue reference from known-clean
  datasets would also catch stripes thicker than half the long window. The
  full-resolution FRC gives each slice a resolution in µm with no baseline,
  though dim slices read as worse.
- **Known-problem labels.** Collect annotated autofocus failures (older samples,
  e.g. Mouse-C) to calibrate thresholds and the attribution table.
- **Calibrated "how bad".** The cut-offs behind major, minor and faint (visible
  up close, obvious, `MAJOR_SLICES`) are judgement calls. Degrading real slices by known amounts
  (defocus, shift) and having the microscope team rate a set of problems would
  tie them to what is worth re-imaging.
- **Finer or multiscale error volumes.** Overlapping patches, or a raw-data
  op in chunkmirage, for maps finer than one patch; a downsampled level for
  datasets with thousands of stacks.
