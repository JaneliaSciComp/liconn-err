# liconn-err

Automatically find problem slices in LICONN (expansion light-microscopy)
image stacks, and say what is probably behind them, so they can be fixed before
stitching.

It reads a BigStitcher `dataset.xml` (OME-Zarr or N5; one stack per xy
position, imaged through all its depths). For every stack it
computes [per-slice metrics](metrics.md): sharpness, frequency-band
correlation between adjacent slices, lateral shifts, a z-step estimate, and
intensity statistics. It then [flags](detection.md) the slices that are
unusual for their stack, groups the flagged ranges into problems, and checks
the cause of the worst ones. The results are:

- `report.html`: the problems found (one row per problem: the flagged ranges
  that belong together), a map of the stacks, stacks × depth heatmaps of each
  score, a table of every flagged range, and an embedded Neuroglancer viewer.
  Click any problem, stack, cell or flagged range to view it there.
- `summary.md` and `events.json`: every flagged range with how far it spreads,
  its usual causes, its cause when checked, and
  [Neuroglancer / Fileglancer links](data.md#viewing-results).
- `liconn-err serve`: the scores as world-placed volumes, computed on the fly,
  to scroll through or view in 3D over the raw stacks
  ([Live error overlays](data.md#live-error-overlays)).

![A report: stack map, filters and the first problem](img/demo-report.png)

This is the report of a [simulated dataset](demo/simulated/report/report.html) with five known errors
(`liconn-err demo`).

## What it looks for

| problem | how it shows up |
|---|---|
| Blur (blurry stripe, autofocus failure) | patch-wise fine/coarse power ratios and DCTS (an image-entropy focus measure) drop (robust to vessels); broadband correlation *rises* while high-band correlation falls |
| Sideways shifts (jitter, vibration) | lateral shift between adjacent slices (phase correlation) |
| Sudden changes between slices, skipped slices | loss of shift-compensated mid-band correlation |
| Spacing jumps (z-step / thickness errors) | spacing estimated from axial vs lateral decorrelation |
| Brightness jumps, saturation, blank or repeated slices | intensity statistics, zero/saturated fractions, identical noise |

See [Getting started](getting-started.md) to run it, and
[Validation](validation.md) for results on the reference datasets.
