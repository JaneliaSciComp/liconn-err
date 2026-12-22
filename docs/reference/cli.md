# CLI

## `liconn-err analyze`

```
liconn-err analyze XML (--out DIR | --root ROOT) [--level 2] [--tiles 1,2] [--z-start N] [--z-stop N]
                       [--crop y0:y1,x0:x1] [--workers 4] [--threads N] [--overwrite] [--no-report]
```

Computes per-slice metrics for each stack, writing `DIR/metrics/tile_<id>.csv`,
then runs `report` (unless `--no-report` is given). Stacks with existing metrics
are skipped unless `--overwrite` is given. `--z-start`, `--z-stop` and `--crop`
are in voxels at `--level`. `--tiles` takes stack (setup) ids. A `--level` the stacks do not
have is refused with the levels they do have.

Without `--out`, the output goes under a shared root (`--root`,
`$LICONN_ERR_ROOT`, or `root` in the
[config file](../data.md#local-configuration)), named after the dataset's experiment and variant
directories and the level:
`/path/to/<experiment>/intensity_correct/dataset.xml`
at level 2 goes to `ROOT/<experiment>/intensity_correct/s2`. An XML not
named `dataset.xml` adds its name (`.../basic_correct/dataset.split/s2`), so
runs at different levels or of different variants never share a directory.

`--workers` stacks run in parallel, each with `--threads` FFT threads. By
default the available cores are shared out between the workers. Inside an
LSF job that is the job's allocation (`LSB_DJOB_NUMPROC`), not the whole node;
on other schedulers give `--workers` and `--threads` yourself.

## `liconn-err demo`

```
liconn-err demo DIR [--workers 3]
```

Writes a small simulated dataset (three overlapping stacks of 400 slices of
tissue-like images, about 600 MB, in `DIR/data`) with known errors put in,
analyzes it into `DIR/report` and checks its seams: a blurry stripe in every
stack, blur in one stack, one slice shifted sideways, one slice replaced by an
unrelated image, and one stack registered 3.8 µm off (`liconn_err.demo.ERRORS`).
It takes about five minutes and needs no data or config file. Open `DIR/report/report.html` and compare what it found with what was
put in. The viewer is empty there, since nothing serves the simulated stacks.

## `liconn-err report`

```
liconn-err report DIR [--no-volumes] [--no-pictures] [--no-evidence]
```

Re-runs detection, attribution and reporting from saved metrics. Writes
`events.json`, `summary.md`, `report.html` and `scores/`. It also writes the
error volumes to `volumes/<volume>.ome.zarr` (about 8 MB for Mouse-A and
12 MB for Mouse-B; scoring every stack adds about 15–30 s), and the flagged-range
volume `volumes/flagged.ome.zarr` with its labels. When a Fileglancer
data link covers `DIR`, `report.html` shows them as overlays and as readouts
under the mouse, with no server running
([Error volumes on disk](../data.md#error-volumes-on-disk)).
`--no-volumes` skips them. It also writes pictures under `thumbs/`: one per
one-sided blur problem (two slice reads each; see
[One-sided blur](../detection.md#one-sided-blur-across-the-field)) and one per
flagged range, up to 400, every problem's worst first; `--no-pictures` skips
them. It runs the cause check on every problem's worst flagged range, worst
problem first, then up to 3 per problem across several stacks, up to 300 per
report plus every bad slice up to 200. It reads the stack overlaps, the
sharpest edges and, for a mismatched slice, the slice flipped
([Cause check](../detection.md#cause-check-imaging-error-sample-or-tissue)):
cached in `evidence.json`, so later reports are faster.
`--no-evidence` skips it. At the end it prints "N flagged ranges, K stack
outliers" and the files it wrote. When `DIR` is under the output root
(`$LICONN_ERR_ROOT`, which `analyze --root` sets, or `root` in the config
file) it rewrites the root's index, and says so; otherwise it says why no
index was written.

In all, `report` takes 1 to 5 minutes for a dataset of 30 stacks, and 40 to
60 minutes for one of 400 to 550 stacks (about 90 the first time, before the
cause check is cached).

## `liconn-err seams`

```
liconn-err seams DIR [--every 100] [--workers 4] [--threads N] [--overwrite] [--no-report] [--xml OTHER.xml]
```

Checks that neighbouring stacks line up where they overlap
([Seams between stacks](../detection.md#seams-between-stacks)). For each pair of
overlapping stacks, every `--every` slices of their shared depth, it compares one
stack's overlap strip with the other's view of the same place through the
registration, over sideways and depth offsets, and writes `DIR/seams.json`. Then
it rewrites the report (unless `--no-report`), whose flagged ranges then include
seams and whose header says how well the overlaps line up. Pairs already in
`seams.json` with the same settings are kept, so an interrupted run resumes;
`--overwrite` samples them again. `--workers` pairs run in parallel, each with
`--threads` FFT threads. It reads strips of the images: about 5–10 minutes for a
30-stack dataset with four workers; for datasets of hundreds of stacks, run
it on the cluster.

`--xml OTHER.xml` checks another registration of the same images, such as the
dataset's `dataset.split.xml`, to see whether it lines up better. It writes
`DIR/seams.<xml name>.json` and prints the share of usable overlap samples
that line up for both XMLs, counted as the report counts them (it needs the
scores a report saved). In a split dataset the blocks cut from different
stacks are compared; blocks of one stack share its images. With `--adopt` the
report takes its seams from that XML from then on: the seam problems, their
pictures and the header's figure, which then names the XML. The viewer still
places the stacks as the analyzed XML does, and everything measured inside a
stack is unchanged.

## `liconn-err trends`

```
liconn-err trends DIR [--json PATH]
```

Looks for what no single slice shows
([Trends](../detection.md#trends-what-no-single-slice-shows)): a measure that
repeats every few slices in most stacks, pairs of stacks that slide past each
other with depth (needs `seams.json`), and slices unlike both their neighbours
that no rule flagged. It reads the saved metrics and `events.json` (run
`report` first), prints a line for each, and writes `DIR/trends.json`
(`--json` to write it elsewhere). The report does not show it yet. About 10
seconds for a 30-stack mouse dataset.

## `liconn-err index`

```
liconn-err index [ROOT]
```

Writes `ROOT/index.html` (default `ROOT`: `$LICONN_ERR_ROOT`, or `root` in the
[config file](../data.md#local-configuration)), and beside it
`ROOT/how-it-works.html`, every check explained from one line to its math
([Getting started](../getting-started.md)). The page lists every analysis
under `ROOT`, meaning every directory with a `run.json` and an `events.json`.
An analysis that cannot be read, such as one whose report another job is
rewriting, is left out and named at the foot of the page and in the command's
output; the others are still listed.
One card per analysis, newest first: the dataset's date, level and variant,
the stacks covered out of the dataset's stacks (and any z range or crop), and a
table of its worst-looking problems (up to four) with the columns **what**
(kind and measurement), **where** (stacks and depth; hover for how far it
spreads), **how bad** (major, minor or faint, or can't judge, and why), **cause** (hover for
the numbers) and **picture** (its worst flagged range, or why there is none).
The footer says "the worst 4 of N problems (S in single stacks): the report has
them all · M flagged ranges" and links to `summary.md`; the whole card opens
the report. A line on
top counts experiments, analyses, major problems and imaging errors. **how to
read this** under it defines the words and the badges. Dropdowns pick problems
by how bad, what and cause (all three must match) and experiments by name;
with a problem filter on, each card lists every matching problem and cards
without one are hidden. A sort menu orders the analyses: newest first, worst
first (the most major, then minor, then faint, then can't-judge problems, then the worst-looking
one), most problems, most imaging errors, or by name. With filters on, it
counts only the problems they show. Links are relative, so the page works from
disk and through a Fileglancer data link covering `ROOT`. The links to a report
and its `summary.md` end in `?v=` and the time it was written: Fileglancer sends
no cache headers, so a browser may reuse a report it opened days ago for hours,
and a link that changes with every rebuild fetches the new one. `report` (and
`analyze`) rewrite it themselves whenever the analysis is under the configured
root.

## `liconn-err serve`

```
liconn-err serve DIR [--host 0.0.0.0] [--port N] [--https/--no-https] [--cert FILE --key FILE]
                     [--public-url URL]
```

Serves the error volumes of `DIR` on the fly through chunkmirage, and the
report at `/report` with those volumes as overlays in every Neuroglancer view.
`DIR` must have been analyzed with patch grids (any run since they were added;
`analyze` recomputes older stacks). It prints the report URL and `/neuroglancer`,
which opens one Neuroglancer view of the whole sample with the overlays and
the flagged ranges' boxes. With `--https` (the default) and no `--cert`, it makes a
self-signed certificate once. Each browser must accept it by opening the
server's root URL, because the hosted Neuroglancer only reads over https.
Requires the `serve` extra; see [Data and viewing](../data.md#live-error-overlays).

## `liconn-err link`

```
liconn-err link PATH
liconn-err link DATASET_XML --tile SETUP [--z Z]
```

Prints the Fileglancer page (file browser), the data URL (what Neuroglancer
reads) and a Neuroglancer link for an absolute path, or
for one stack of a dataset placed at its world position and centred at level-0
slice `Z` (default: the middle of the stack).
