# liconn-err

Find problem slices in LICONN (expansion light-microscopy) image stacks: blur
(blurry stripes, autofocus failures), sideways shifts, sudden changes between slices,
spacing jumps, brightness jumps, and blank, repeated or saturated slices. Flagged
slices are grouped into problems, each rated for how bad it looks. The worst are
checked for their cause: an imaging error, something the neighbouring stacks have too, the
sample moving, or not an error. Not everything flagged is an acquisition error: tissue
can look unusual too, and the report says which it found. The results come as an interactive report with
Neuroglancer links.

## What you need

- A BigStitcher project: a `dataset.xml` with its stacks as OME-Zarr (v0.5, zarr v3)
  or N5, on a filesystem the machine can read, with pyramid level 2 present
  (the default; `--level` picks another).
- [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

## Run it

```bash
git clone https://github.com/JaneliaSciComp/liconn-err.git && cd liconn-err
uv sync --frozen
uv run liconn-err analyze /path/to/<sample>/dataset.xml --out results/<sample>
```

That writes, in `results/<sample>/`:

- `report.html`: the interactive report. Open it in a browser.
- `summary.md` and `events.json`: the same results as text and as data.
- `metrics/`: the per-slice measurements, one CSV per stack.
- `thumbs/` and `volumes/`: the pictures and error overlays the report uses.

About 30 stacks run on a workstation in 20 minutes. For hundreds of stacks, see
[Running on a cluster](docs/cluster.md).

## Try it without data

```bash
uv run liconn-err demo demo/
```

This simulates three small stacks of tissue-like images with five known errors (a
blurry stripe in every stack, blur in one stack, a slice shifted sideways, a slice
replaced by an unrelated image, and one stack registered 3.8 µm off: a seam), analyzes
them in about five minutes, and writes `demo/report/report.html`. The report should
list those five problems; it may add a single-slice flag judged not an error.

The result is online: [the report](https://janeliascicomp.github.io/liconn-err/demo/simulated/report/report.html)
and [the index page](https://janeliascicomp.github.io/liconn-err/demo/index.html) that lists analyses.

The report lists each problem with how bad it is, its cause and a picture:

![The demo report: stack map, filters and the first problem](docs/img/demo-report.png)

A seam, as registered and lined up, from the side and from above:

![A seam between two stacks in the demo report](docs/img/demo-seam.png)

The index page lists every analysis with its worst problems:

![The index page for the demo](docs/img/demo-index.png)

## Seeing the images in the report

The report's lists, charts and pictures work anywhere. Its embedded Neuroglancer
viewer loads the stacks over HTTPS through Janelia's Fileglancer, so it needs
Fileglancer data links for the data and the results, set in a local, uncommitted
config file (`liconn-err.toml`; see [Local configuration](docs/data.md#local-configuration)).
Without them the viewer is empty and everything else still works.

`liconn-err serve` shows the error volumes live over the stacks; it needs the `serve`
extra (`uv sync --frozen --extra serve`), which installs
[chunkmirage](https://github.com/JaneliaSciComp/chunkmirage).

## Documentation

In `docs/`: start with [Getting started](docs/getting-started.md). To browse it as a
site, `uv sync --frozen --group docs && uv run mkdocs serve`.

## License

BSD 3-Clause; see [LICENSE](LICENSE).
