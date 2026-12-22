"""Command-line interface: `liconn-err analyze | demo | report | seams | trends | index | serve | link`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from .config import ROOT_ENV, configured_root
from .dataset import Dataset
from .index import write_index
from .links import Layer, fileglancer_browse_url, fileglancer_url, neuroglancer_source, neuroglancer_url
from .report import build_report
from .run import RunConfig, analyze_dataset, default_out

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Find problem slices in LICONN image stacks and check their cause.")


def _parse_ints(text: str | None) -> list[int] | None:
    try:
        return [int(v) for v in text.split(",") if v.strip()] if text else None
    except ValueError:
        raise typer.BadParameter(f"{text!r} is not a comma-separated list of stack ids", param_hint="--tiles") from None


def _parse_crop(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    try:
        y, x = text.split(",")
        y0, y1 = (int(v) for v in y.split(":"))
        x0, x1 = (int(v) for v in x.split(":"))
    except ValueError:
        raise typer.BadParameter(f"{text!r} is not 'y0:y1,x0:x1'", param_hint="--crop") from None
    if y1 <= y0 or x1 <= x0:
        raise typer.BadParameter(f"{text!r} is empty: each stop must be above its start", param_hint="--crop")
    return y0, y1, x0, x1


def _known_tiles(ds: Dataset, setups: list[int] | None, hint: str) -> None:
    unknown = sorted(set(setups or ()) - set(ds.tiles))
    if unknown:
        ids = sorted(ds.tiles)
        raise typer.BadParameter(
            f"no stack {', '.join(map(str, unknown))} in the dataset (it has {len(ids)}: {ids[0]}-{ids[-1]})",
            param_hint=hint,
        )


@app.command()
def analyze(
    xml: Path = typer.Argument(..., exists=True, help="BigStitcher dataset.xml."),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Output directory for metrics and reports (default: under --root)."
    ),
    root: Path | None = typer.Option(
        None,
        envvar=ROOT_ENV,
        help="Shared output root (default: `root` in the config file); without --out, writes to "
        "ROOT/<experiment>/<variant>/s<level>.",
    ),
    level: int = typer.Option(2, help="Pyramid level to analyze."),
    tiles: str | None = typer.Option(None, help="Comma-separated setup ids (default: all)."),
    z_start: int | None = typer.Option(None, help="First z-slice (at --level)."),
    z_stop: int | None = typer.Option(None, help="Stop z-slice, exclusive (at --level)."),
    crop: str | None = typer.Option(None, help="Crop 'y0:y1,x0:x1' at --level."),
    workers: int = typer.Option(4, help="Stacks processed in parallel."),
    threads: int | None = typer.Option(
        None, help="FFT threads per worker (default: available cores, or the LSF allocation, / --workers)."
    ),
    overwrite: bool = typer.Option(False, help="Recompute stacks that already have metrics."),
    report: bool = typer.Option(True, help="Run detection and write reports afterwards."),
) -> None:
    """Compute per-slice metrics for each stack, then flag anomalies and attribute them."""
    if root is not None:  # the report's index link and the index itself follow --root too
        os.environ[ROOT_ENV] = str(root)
    setups = _parse_ints(tiles)
    ds = Dataset.from_xml(xml)
    _known_tiles(ds, setups, "--tiles")
    if out is None:
        root = root or configured_root()
        if root is None:
            raise typer.BadParameter(
                f"give --out, or --root (or ${ROOT_ENV}, or `root` in the config file)", param_hint="--out"
            )
        out = default_out(xml, level, root)
        typer.echo(f"writing to {out}")
    run = RunConfig(level=level, z_start=z_start, z_stop=z_stop, crop=_parse_crop(crop))
    levels = ds.levels(setups[0] if setups else min(ds.tiles))
    if level not in levels:
        raise typer.BadParameter(f"the stacks have no level {level} (they have {levels})", param_hint="--level")
    if z_start is not None and z_stop is not None and z_stop <= z_start:
        raise typer.BadParameter("--z-stop must be above --z-start", param_hint="--z-stop")
    analyze_dataset(
        xml, out, run, setups=setups, workers=workers, overwrite=overwrite, log=typer.echo, threads=threads
    )
    if report:
        _report(out)


def _report(out: Path, volumes: bool = True, pictures: bool = True, evidence: bool = True) -> None:
    result = build_report(out, volumes=volumes, pictures=pictures, evidence=evidence, log=typer.echo)
    typer.echo(f"{len(result['events'])} flagged ranges, {len(result['tile_findings'])} stack outliers")
    typer.echo(f"wrote {out / 'report.html'}, {out / 'summary.md'}, {out / 'events.json'}")
    root = configured_root()
    if root is None:
        typer.echo("no output root is set (--root, $LICONN_ERR_ROOT or `root` in the config file): no index written")
    elif not Path(os.path.abspath(out)).is_relative_to(os.path.abspath(root)):
        typer.echo(f"{out} is not under the output root {root}: its index does not list this analysis")
    else:
        typer.echo(f"updated {write_index(root, log=typer.echo)}")  # the root's index lists this analysis


@app.command()
def demo(
    out: Path = typer.Argument(..., help="Directory to write the simulated dataset and its report into."),
    workers: int = typer.Option(3, help="Stacks processed in parallel."),
) -> None:
    """Write a small simulated dataset with known errors and analyze it: a report to look at without data."""
    from .demo import ERRORS, write_demo

    typer.echo("simulating three stacks of 400 slices with: " + "; ".join(ERRORS))
    xml = write_demo(out / "data")
    from .seams import SeamConfig, measure

    analyze_dataset(xml, out / "report", RunConfig(level=0), workers=workers, log=typer.echo)
    measure(out / "report", SeamConfig(), workers=workers, log=typer.echo)
    _report(out / "report")


@app.command()
def report(
    out: Path = typer.Argument(..., exists=True, file_okay=False, help="Directory written by `analyze`."),
    volumes: bool = typer.Option(
        True, "--volumes/--no-volumes", help="Also write the error volumes (overlays served by Fileglancer)."
    ),
    pictures: bool = typer.Option(
        True, "--pictures/--no-pictures", help="Also write a picture of each flagged range (reads a few slices each)."
    ),
    evidence: bool = typer.Option(
        True,
        "--evidence/--no-evidence",
        help="Cause-check the worst flagged ranges against stack overlaps and edge sharpness (reads small crops; cached).",
    ),
) -> None:
    """Re-run detection, attribution and reporting on existing metrics."""
    _report(out, volumes, pictures, evidence)


@app.command()
def seams(
    out: Path = typer.Argument(..., exists=True, file_okay=False, help="Directory written by `analyze`."),
    every: int = typer.Option(100, help="Slices between samples of each pair of stacks' shared depth."),
    workers: int = typer.Option(4, help="Pairs of stacks processed in parallel."),
    threads: int | None = typer.Option(
        None, help="FFT threads per worker (default: available cores, or the LSF allocation, / --workers)."
    ),
    overwrite: bool = typer.Option(False, help="Sample again the pairs already in seams.json."),
    report: bool = typer.Option(True, help="Rewrite the report afterwards."),
    xml: Path | None = typer.Option(
        None, exists=True, help="Check another XML of the same images instead (e.g. dataset.split.xml) and compare."
    ),
    adopt: bool = typer.Option(False, help="With --xml: have the report take its seams from that XML from now on."),
) -> None:
    """Check that neighbouring stacks line up where they overlap (seams): writes seams.json, then the report."""
    from . import seams as seams_mod
    from .seams import SeamConfig, measure

    result = measure(
        out, SeamConfig(every=every), workers=workers, threads=threads, overwrite=overwrite, log=typer.echo, xml=xml
    )
    if xml is not None:  # another registration of the same images: compare it with the analyzed one
        other = Dataset.from_xml(xml)
        setups = json.loads((out / "run.json").read_text())["setups"]
        scores, zs = seams_mod.saved_scores(out, setups)  # the last report's usable slices, for both
        z_um = Dataset.from_xml(json.loads((out / "run.json").read_text())["xml"]).pixel_size_um(setups[0], result["level"])[1]
        base = out / seams_mod.SEAMS
        for name, s in (
            (xml.name, seams_mod.in_stack_terms(result, other)),
            ("the analyzed XML", json.loads(base.read_text()) if base.exists() else None),
        ):
            if s:
                r = seams_mod.summary(s, scores, zs, z_um)
                share = "no" if r["lined_up"] is None else f"{100 * r['lined_up']:.0f}%"
                typer.echo(f"{name}: {share} of {r['samples']} usable overlap samples line up ({r['pairs']} pairs)")
        if adopt:
            seams_mod.adopt(out, xml)
            typer.echo(f"the report's seams now come from {xml.name}")
            if report:
                _report(out)
        return
    typer.echo(f"wrote {out / 'seams.json'}: {sum(1 for p in result['pairs'] if p['samples'])} pairs of stacks sampled")
    if report:
        _report(out)


@app.command()
def trends(
    out: Path = typer.Argument(..., exists=True, file_okay=False, help="Directory written by `analyze` and `report`."),
    json_path: Path | None = typer.Option(None, "--json", help="Where to write the result (default: DIR/trends.json)."),
) -> None:
    """Find what no single slice shows: repeating patterns, stacks sliding past each other, and slices no rule flagged."""
    from .trends import summary, write_trends

    if not (out / "events.json").exists():
        raise typer.BadParameter(f"{out} has no events.json: run `liconn-err report` first", param_hint="DIR")
    path, result = write_trends(out, path=json_path)
    for line in summary(result):
        typer.echo(line)
    typer.echo(f"wrote {path}")


@app.command()
def index(
    root: Path | None = typer.Argument(
        None, exists=True, file_okay=False, help="Output root (default: `root` in the config file)."
    ),
) -> None:
    """Write ROOT/index.html: every analysis under ROOT, its problems by tier, and links to its report."""
    root = root or configured_root()
    if root is None:
        raise typer.BadParameter("give ROOT, or set `root` in the config file", param_hint="ROOT")
    typer.echo(f"wrote {write_index(root, log=typer.echo)}")


@app.command()
def serve(
    out: Path = typer.Argument(..., exists=True, file_okay=False, help="Directory written by `analyze`."),
    host: str = typer.Option("0.0.0.0", help="Bind address (the default listens on every network interface)."),
    port: int | None = typer.Option(None, help="Port (default: first free from 8000)."),
    https: bool = typer.Option(True, "--https/--no-https", help="Serve https (needed by the hosted Neuroglancer)."),
    cert: str | None = typer.Option(None, help="Certificate file (default: a self-signed one, made once)."),
    key: str | None = typer.Option(None, help="Private key file for --cert."),
    public_url: str | None = typer.Option(None, help="URL browsers use to reach this server, if not host:port."),
) -> None:
    """Serve error volumes on the fly (chunkmirage) and the report with them as Neuroglancer overlays."""
    from .serve import run_server

    run_server(out, host=host, port=port, https=https, cert=cert, key=key, public_url=public_url, log=typer.echo)


@app.command()
def link(
    path: str = typer.Argument(..., help="Absolute path of a stack/array, or a dataset.xml with --tile."),
    tile: int | None = typer.Option(None, help="Stack (setup) id when PATH is a dataset.xml."),
    z: float | None = typer.Option(None, help="Level-0 z-slice to center on (with --tile)."),
) -> None:
    """Print the Fileglancer page, data URL and a Neuroglancer link for a path or a stack of a dataset."""
    try:
        _link(path, tile, z)
    except ValueError as e:  # no data link covers the path
        typer.echo(f"{e}. Add a data link for it to the config file (docs/data.md, Local configuration).", err=True)
        raise typer.Exit(1) from e


def _link(path: str, tile: int | None, z: float | None) -> None:
    if tile is None:
        typer.echo(f"fileglancer: {fileglancer_browse_url(path)}")
        typer.echo(f"data:         {fileglancer_url(path)}")
        typer.echo(f"neuroglancer: {neuroglancer_url([Layer(Path(path).name, neuroglancer_source(path))])}")
        return
    ds = Dataset.from_xml(path)
    _known_tiles(ds, [tile], "--tile")
    t = ds.tiles[tile]
    layer = Layer(
        t.name,
        neuroglancer_source(str(t.path)),
        offset_xyz=tuple(float(v) for v in t.offset_vox),
        lead_axes=ds.lead_axes(tile),
    )
    ox, oy, oz = t.offset_vox
    zc = z if z is not None else t.size_xyz[2] / 2
    typer.echo(f"fileglancer: {fileglancer_browse_url(str(t.path))}")
    typer.echo(f"data:         {fileglancer_url(str(t.path))}")
    typer.echo(
        f"neuroglancer: {neuroglancer_url([layer], position_xyz=(ox + t.size_xyz[0] / 2, oy + t.size_xyz[1] / 2, oz + zc))}"
    )
