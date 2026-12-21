"""Run the slice analyzer over tiles of a BigStitcher dataset and persist per-slice metrics and patch grids."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy import fft as sfft

from .analyzer import OPTIONAL_PATCH_FIELDS, PATCH_FIELDS, AnalyzerConfig, SliceAnalyzer, otsu_threshold
from .config import write_text_atomic
from .dataset import Dataset


@dataclass(frozen=True)
class RunConfig:
    level: int = 2
    z_start: int | None = None
    z_stop: int | None = None
    crop: tuple[int, int, int, int] | None = None
    block: int = 128
    threshold_samples: int = 12


def default_out(xml: str | Path, level: int, root: str | Path) -> Path:
    """Output directory for a dataset under a shared `root`, named after where the dataset lives:
    /data/lab/Scope/20260101_MouseA/intensity_correct/dataset.xml at level 2 -> root/20260101_MouseA/intensity_correct/s2.
    An xml not named dataset.xml (e.g. dataset.split.xml) adds its stem, so variants of one directory don't collide."""
    xml = Path(os.path.abspath(xml))  # not resolve(): keep the names the dataset is known by, not symlink targets
    parts = [xml.parent.parent.name, xml.parent.name]
    if xml.name != "dataset.xml":
        parts.append(xml.name.removesuffix(".xml"))
    return Path(root).joinpath(*parts, f"s{level}")


def available_cpus() -> int:
    """Cores this process may use: the LSF allocation (LSB_DJOB_NUMPROC) on the cluster, else the CPU affinity."""
    try:
        return max(1, int(os.environ["LSB_DJOB_NUMPROC"]))
    except (KeyError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


def metrics_path(out: Path, setup: int) -> Path:
    return out / "metrics" / f"tile_{setup}.csv"


def patches_path(out: Path, setup: int) -> Path:
    return out / "metrics" / f"tile_{setup}_patches.npz"


def meta_path(out: Path, setup: int) -> Path:
    return out / "metrics" / f"tile_{setup}.json"


def save_patches(path: Path, z: np.ndarray, grids: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, z=np.asarray(z, dtype=np.int64), **{k: v.astype(np.float32) for k, v in grids.items()})


def load_patches(path: Path) -> dict[str, np.ndarray]:
    """Per-patch grids of one tile: ``z`` (n,) and one (n, rows, cols) array per field in ``PATCH_FIELDS``."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _run_key(run: RunConfig) -> dict:
    # `block` only changes read batching, not results.
    return {k: v for k, v in asdict(run).items() if k != "block"}


def is_current(out: Path, setup: int, run: RunConfig, analyzer_config: AnalyzerConfig | None = None) -> bool:
    """Whether a tile's saved outputs exist and match the current metric set and run configuration."""
    cfg = analyzer_config or AnalyzerConfig()
    csv, meta = metrics_path(out, setup), meta_path(out, setup)
    if not (csv.exists() and meta.exists()):
        return False
    with csv.open() as f:
        header = set(f.readline().strip().split(","))
    if not set(cfg.metric_names()) <= header:
        return False
    if {"low", "mid", "high"} <= cfg.resolved().bands.keys():
        path = patches_path(out, setup)
        if not path.exists():
            return False
        with np.load(path) as saved:  # lists the arrays without reading them
            if not set(PATCH_FIELDS) - set(OPTIONAL_PATCH_FIELDS) <= set(saved.files):
                return False
    return json.loads(meta.read_text()).get("run") == _run_key(run)


def save_metrics(path: Path, metrics: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(metrics)
    np.savetxt(
        path,
        np.column_stack([metrics[k] for k in names]),
        delimiter=",",
        header=",".join(names),
        comments="",
        fmt="%.8g",
    )


def load_metrics(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2).reshape(-1, len(names))
    return {name: data[:, i].copy() for i, name in enumerate(names)}


def _dtype_max(dtype: np.dtype) -> float | None:
    """The largest value an integer dtype holds (the saturation level); None for float data, which has none."""
    return float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else None


def analyze_tile(
    ds: Dataset,
    setup: int,
    run: RunConfig,
    analyzer_config: AnalyzerConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    arr = ds.open(setup, run.level)
    nz = arr.shape[0]
    z0 = max(0, run.z_start or 0)
    z1 = min(nz, run.z_stop if run.z_stop is not None else nz)
    if run.crop:
        y0, y1, x0, x1 = run.crop
        view = arr[:, y0:y1, x0:x1]
    else:
        view = arr

    sample_z = np.unique(np.linspace(z0, z1 - 1, run.threshold_samples).astype(int))
    sample = np.stack([view[int(z)].read().result()[::4, ::4] for z in sample_z]).astype(np.float32)
    px, dz = ds.pixel_size_um(setup, run.level)
    base = analyzer_config or AnalyzerConfig()
    cfg = replace(
        base,
        pixel_size_um=px,
        z_step_um=dz,
        foreground_threshold=base.foreground_threshold
        if base.foreground_threshold is not None
        else otsu_threshold(sample),
        saturation=base.saturation if base.saturation is not None else _dtype_max(arr.dtype.numpy_dtype),
    )
    analyzer = SliceAnalyzer(cfg)
    names = cfg.metric_names()
    rows: list[dict[str, float]] = []
    grids: dict[str, list[np.ndarray]] = {k: [] for k in PATCH_FIELDS}
    pending = view[z0 : min(z0 + run.block, z1)].read()
    for b0 in range(z0, z1, run.block):
        block = pending.result()
        nb = b0 + run.block
        if nb < z1:
            pending = view[nb : min(nb + run.block, z1)].read()
        for img in block:
            rows.append(analyzer.update(img))
            for k, v in analyzer.patch_grid.items():
                grids[k].append(v)
        if progress:
            progress(len(rows), z1 - z0)
    metrics = {"z": np.arange(z0, z1, dtype=float)} | {k: np.array([r[k] for r in rows]) for k in names}
    patch_arrays = {k: np.stack(v) for k, v in grids.items() if v}
    meta = {
        "setup": setup,
        "level": run.level,
        "shape_zyx": list(arr.shape),
        "z_range": [z0, z1],
        "crop": list(run.crop) if run.crop else None,
        "run": _run_key(run),
        "analyzer": asdict(analyzer.config),  # in pixels for this tile (resolved)
    }
    return metrics, meta, patch_arrays


def _worker(
    xml: str, setup: int, run: RunConfig, analyzer_config: AnalyzerConfig | None, out: str, threads: int
) -> int:
    ds = Dataset.from_xml(xml)
    out_dir = Path(out)
    with sfft.set_workers(threads):
        metrics, meta, patch_arrays = analyze_tile(ds, setup, run, analyzer_config)
    save_metrics(metrics_path(out_dir, setup), metrics)
    if patch_arrays:
        save_patches(patches_path(out_dir, setup), metrics["z"], patch_arrays)
    # Written last: its presence (with a matching run config) marks the tile as complete.
    meta_path(out_dir, setup).write_text(json.dumps(meta, indent=2))
    return setup


def analyze_dataset(
    xml: str | Path,
    out: str | Path,
    run: RunConfig,
    setups: list[int] | None = None,
    analyzer_config: AnalyzerConfig | None = None,
    workers: int = 4,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
    threads: int | None = None,
) -> list[int]:
    """Analyze `setups` (default: all) with `workers` tiles in parallel, each using `threads` FFT threads
    (default: the available cores shared out, see available_cpus)."""
    out = Path(out)
    ds = Dataset.from_xml(xml)
    setups = setups or sorted(ds.tiles)
    listed = _merge_run_json(out, ds, run, setups, overwrite)
    todo = [s for s in setups if overwrite or not is_current(out, s, run, analyzer_config)]
    if not todo:
        return listed
    threads = threads or max(1, available_cpus() // max(1, workers))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(_worker, str(ds.xml_path), s, run, analyzer_config, str(out), threads): s for s in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            log(f"[{i}/{len(todo)}] stack {fut.result()} done")
    return listed


def _merge_run_json(out: Path, ds: Dataset, run: RunConfig, setups: list[int], overwrite: bool) -> list[int]:
    """Record the dataset and run config, keeping tiles listed by earlier runs into the same directory."""
    path = out / "run.json"
    listed = list(setups)
    if path.exists():
        prev = json.loads(path.read_text())
        if prev["xml"] != str(ds.xml_path):
            raise ValueError(f"{out} holds results for {prev['xml']}; use a different --out for {ds.xml_path}")
        same_run = {k: v for k, v in prev["run"].items() if k != "block"} == _run_key(run)
        if not same_run and not overwrite:
            raise ValueError(f"{out} was analyzed with {prev['run']}; use a different --out, or --overwrite")
        if same_run:
            listed = sorted(set(prev["setups"]) | set(setups))
    out.mkdir(parents=True, exist_ok=True)
    # Written whole, then renamed: jobs analyzing other stacks into the same directory never read half a file.
    write_text_atomic(path, json.dumps({"xml": str(ds.xml_path), "setups": listed, "run": asdict(run)}, indent=2))
    return listed
