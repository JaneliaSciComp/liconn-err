import json
from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts
from scipy import ndimage as ndi

DEVELOPER_REFERENCE: dict = {}  # their `[reference]` table: reference dataset name -> directory under the root
DEVELOPER_ROOT = None  # the developer's output root, read before the override below (for test_realdata)


def pytest_configure(config):
    # Tests never see the developer's own config file (liconn-err.toml or ~/.config): point at an empty one.
    import os
    import tempfile

    from liconn_err.config import configured_root, load_config

    global DEVELOPER_ROOT, DEVELOPER_REFERENCE
    DEVELOPER_REFERENCE = dict(load_config().get("reference", {}))
    DEVELOPER_ROOT = Path(os.environ.get("LICONN_ERR_ROOT") or configured_root() or "") or None

    empty = Path(tempfile.mkdtemp()) / "config.toml"
    empty.write_text("")
    os.environ["LICONN_ERR_CONFIG"] = str(empty)
    os.environ.pop("LICONN_ERR_ROOT", None)  # nor their output root: a report would rewrite its index


SCOPE = "/data/lab/Scope"  # made-up locations: no real path or key is committed
SCOPE_KEY = "scope-key"


@pytest.fixture
def scope_config(tmp_path, monkeypatch):
    """A config file with a data link for SCOPE and a file share for /data/lab."""
    path = tmp_path / "scope.toml"
    path.write_text(f'[data_links]\n"{SCOPE}" = "{SCOPE_KEY}"\n[file_shares]\n"/data/lab" = "data_lab"\n')
    monkeypatch.setenv("LICONN_ERR_CONFIG", str(path))
    return path


VOXEL = (0.157, 0.157, 1.0)
Z_SCALE = VOXEL[2] / VOXEL[0]


def isotropic_field(shape, seed=0, sigmas=((2.0, 1.0), (6.0, 0.5))):
    rng = np.random.default_rng(seed)
    v = sum(w * ndi.gaussian_filter(rng.standard_normal(shape), s) for s, w in sigmas)
    v = (v - v.min()) / (v.max() - v.min())
    return v * 1000 + 200


def noisy(vol, seed=0):
    return np.random.default_rng(seed).poisson(vol).astype(np.uint16)


def write_ome_zarr(group: Path, data: np.ndarray, tc: bool = False) -> None:
    """One tile as OME-Zarr 0.5, (z, y, x); with `tc`, as (t, c, z, y, x) with one time point and channel."""
    group.mkdir(parents=True, exist_ok=True)
    lead = [{"type": "time", "name": "t"}, {"type": "channel", "name": "c"}] if tc else []
    one = [1.0, 1.0] if tc else []
    meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "name": "/",
                        "axes": lead + [{"type": "space", "name": a, "unit": "micrometer"} for a in "zyx"],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": one + [1.0, 1.0, 1.0]},
                                    {"type": "translation", "translation": one + [0.0, 0.0, 0.0]},
                                ],
                            }
                        ],
                    }
                ],
            }
        },
    }
    (group / "zarr.json").write_text(json.dumps(meta))
    data = data[None, None] if tc else data
    spec = {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": str(group / "0")},
        "metadata": {
            "shape": list(data.shape),
            "data_type": "uint16",
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": [*data.shape[:-3], 16, *data.shape[-2:]]},
            },
        },
        "create": True,
        "delete_existing": True,
    }
    ts.open(spec).result().write(data).result()


def write_dataset(root: Path, tiles: dict[int, np.ndarray], positions: dict[int, tuple[float, float, float]]) -> Path:
    """Write a BigStitcher-style dataset.xml + dataset.ome.zarr; positions are world (x, y, z) in level-0 voxels."""
    root.mkdir(parents=True, exist_ok=True)
    zgroups, setups, regs = [], [], []
    for s, data in tiles.items():
        write_ome_zarr(root / "dataset.ome.zarr" / f"s{s}-t0.zarr", data)
        nz, ny, nx = data.shape
        x, y, z = positions[s]
        zgroups.append(f'<zgroup setup="{s}" tp="0" path="s{s}-t0.zarr" indicies="[]" />')
        setups.append(
            f"<ViewSetup><id>{s}</id><name>{s}</name><size>{nx} {ny} {nz}</size>"
            f"<voxelSize><unit>um</unit><size>{VOXEL[0]} {VOXEL[1]} {VOXEL[2]}</size></voxelSize>"
            f"<attributes><illumination>0</illumination><channel>0</channel><tile>{s}</tile><angle>0</angle></attributes></ViewSetup>"
        )
        regs.append(
            f'<ViewRegistration timepoint="0" setup="{s}">'
            f'<ViewTransform type="affine"><Name>Stitching Transform</Name><affine>1.0 0.0 0.0 0.5 0.0 1.0 0.0 -0.5 0.0 0.0 1.0 0.0</affine></ViewTransform>'
            f'<ViewTransform type="affine"><Name>calibration</Name><affine>1.0 0.0 0.0 {x - 0.5} 0.0 1.0 0.0 {y + 0.5} 0.0 0.0 {Z_SCALE} {z * Z_SCALE}</affine></ViewTransform>'
            "</ViewRegistration>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><SpimData version="0.2"><BasePath type="relative">.</BasePath>'
        '<SequenceDescription><ImageLoader format="bdv.multimg.zarr" version="3.1" zarr.version="ZarrV3">'
        f'<zarr type="relative">dataset.ome.zarr</zarr><zgroups>{"".join(zgroups)}</zgroups></ImageLoader>'
        f"<ViewSetups>{''.join(setups)}</ViewSetups></SequenceDescription>"
        f"<ViewRegistrations>{''.join(regs)}</ViewRegistrations></SpimData>"
    )
    path = root / "dataset.xml"
    path.write_text(xml)
    return path


@pytest.fixture(scope="session")
def field():
    return isotropic_field((160, 128, 352), seed=3)


def tile_grid(field, n=3, width=128, step=112):
    """Cut `n` overlapping tiles side by side along x; returns volumes and world positions."""
    vols = {100 + i: field[:, :, i * step : i * step + width].copy() for i in range(n)}
    pos = {100 + i: (float(i * step), 0.0, 0.0) for i in range(n)}
    return vols, pos


# Windows sized for the 160-slice synthetic stacks.
from liconn_err.analyzer import DEFAULT_BANDS, DIRECTION_BAND, AnalyzerConfig  # noqa: E402
from liconn_err.detect import DetectConfig  # noqa: E402
from liconn_err.run import RunConfig, analyze_dataset  # noqa: E402

DETECT_CFG = DetectConfig(short_window=15, long_window=161, min_sustained=8)
SYNTH_RUN = RunConfig(level=0, block=32)
# The synthetic fields are defined in pixels, so they are analyzed with the pixel settings the defaults resolve to at
# level 2 of real data (the physical defaults would make 512 px patches at their 0.157 um voxels).
SYNTH_ANALYZER = AnalyzerConfig(
    bands=dict(DEFAULT_BANDS), patch_size=128, phase_max_freq=0.3, dcts_support=0.5, direction_band=DIRECTION_BAND,
    slope_band=(0.02, 0.3),
)  # fmt: skip


@pytest.fixture(scope="session")
def analyzed(tmp_path_factory, field):
    """Three analyzed synthetic tiles: a blurry stripe in all (z 60-90), extra blur in tile 102 (z 120-140),
    and a lateral jump in tile 100 at z 40. Returns (dataset.xml, output dir); treat both as read-only."""
    vols, pos = tile_grid(field)
    for s in vols:
        vols[s][60:90] = ndi.gaussian_filter(vols[s][60:90], (0, 3, 3))
    vols[102][120:140] = ndi.gaussian_filter(vols[102][120:140], (0, 3, 3))
    data = {s: noisy(v, seed=s) for s, v in vols.items()}
    data[100][40] = np.roll(data[100][40], (5, -4), axis=(0, 1))
    root = tmp_path_factory.mktemp("ds")
    xml = write_dataset(root / "data", data, pos)
    out = root / "out"
    analyze_dataset(xml, out, SYNTH_RUN, analyzer_config=SYNTH_ANALYZER, workers=2, log=lambda _: None)
    return xml, out
