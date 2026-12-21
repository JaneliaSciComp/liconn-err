import numpy as np
import pytest
from conftest import noisy, tile_grid, write_dataset, write_ome_zarr

from liconn_err.dataset import Dataset


@pytest.fixture
def ds(tmp_path, field):
    vols, pos = tile_grid(field[:32])
    return Dataset.from_xml(write_dataset(tmp_path, {s: noisy(v) for s, v in vols.items()}, pos)), vols


def test_parses_tiles_and_composes_transforms(ds):
    d, vols = ds
    assert sorted(d.tiles) == [100, 101, 102]
    t = d.tiles[101]
    assert t.size_xyz == (128, 128, 32)
    assert t.voxel_size_um == (0.157, 0.157, 1.0)
    np.testing.assert_allclose(t.offset_vox, [112.0, 0.0, 0.0], atol=1e-9)


def test_reads_zyx_arrays(ds):
    d, vols = ds
    arr = d.open(100, 0)
    assert tuple(arr.shape) == (32, 128, 128)
    data = arr[3].read().result()
    assert np.abs(data.astype(float) - vols[100][3]).mean() < 5 * np.sqrt(vols[100][3].mean())


def test_reads_time_channel_arrays(ds):
    # OME-Zarr 0.5 tiles written as (t, c, z, y, x) read as (z, y, x) of the first time point and channel.
    d, vols = ds
    write_ome_zarr(d.tiles[101].path, noisy(vols[101]), tc=True)
    arr = d.open(101, 0)
    assert tuple(arr.shape) == (32, 128, 128)
    assert d.downsampling(101, 0) == (1.0, 1.0, 1.0)
    assert d.lead_axes(101) == ("t", "c") and d.lead_axes(100) == ()
    data = arr[3].read().result()
    assert np.abs(data.astype(float) - vols[101][3]).mean() < 5 * np.sqrt(vols[101][3].mean())


def test_pixel_size_and_downsampling(ds):
    d, _ = ds
    assert d.downsampling(100, 0) == (1.0, 1.0, 1.0)
    assert d.pixel_size_um(100, 0) == (0.157, 1.0)


def test_neighbors_from_overlapping_footprints(ds):
    d, _ = ds
    assert d.neighbors(100) == [101]
    assert sorted(d.neighbors(101)) == [100, 102]


def test_unsupported_loader(tmp_path):
    p = tmp_path / "d.xml"
    p.write_text(
        '<SpimData><BasePath type="relative">.</BasePath><SequenceDescription><ImageLoader format="bdv.hdf5"/></SequenceDescription></SpimData>'
    )
    with pytest.raises(ValueError, match="unsupported"):
        Dataset.from_xml(p)
