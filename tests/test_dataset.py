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


def test_a_split_dataset_reads_as_blocks_of_its_stacks(ds):
    # BigStitcher's split dataset: the stacks' loader inside a split loader, and a setup per block.
    d, _ = ds
    text = d.xml_path.read_text()
    inner = text[text.index("<ImageLoader") : text.index("</ImageLoader>") + len("</ImageLoader>")]
    stacks = text[text.index("<ViewSetups>") : text.index("</ViewSetups>") + len("</ViewSetups>")]
    blocks = {7: (100, (0, 0, 0), (80, 128, 32)), 8: (100, (64, 0, 0), (64, 128, 32)), 9: (101, (0, 0, 8), (128, 128, 24))}
    ids = "".join(
        f"<SetupIdDefinition><NewId>{n}</NewId><OldId>{o}</OldId><min>{lo[0]} {lo[1]} {lo[2]}</min>"
        f"<max>{lo[0] + s[0] - 1} {lo[1] + s[1] - 1} {lo[2] + s[2] - 1}</max></SetupIdDefinition>"
        for n, (o, lo, s) in blocks.items()
    )
    setups = "".join(
        f"<ViewSetup><id>{n}</id><name>{n}</name><size>{s[0]} {s[1]} {s[2]}</size>"
        "<voxelSize><unit>um</unit><size>0.157 0.157 1.0</size></voxelSize></ViewSetup>"
        for n, (_, _, s) in blocks.items()
    )
    regs = "".join(
        f'<ViewRegistration timepoint="0" setup="{n}"><ViewTransform type="affine"><Name>Image Splitting</Name>'
        f"<affine>1 0 0 {lo[0]} 0 1 0 {lo[1]} 0 0 1 {lo[2]}</affine></ViewTransform></ViewRegistration>"
        for n, (_, lo, _) in blocks.items()
    )
    split = d.xml_path.with_name("dataset.split.xml")
    split.write_text(
        '<SpimData version="0.2"><BasePath type="relative">.</BasePath><SequenceDescription>'
        f'<ImageLoader format="split.viewerimgloader">{inner}<SequenceDescription>{stacks}</SequenceDescription>'
        f"<SetupIds>{ids}</SetupIds></ImageLoader><ViewSetups>{setups}</ViewSetups></SequenceDescription>"
        f"<ViewRegistrations>{regs}</ViewRegistrations></SpimData>"
    )
    s = Dataset.from_xml(split)
    assert sorted(s.tiles) == [7, 8, 9]  # the blocks, not the stacks listed inside the loader
    assert [s.tiles[n].parent for n in (7, 8, 9)] == [100, 100, 101] and s.tiles[8].crop_min_xyz == (64, 0, 0)
    assert tuple(s.open(8, 0).shape) == (32, 128, 64) and tuple(s.open(9, 0).shape) == (24, 128, 128)
    np.testing.assert_array_equal(s.open(8, 0)[3].read().result(), d.open(100, 0)[3, :, 64:].read().result())
    np.testing.assert_array_equal(s.open(9, 0)[0].read().result(), d.open(101, 0)[8].read().result())
    assert d.tiles[100].parent == 100
