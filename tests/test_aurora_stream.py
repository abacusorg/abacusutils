"""
Tests for `read_asdf` on Aurora files: the streaming reader, multiple files, and
metadata.
"""

import queue
import threading

import asdf
import numpy as np
import pytest

from abacusnbody.data import read_asdf
from abacusnbody.data.aurora import _reader
from abacusnbody.data.aurora._layouts import BY_COLNAME
from aurora_common import (
    FILES,
    LC_RV,
    LC_RV2,
    MAPLOG,
    MAPLOG2,
    MINI,
    PACK9,
    SUBSAMPLE,
    assert_column,
    raw_and_header,
    reference_columns,
)


# --------------------------------------------------------------------------------------
# Single files
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize('path', FILES, ids=lambda p: p.name)
def test_read_all_fields_matches_reference(path):
    colname, want, _ = reference_columns(path)
    layout = BY_COLNAME[colname]
    t = read_asdf(path, load='all')
    assert t.colnames == list(layout.stored_fields)
    for name in layout.stored_fields:
        assert_column(t[name], want[name], name)


def test_read_float16():
    t = read_asdf(SUBSAMPLE, load=('pos',), dtype=np.float16)
    _, want, _ = reference_columns(SUBSAMPLE)
    assert_column(t['pos'], want['pos'].astype(np.float16))


def test_unknown_keywords_rejected():
    with pytest.raises(TypeError, match='wher'):
        read_asdf(MAPLOG, wher=lambda mult: mult > 0)


def test_maplog_redshift_field():
    _, want, header = reference_columns(MAPLOG)
    t = read_asdf(MAPLOG, load=('timestep', 'redshift'))
    assert_column(t['redshift'], want['redshift'], 'redshift')
    assert 'redshift' not in read_asdf(MAPLOG, load='all').colnames


def test_header_only_skips_the_data(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('read the data block')

    monkeypatch.setattr(_reader, '_iter_chunks', fail)
    t = read_asdf(MAPLOG, load=())
    assert len(t) == 0 and t.meta['MapLogLayout'] == 'mapnode_24b'


def test_single_file_meta_matches_asdf():
    for path in FILES:
        with asdf.open(path, lazy_load=False, memmap=False) as af:
            sections = {k: af.tree[k] for k in af.tree if k.startswith('header')}
            want = next(iter(sections.values())) if len(sections) == 1 else sections
            got = read_asdf(path, load=()).meta
            _assert_tree_equal(got, want)


def _assert_tree_equal(a, b):
    if isinstance(b, dict):
        assert isinstance(a, dict) and a.keys() == b.keys()
        for k in b:
            _assert_tree_equal(a[k], b[k])
    elif hasattr(b, 'shape'):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    else:
        assert a == b


def test_layout_mismatch_rejected(tmp_path):
    bad = tmp_path / MAPLOG.name
    data = MAPLOG.read_bytes()
    assert data.count(b'MapLogLayout: mapnode_24b') == 1
    bad.write_bytes(
        data.replace(b'MapLogLayout: mapnode_24b', b'MapLogLayout: mapnode_25b')
    )
    with pytest.raises(ValueError, match='MapLogLayout'):
        read_asdf(bad)


@pytest.mark.parametrize('path', FILES, ids=lambda p: p.name)
def test_chunks_cover_the_block(path):
    info = _reader.read_file_info(path)
    free, sizes = queue.Queue(), []
    free.put(np.empty(0, np.uint8))
    for buf, _, n in _reader._iter_chunks(info, free, threading.Event()):
        sizes.append(n)
        free.put(buf)
    assert sum(sizes) == info.data_size
    if 'lightcone' in str(path):
        # light cone frames have short chunks before the last one
        assert min(sizes[:-1]) < max(sizes)


def test_file_objects_use_asdf():
    with open(PACK9[0], 'rb') as f:
        t = read_asdf(f)
    assert_column(t['pos'], np.asarray(read_asdf(PACK9[0])['pos']))


def test_aurora_data_is_only_streamed():
    with open(MAPLOG, 'rb') as f, pytest.raises(ValueError, match='by path'):
        read_asdf(f)
    with pytest.raises(ValueError, match='data_key'):
        read_asdf(MAPLOG, data_key='data')


def test_bool8_header_arrays():
    assert _reader._ndarray_dtype('bool8', 'little') == np.bool_


# --------------------------------------------------------------------------------------
# Files the reader cannot stream
# --------------------------------------------------------------------------------------


def _with_frame(path, template, frame, nrows=None, data_size=None):
    """Write an Aurora file with `template`'s tree (shape rewritten to `nrows` records)
    and one bsc2 block holding `frame`."""
    import struct

    info = _reader.read_file_info(template)
    recbytes = 4 * info.layout.nwords
    data = template.read_bytes()
    tree = data[: data.index(b'\n...\n') + 5]
    if nrows is not None:
        old = f'shape: [{info.nrows}, {recbytes}]'.encode()
        tree = tree.replace(old, f'shape: [{nrows}, {recbytes}]'.encode())
    nrows = info.nrows if nrows is None else nrows
    size = nrows * recbytes if data_size is None else data_size
    header = struct.pack(
        '>I4sQQQ16s', 0, b'bsc2', len(frame), len(frame), size, bytes(16)
    )
    path.write_bytes(
        tree + b'\xd3BLK' + struct.pack('>H', len(header)) + header + frame
    )
    return path


def test_special_chunks_are_rejected(tmp_path):
    """blosc2 keeps all-zero chunks only in its offsets index; such frames cannot be
    walked in order, so the file cannot be read."""
    import blosc2

    _, raw, _ = raw_and_header(SUBSAMPLE)
    raw = raw.copy()
    raw[2500:5000] = 0
    schunk = blosc2.SChunk(
        chunksize=2500 * 24, data=raw.tobytes(), cparams=blosc2.CParams(typesize=24)
    )
    path = _with_frame(tmp_path / 'zero.asdf', SUBSAMPLE, schunk.to_cframe())
    with pytest.raises(ValueError, match='out of line.*asdf.open'):
        read_asdf(path, load='all')


def test_frame_larger_than_tree_is_rejected(tmp_path):
    with open(SUBSAMPLE, 'rb') as f:
        info = _reader.read_file_info(SUBSAMPLE)
        f.seek(info.first_chunk - 97)
        frame = f.read(info.used_size)
    path = _with_frame(tmp_path / 'short.asdf', SUBSAMPLE, frame, nrows=9000)
    with pytest.raises(_reader.NotStreamable):
        _reader.read_file_info(path)
    with pytest.raises(Exception):
        read_asdf(path)


# --------------------------------------------------------------------------------------
# Multiple files
# --------------------------------------------------------------------------------------


def test_multiple_files_concatenate_in_order():
    load = ('pos', 'mult', 'timestep')
    parts = [read_asdf(p, load=load) for p in (MAPLOG, MAPLOG2)]
    t = read_asdf([MAPLOG, MAPLOG2], load=load)
    for name in load:
        assert_column(
            t[name], np.concatenate([np.asarray(p[name]) for p in parts]), name
        )
    assert t.meta['files'] == [str(MAPLOG), str(MAPLOG2)]
    assert np.array_equal(
        t.meta['file_offsets'], [0, len(parts[0]), len(parts[0]) + len(parts[1])]
    )


def test_directory_and_glob():
    by_list = read_asdf([MAPLOG, MAPLOG2], load=('mult',))
    by_dir = read_asdf(MINI / 'maplogs/col000', load=('mult',))
    by_glob = read_asdf(str(MINI / 'maplogs/col*/maplog_*.asdf'), load=('mult',))
    # files in subdirectories, and globs that match directories
    by_parent = read_asdf(MINI / 'maplogs', load=('mult',))
    by_dir_glob = read_asdf(f'{MINI}/maplogs/col*/', load=('mult',))
    for t in (by_dir, by_glob, by_parent, by_dir_glob):
        assert t.meta['files'] == by_list.meta['files']
        assert_column(t['mult'], np.asarray(by_list['mult']))


def test_literal_path_with_glob_characters(tmp_path):
    d = tmp_path / 'run[1]'
    d.mkdir()
    path = d / MAPLOG.name
    path.write_bytes(MAPLOG.read_bytes())
    assert len(read_asdf(str(path), load=('mult',))) == 10000


def test_no_matching_files():
    with pytest.raises(FileNotFoundError):
        read_asdf(str(MINI / 'maplogs/col000/nothing_*.asdf'))
    # subdirectories are searched one level deep, not more
    with pytest.raises(FileNotFoundError, match='or its subdirectories'):
        read_asdf(MINI / 'subsamples')


def test_different_columns_rejected():
    # step directories hold both particle and HEALPix files
    with pytest.raises(ValueError, match='different data columns'):
        read_asdf(MINI / 'lightcone/Step0657')


def test_stacked_meta_maplogs():
    meta = read_asdf([MAPLOG, MAPLOG2], load=('mult',)).meta
    assert np.array_equal(meta['NodeRankX'], [0, 1])
    assert np.array_equal(meta['BoxSize'], [1215.0, 1215.0])
    assert meta['SimName'] == ['AbacusAurora_emulatormax_c000_ph310'] * 2
    assert meta['Step_to_Z'].shape == (2, 1108)
    assert meta['MapLogSegmentStarts'].shape == (2, 1)


def test_stacked_meta_lightcone_sections():
    meta = read_asdf([LC_RV, LC_RV2], load=('pos',)).meta
    assert set(meta) == {'header_read', 'header_write', 'files', 'file_offsets'}
    assert np.array_equal(meta['header_read']['FullStepNumber'], [657, 658])
    assert meta['header_write']['Redshift'].shape == (2,)


def test_stack_headers():
    stacked = _reader.stack_headers(
        [
            {'a': 1, 'b': 'x', 'c': [1, 2], 'd': {'e': 1.5}},
            {'a': 2, 'c': [3, 4], 'd': {}, 'f': np.arange(3)},
        ]
    )
    assert np.array_equal(stacked['a'], [1, 2])
    assert stacked['b'] == ['x', None]
    assert np.array_equal(stacked['c'], [[1, 2], [3, 4]])
    assert isinstance(stacked['d']['e'], np.ma.MaskedArray)
    assert stacked['d']['e'].mask.tolist() == [False, True]
    assert stacked['f'].mask.tolist() == [[True] * 3, [False] * 3]
    assert np.array_equal(stacked['f'][1], np.arange(3))


def test_legacy_formats_take_lists():
    parts = [read_asdf(p) for p in PACK9]
    t = read_asdf(PACK9)
    for name in ('pos', 'vel'):
        assert_column(
            t[name], np.concatenate([np.asarray(p[name]) for p in parts]), name
        )
    assert t.meta['files'] == [str(p) for p in PACK9]
    assert t.meta['file_offsets'][-1] == len(t)


def test_nthreads_does_not_change_results():
    a = read_asdf([LC_RV, LC_RV2], load='all', nthreads=1)
    b = read_asdf([LC_RV, LC_RV2], load='all', nthreads=4)
    for name in a.colnames:
        assert_column(b[name], np.asarray(a[name]), name)


def test_nthreads_io_sizes_the_file_readers(monkeypatch):
    pools = []
    real = _reader.ThreadPoolExecutor

    def spy(n):
        pools.append(n)
        return real(n)

    monkeypatch.setattr(_reader, 'ThreadPoolExecutor', spy)
    files = [LC_RV, LC_RV2, LC_RV]
    # headers of the files after the first, then the workers, then the file readers
    read_asdf(files, load=('pos',), nthreads=4, nthreads_io=2)
    assert pools == [2, 4, 2]
    pools.clear()
    read_asdf(files, load=('pos',), nthreads=4)
    assert pools == [2, 4, 3]


def test_failed_chunks_do_not_hang(tmp_path):
    """A chunk that fails to decompress must stop the read, not starve other files."""
    info = _reader.read_file_info(SUBSAMPLE)
    data = bytearray(SUBSAMPLE.read_bytes())
    data[info.first_chunk + 32 : info.first_chunk + 48] = b'\xff' * 16  # block offsets
    bad = tmp_path / 'bad.asdf'
    bad.write_bytes(bytes(data))
    result = {}

    def run():
        try:
            read_asdf([SUBSAMPLE] + [bad] * 6, load=('pos',), nthreads=2)
        except Exception as e:
            result['error'] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=120)
    assert not t.is_alive(), 'read_asdf hung'
    assert 'error' in result


def test_failed_chunk_stops_the_read(tmp_path, monkeypatch):
    """After a chunk fails, the readers stop instead of reading every remaining chunk."""
    import blosc2

    _, raw, _ = raw_and_header(SUBSAMPLE)
    schunk = blosc2.SChunk(
        chunksize=50 * 24, data=raw.tobytes(), cparams=blosc2.CParams(typesize=24)
    )
    good = _with_frame(tmp_path / 'chunks.asdf', SUBSAMPLE, schunk.to_cframe())
    info = _reader.read_file_info(good)
    data = bytearray(good.read_bytes())
    data[info.first_chunk + 32 : info.first_chunk + 48] = b'\xff' * 16  # block offsets
    bad = tmp_path / 'bad.asdf'
    bad.write_bytes(bytes(data))

    chunks_read = []
    real = _reader._iter_chunks

    def counting(*args):
        for chunk in real(*args):
            chunks_read.append(1)
            yield chunk

    monkeypatch.setattr(_reader, '_iter_chunks', counting)
    for nthreads_io in (1, 4):
        chunks_read.clear()
        with pytest.raises(ValueError):
            read_asdf(
                [bad] + [good] * 3, load=('pos',), nthreads=2, nthreads_io=nthreads_io
            )
        # each file holds 200 chunks; the readers may run a few ahead of the failure
        assert len(chunks_read) < schunk.nchunks // 4
