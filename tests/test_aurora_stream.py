"""
Tests for `read_asdf` on Aurora files: the streaming reader, multiple files, and
metadata.
"""

import queue
import threading

import asdf
import numpy as np
import pytest

from abacusnbody.data import _aurora_reader, read_asdf
from abacusnbody.data._aurora_layouts import BY_COLNAME
from aurora_common import (
    FILES,
    MAPLOG,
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
    assert t.colnames == list(layout.fields)
    for name in layout.fields:
        assert_column(t[name], want[name], name)


def test_read_float16():
    t = read_asdf(SUBSAMPLE, load=('pos',), dtype=np.float16)
    _, want, _ = reference_columns(SUBSAMPLE)
    assert_column(t['pos'], want['pos'].astype(np.float16))


def test_header_only_skips_the_data(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('read the data block')

    monkeypatch.setattr(_aurora_reader, '_iter_chunks', fail)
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
    info = _aurora_reader.read_file_info(path)
    free, sizes = queue.Queue(), []
    free.put(np.empty(0, np.uint8))
    for buf, _, n in _aurora_reader._iter_chunks(info, free, threading.Event()):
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
    assert _aurora_reader._ndarray_dtype('bool8', 'little') == np.bool_


# --------------------------------------------------------------------------------------
# Files the reader cannot stream
# --------------------------------------------------------------------------------------


def _with_frame(path, template, frame, nrows=None, data_size=None):
    """Write an Aurora file with `template`'s tree (shape rewritten to `nrows` records)
    and one bsc2 block holding `frame`."""
    import struct

    info = _aurora_reader.read_file_info(template)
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
        info = _aurora_reader.read_file_info(SUBSAMPLE)
        f.seek(info.first_chunk - 97)
        frame = f.read(info.used_size)
    path = _with_frame(tmp_path / 'short.asdf', SUBSAMPLE, frame, nrows=9000)
    with pytest.raises(_aurora_reader.NotStreamable):
        _aurora_reader.read_file_info(path)
    with pytest.raises(Exception):
        read_asdf(path)
