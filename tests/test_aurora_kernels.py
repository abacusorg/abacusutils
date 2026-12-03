"""
Tests for the generated Numba decoders.
"""

import numpy as np
import pytest

import aurora_reference as ref
from abacusnbody.data.aurora import _codegen, _reader
from abacusnbody.data.aurora._layouts import HEALSTRUCT, MAPNODE, OUTPUT_PARTICLE
from abacusnbody.data.aurora.maplog import NODE_MERGER
from aurora_common import assert_column, decode, random_records


# --------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'layout, reference',
    [
        (MAPNODE, ref.maplog),
        (OUTPUT_PARTICLE, ref.output_particle),
        (HEALSTRUCT, ref.healstruct),
    ],
    ids=['maplog', 'output_particle', 'healstruct'],
)
def test_decode_random_records(layout, reference):
    """Every bit pattern, including the vect32 overflow exponent and every node type."""
    w = random_records(layout.nwords, 200_000, seed=layout.nwords)
    if layout is MAPNODE:
        # merger mult_sec must fit int32; overflow has its own test
        w[(w[:, 4] & 3) == NODE_MERGER, 5] &= 0x7FFFFFFF
    got = decode(layout, w)
    want = reference(w)
    assert list(got) == list(want)
    for name in got:
        assert_column(got[name], want[name], name)


def test_decode_float64():
    w = random_records(6, 1000, seed=3)
    got = decode(OUTPUT_PARTICLE, w, ('pos', 'density'), np.float64)
    assert got['pos'].dtype == np.float64
    assert np.array_equal(got['pos'], ref.output_particle(w)['pos'].astype(np.float64))


def test_maplog_mult_sec_overflow():
    w = np.zeros((1, 6), np.uint32)
    w[0, 4] = NODE_MERGER
    w[0, 5] = 0x80000000
    with pytest.raises(OverflowError, match='mult_sec'):
        decode(MAPNODE, w, ('mult_sec',))


def test_unpack_input_forms_and_float16():
    """asdf hands over records as bytes, or as one uint64 per HEALPix record."""
    w6 = random_records(6, 100, seed=11)
    got = _reader.unpack(OUTPUT_PARTICLE, w6.view(np.uint8), ('pos',), np.float16)
    assert got['pos'].dtype == np.float16
    assert np.array_equal(got['pos'], ref.output_particle(w6)['pos'].astype(np.float16))
    w2 = random_records(2, 100, seed=5)
    got = _reader.unpack(HEALSTRUCT, w2.view(np.uint64).reshape(-1))
    want = ref.healstruct(w2)
    for name in want:
        assert_column(got[name], want[name], name)


def test_layout_tables_cover_reference_fields():
    """Every field the reference decodes has a table entry, and vice versa."""
    w6 = random_records(6, 10, seed=0)
    assert set(MAPNODE.fields) == set(ref.maplog(w6))
    assert set(OUTPUT_PARTICLE.fields) == set(ref.output_particle(w6))
    assert set(HEALSTRUCT.fields) == set(ref.healstruct(w6[:, :2].copy()))


def test_decoders_are_compiled_once(monkeypatch):
    monkeypatch.setattr(_codegen, '_decoders', {})
    dec = _codegen.decoder(HEALSTRUCT, ['count', 'pixel'])
    assert _codegen.decoder(HEALSTRUCT, ['count', 'pixel']) is dec
    w = random_records(2, 100, seed=1)
    out = {'count': np.empty(100, np.int32), 'pixel': np.empty(100, np.uint64)}
    dec(w, out)
    assert np.array_equal(out['count'], ref.healstruct(w)['count'])
