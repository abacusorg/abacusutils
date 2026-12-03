"""
Tests for the generated Numba decoders and their on-disk kernel cache.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import aurora_reference as ref
from abacusnbody.data import _aurora_codegen
from abacusnbody.data._aurora_layouts import HEALSTRUCT, MAPNODE, OUTPUT_PARTICLE
from abacusnbody.data.maplog import NODE_MERGER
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


def test_layout_tables_cover_reference_fields():
    """Every field the reference decodes has a table entry, and vice versa."""
    w6 = random_records(6, 10, seed=0)
    assert set(MAPNODE.stored_fields) == set(ref.maplog(w6))
    assert set(OUTPUT_PARTICLE.stored_fields) == set(ref.output_particle(w6))
    assert set(HEALSTRUCT.stored_fields) == set(ref.healstruct(w6[:, :2].copy()))


# --------------------------------------------------------------------------------------
# Kernel cache
# --------------------------------------------------------------------------------------


def test_kernel_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(_aurora_codegen, '_decoders', {})
    monkeypatch.setenv('ABACUSUTILS_CACHE_DIR', str(tmp_path / 'cache'))
    dec = _aurora_codegen.decoder(HEALSTRUCT, ['count', 'pixel'])
    assert list((tmp_path / 'cache' / 'kernels').glob('decode_*.py'))
    w = random_records(2, 100, seed=1)
    out = {'count': np.empty(100, np.int32), 'pixel': np.empty(100, np.uint64)}
    dec(w, out)
    assert np.array_equal(out['count'], ref.healstruct(w)['count'])


def test_kernel_cache_unwritable_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(_aurora_codegen, '_decoders', {})
    blocker = tmp_path / 'not_a_dir'
    blocker.write_text('')
    monkeypatch.setenv('ABACUSUTILS_CACHE_DIR', str(blocker))
    dec = _aurora_codegen.decoder(MAPNODE, ['mult', 'timestep'])
    w = random_records(6, 100, seed=2)
    out = {'mult': np.empty(100, np.int32), 'timestep': np.empty(100, np.int32)}
    dec(w, out)
    assert np.array_equal(out['timestep'], ref.maplog(w)['timestep'])


def test_kernel_cache_reused_across_processes(tmp_path):
    """A second process loads the decoder from Numba's on-disk cache, without compiling."""
    code = (
        'import numpy as np\n'
        'from abacusnbody.data import _aurora_codegen as cg\n'
        'from abacusnbody.data._aurora_layouts import HEALSTRUCT\n'
        "d = cg.decoder(HEALSTRUCT, ['dist_bin'])\n"
        "d(np.zeros((4, 2), np.uint32), {'dist_bin': np.empty(4, np.int32)})\n"
        'print(sum(d.kernel.stats.cache_hits.values()))\n'
    )
    env = dict(os.environ, ABACUSUTILS_CACHE_DIR=str(tmp_path))
    env.pop('NUMBA_CACHE_DIR', None)
    hits = [
        subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-1]
        for _ in range(2)
    ]
    assert hits == ['0', '1']


def test_kernel_cache_truncated_file_is_rewritten(monkeypatch, tmp_path):
    monkeypatch.setenv('ABACUSUTILS_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(_aurora_codegen, '_decoders', {})
    _aurora_codegen.decoder(HEALSTRUCT, ['count'])
    (path,) = (tmp_path / 'kernels').glob('decode_*.py')
    good = path.read_text()
    path.write_text(good[:40])
    monkeypatch.setattr(_aurora_codegen, '_decoders', {})
    dec = _aurora_codegen.decoder(HEALSTRUCT, ['count'])
    w = random_records(2, 50, seed=4)
    out = {'count': np.empty(50, np.int32)}
    dec(w, out)
    assert np.array_equal(out['count'], ref.healstruct(w)['count'])
    assert path.read_text() == good
