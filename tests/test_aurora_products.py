"""
Tests for the per-product Aurora readers in `abacusnbody.data.aurora`.
"""

import inspect

import numpy as np
import pytest
from aurora_common import (
    LC_HEAL,
    LC_RV,
    LC_RV2,
    MAPLOG,
    MAPLOG2,
    MINI,
    PACK9,
    SUBSAMPLE,
    assert_column,
)

from abacusnbody.data import read_asdf
from abacusnbody.data.aurora import (
    NODE_TIMESLICE,
    read_lightcone_healpix,
    read_lightcone_particles,
    read_maplogs,
    read_one_header,
    read_subsamples,
    timeslice_step,
)

PRODUCTS = [
    (read_maplogs, MAPLOG, 'maplogs'),
    (read_subsamples, SUBSAMPLE, 'timeslice_subsample'),
    (read_lightcone_particles, LC_RV, 'lightcone_particle'),
    (read_lightcone_healpix, LC_HEAL, 'lightcone_healpix'),
]
ids = [p[0].__name__ for p in PRODUCTS]


def assert_tables_equal(got, want):
    assert got.colnames == want.colnames
    for name in want.colnames:
        assert_column(got[name], np.asarray(want[name]), name)


@pytest.mark.parametrize('reader, path, colname', PRODUCTS, ids=ids)
@pytest.mark.parametrize('load', [None, 'all'])
def test_matches_read_asdf(reader, path, colname, load):
    assert_tables_equal(reader(path, load=load), read_asdf(path, load=load))


def test_where_and_dtype_pass_through():
    def where(timestep, mult):
        return (timestep > 600) & (mult >= 10)

    got = read_maplogs(MAPLOG, load=('pos', 'mult'), where=where, dtype=np.float64)
    want = read_asdf(MAPLOG, load=('pos', 'mult'), where=where, dtype=np.float64)
    assert got['pos'].dtype == np.float64
    assert 0 < len(got) < len(read_maplogs(MAPLOG))
    assert_tables_equal(got, want)


def test_multiple_files():
    got = read_lightcone_particles([LC_RV, LC_RV2], load=('pos',))
    want = read_asdf([LC_RV, LC_RV2], load=('pos',))
    assert_tables_equal(got, want)
    assert list(got.meta['file_offsets']) == list(want.meta['file_offsets'])
    assert got.meta['files'] == want.meta['files']


@pytest.mark.parametrize(
    'reader, path, held, wanted',
    [
        (read_maplogs, SUBSAMPLE, 'timeslice_subsample', 'maplogs'),
        (read_subsamples, LC_RV, 'lightcone_particle', 'timeslice_subsample'),
        (
            read_lightcone_particles,
            SUBSAMPLE,
            'timeslice_subsample',
            'lightcone_particle',
        ),
        (read_lightcone_healpix, MAPLOG, 'maplogs', 'lightcone_healpix'),
    ],
    ids=ids,
)
def test_wrong_product_raises(reader, path, held, wanted):
    with pytest.raises(ValueError, match=f"holds '{held}', not '{wanted}'"):
        reader(path)


def test_lightcone_directories_hold_both_products():
    rv = read_lightcone_particles([LC_RV, LC_RV2], load=('pos',))
    heal = read_lightcone_healpix(sorted(MINI.glob('lightcone/*/*_heal.asdf')))
    for fn in (MINI / 'lightcone', f'{MINI}/lightcone/Step065*/*'):
        assert_tables_equal(read_lightcone_particles(fn, load=('pos',)), rv)
        assert_tables_equal(read_lightcone_healpix(fn), heal)
    step = read_lightcone_particles(MINI / 'lightcone/Step0657', load=('pos',))
    assert step.meta['files'] == [str(LC_RV)]
    # a file named outright is still checked, not filtered
    with pytest.raises(ValueError, match='different data columns'):
        read_lightcone_particles([LC_RV, LC_HEAL])


def test_lightcone_readers_take_relative_globs(monkeypatch):
    monkeypatch.chdir(LC_RV.parent)
    assert read_lightcone_particles('LC*', load=('pos',)).meta['files'] == [LC_RV.name]
    assert read_lightcone_healpix('*.asdf').meta['files'] == [LC_HEAL.name]


def test_wrong_product_in_a_list_raises():
    with pytest.raises(ValueError, match='different data columns'):
        read_maplogs([MAPLOG, MAPLOG2, SUBSAMPLE])


def test_non_aurora_input_raises():
    with pytest.raises(ValueError, match="'pack9' is not an Aurora"):
        read_maplogs(PACK9[0])
    with open(MAPLOG, 'rb') as f, pytest.raises(ValueError, match='by path'):
        read_maplogs(f)


def test_signatures():
    common = ['fn', 'load', 'where', 'dtype', 'nthreads', 'nthreads_io']
    for reader in (read_maplogs, read_subsamples, read_lightcone_particles):
        assert list(inspect.signature(reader).parameters) == common
    # no floating-point fields, so no dtype
    assert list(inspect.signature(read_lightcone_healpix).parameters) == [
        'fn',
        'load',
        'where',
        'nthreads',
        'nthreads_io',
    ]


def test_node_types_match_abacus():
    from abacusnbody.data import aurora

    # the #defines in Abacus's maplog.cpp
    assert (
        aurora.NODE_FORMATION,
        aurora.NODE_MERGER,
        aurora.NODE_LIGHTCONE,
        aurora.NODE_TIMESLICE,
    ) == (0, 1, 2, 3)


def test_timeslice_step_finds_the_timeslice_nodes():
    t = read_maplogs(MAPLOG, load=('node_type', 'timestep'))
    have = np.unique(t['timestep'][t['node_type'] == NODE_TIMESLICE])
    # the requested redshifts above 8 precede the first MAP in this file
    zs = [z for z in t.meta['MapLogRedshifts'] if z < 8]
    assert len(have) == len(zs) > 0
    assert np.array_equal(sorted(timeslice_step(t.meta, z) for z in zs), have)


def test_timeslice_step_takes_the_last_repeated_redshift():
    meta = read_maplogs(MAPLOG, load=[]).meta
    # a restart repeated z = 0.318651 at steps 901 and 902; 902 holds the nodes
    assert meta['Step_to_Z'][901] == meta['Step_to_Z'][902] == 0.318651
    assert timeslice_step(meta, 0.318651) == 902
    # repeats are equal only to the header's 6 decimals
    for repeat in (0.5, 0.5 + 1e-6, 0.5 - 1e-6):
        assert timeslice_step({'Step_to_Z': [1.0, repeat, 0.5, 0.2]}, 0.5) == 2
        assert timeslice_step({'Step_to_Z': [1.0, 0.5, repeat, 0.2]}, 0.5) == 2


def test_timeslice_step_final_redshift_and_stacked_meta():
    one = read_maplogs(MAPLOG, load=[]).meta
    stacked = read_maplogs([MAPLOG, MAPLOG2], load=[]).meta
    assert np.ndim(stacked['Step_to_Z']) == 2
    last = len(one['Step_to_Z']) - 1
    assert timeslice_step(one, 0.0) == timeslice_step(stacked, 0.0) == last
    assert timeslice_step(stacked, 0.318651) == 902


def test_timeslice_step_needs_a_maplog_header():
    for meta in (
        read_subsamples(SUBSAMPLE, load=[]).meta,
        read_lightcone_particles(LC_RV, load=[]).meta,
    ):
        with pytest.raises(ValueError, match='Step_to_Z'):
            timeslice_step(meta, 0.5)


def _assert_same_header(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            _assert_same_header(a[key], b[key])
        else:
            assert np.array_equal(a[key], b[key]), key


def test_read_one_header_reads_only_the_first_file(monkeypatch):
    from abacusnbody.data.aurora import _dispatch

    read = []
    real = _dispatch.read_file_info

    def spy(path):
        read.append(path)
        return real(path)

    monkeypatch.setattr(_dispatch, 'read_file_info', spy)
    header = read_one_header(MINI / 'maplogs')
    assert read == [str(MAPLOG)]
    _assert_same_header(header, read_maplogs(MAPLOG, load=[]).meta)


def test_read_one_header_takes_what_the_readers_take():
    want = read_maplogs(MAPLOG2, load=[]).meta
    for fn in (MAPLOG2, f'{MINI}/maplogs/col000/*_001.asdf', [MAPLOG2, MAPLOG]):
        _assert_same_header(read_one_header(fn), want)


def test_read_one_header_light_cones():
    header = read_one_header(LC_RV)
    assert set(header) == {'header_read', 'header_write'}
    _assert_same_header(header, read_lightcone_particles(LC_RV, load=[]).meta)
    # a step directory's first file is its HEALPix file
    assert 'HealStructLayout' in read_one_header(LC_RV.parent)['header_read']


def test_read_one_header_gives_timeslice_step_its_header():
    assert timeslice_step(read_one_header(MINI / 'maplogs'), 0.5) == 800


def test_read_one_header_rejects_other_files():
    with pytest.raises(ValueError, match='cannot read an Aurora header'):
        read_one_header(PACK9)
