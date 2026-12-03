"""
Tests for the per-product Aurora readers in `abacusnbody.data.aurora`.
"""

import inspect

import numpy as np
import pytest

from abacusnbody.data import read_asdf
from abacusnbody.data.aurora import (
    read_lightcone_healpix,
    read_lightcone_particles,
    read_maplogs,
    read_subsamples,
)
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


def test_common_constants_are_reexported():
    from abacusnbody.data import aurora
    from abacusnbody.data.aurora import maplog, output_particle

    assert aurora.NODE_TIMESLICE == maplog.NODE_TIMESLICE
    assert aurora.rel_vel_healpix_lookup is output_particle.rel_vel_healpix_lookup
