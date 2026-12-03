"""
Tests for `where`: functions of field names compiled by Numba into row filters that run
on the packed records, and the NumPy fallback.
"""

import inspect
import warnings

import numpy as np
import pytest

from abacusnbody.data import read_asdf
from abacusnbody.data.aurora._layouts import BY_COLNAME
from abacusnbody.data.aurora.maplog import NODE_FORMATION, NODE_TIMESLICE
from aurora_common import (
    LC_HEAL,
    LC_RV,
    LC_RV2,
    MAPLOG,
    MAPLOG2,
    PACK9,
    SUBSAMPLE,
    assert_column,
    reference_columns,
)


def predicate_args(layout, pred, cols):
    """The arguments `pred` would receive, as reference arrays, one entry per record."""
    args = {}
    for name in inspect.signature(pred).parameters:
        field, comp = layout.components[name]
        args[name] = cols[field] if cols[field].ndim == 1 else cols[field][:, comp]
    return args


_CX, _CY, _CZ = np.float32(-362.0), np.float32(604.0), np.float32(-244.0)

_R2 = np.float32(150.0**2)

WHERE_CASES = [
    (
        MAPLOG,
        lambda node_type, timestep: (node_type == NODE_TIMESLICE) & (timestep == 1042),
    ),
    (
        MAPLOG,
        lambda node_type, timestep, mult: (
            (node_type == NODE_TIMESLICE) & (timestep >= 1000) & (mult >= 30)
        ),
    ),
    (MAPLOG, lambda x, y, z: (x - _CX) ** 2 + (y - _CY) ** 2 + (z - _CZ) ** 2 < _R2),
    (
        MAPLOG,
        lambda redshift, node_type: (redshift < 0.2) & (node_type != NODE_FORMATION),
    ),
    (MAPLOG, lambda pid_i, node_type: (node_type == NODE_FORMATION) & (pid_i > 10)),
    (MAPLOG, lambda mult_sec: mult_sec > 0),
    (SUBSAMPLE, lambda is_map, mult: is_map & (mult >= 50)),
    (
        SUBSAMPLE,
        lambda is_map, vx, vy, vz: ~is_map & (vx * vx + vy * vy + vz * vz > 1e5),
    ),
    (LC_RV, lambda is_map: ~is_map),
    (LC_RV, lambda density, vel_disp: (density > 100) | (vel_disp > 300)),
    (LC_HEAL, lambda count: count >= 2),
    (LC_HEAL, lambda pixel, dist_bin: ((pixel >> 30) == 1) & (dist_bin < 340)),
]


@pytest.mark.parametrize(
    'path, pred', WHERE_CASES, ids=lambda x: getattr(x, 'name', None)
)
def test_where_matches_reference(path, pred):
    colname, want, _ = reference_columns(path)
    layout = BY_COLNAME[colname]
    mask = np.asarray(pred(**predicate_args(layout, pred, want)))
    assert 0 < mask.sum() < len(mask), 'pick a predicate that keeps some rows, not all'
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # these must take the compiled path
        t = read_asdf(path, load='all', where=pred)
    assert len(t) == mask.sum()
    for name in layout.stored_fields:
        assert_column(t[name], want[name][mask], name)


def test_where_fields_need_not_be_loaded():
    _, want, _ = reference_columns(MAPLOG)
    t = read_asdf(
        MAPLOG,
        load=('pos',),
        where=lambda node_type, timestep: (
            (node_type == NODE_TIMESLICE) & (timestep == 991)
        ),
    )
    mask = (want['node_type'] == NODE_TIMESLICE) & (want['timestep'] == 991)
    assert t.colnames == ['pos']
    assert_column(t['pos'], want['pos'][mask])


def test_where_closure_over_local_variable():
    _, want, _ = reference_columns(SUBSAMPLE)
    for mmin in (20, 200):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            t = read_asdf(SUBSAMPLE, load=('mult',), where=lambda mult: mult >= mmin)
        assert_column(t['mult'], want['mult'][want['mult'] >= mmin])


def test_where_selects_nothing():
    t = read_asdf(LC_RV, load=('pos', 'mult'), where=lambda mult: mult < 0)
    assert len(t) == 0
    assert t['pos'].shape == (0, 3) and t['pos'].dtype == np.float32
    assert t['mult'].dtype == np.int32


def test_where_division_by_zero():
    _, want, _ = reference_columns(MAPLOG)
    with np.errstate(divide='ignore', invalid='ignore'):
        mask = want['density'] / want['vel_disp'] > 2
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = read_asdf(
            MAPLOG,
            load=('mult',),
            where=lambda density, vel_disp: density / vel_disp > 2,
        )
    assert 0 < mask.sum() and len(t) == mask.sum()
    assert_column(t['mult'], want['mult'][mask])


def test_where_integer_fields_take_bitwise_ops():
    _, want, _ = reference_columns(MAPLOG)
    mask = (want['node_type'] == NODE_FORMATION) & ((want['pid'][:, 2] & 3) == 1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = read_asdf(
            MAPLOG,
            load=('pid',),
            where=lambda node_type, pid_k: (
                (node_type == NODE_FORMATION) & ((pid_k & 3) == 1)
            ),
        )
        s = read_asdf(SUBSAMPLE, load=('mult',), where=lambda mult: (mult & 1) == 1)
    assert 0 < mask.sum() and len(t) == mask.sum()
    assert_column(t['pid'], want['pid'][mask])
    assert len(s) and (np.asarray(s['mult']) % 2 == 1).all()
    with pytest.raises(ValueError, match='unknown fields'):
        read_asdf(LC_HEAL, where=lambda healstruct: healstruct > 0)


def test_where_multiple_files():
    pred = lambda node_type, mult: (node_type == NODE_TIMESLICE) & (mult > 25)  # noqa: E731
    load = ('pos', 'mult', 'timestep')
    parts = [read_asdf(p, load=load, where=pred) for p in (MAPLOG, MAPLOG2)]
    t = read_asdf([MAPLOG, MAPLOG2], load=load, where=pred)
    for name in load:
        assert_column(
            t[name], np.concatenate([np.asarray(p[name]) for p in parts]), name
        )
    assert t.meta['files'] == [str(MAPLOG), str(MAPLOG2)]
    assert np.array_equal(
        t.meta['file_offsets'], [0, len(parts[0]), len(parts[0]) + len(parts[1])]
    )


def test_where_nthreads_does_not_change_results():
    pred = lambda is_map, mult: ~is_map | (mult > 20)  # noqa: E731
    a = read_asdf([LC_RV, LC_RV2], load='all', where=pred, nthreads=1)
    b = read_asdf([LC_RV, LC_RV2], load='all', where=pred, nthreads=4)
    for name in a.colnames:
        assert_column(b[name], np.asarray(a[name]), name)


def _py_gt(a, b):
    # a plain Python function: Numba cannot call it, NumPy can
    return a > b


def test_where_falls_back_to_numpy():
    want = read_asdf(SUBSAMPLE, load=('pos', 'mult'), where=lambda mult: mult > 30)
    with pytest.warns(UserWarning, match='Numba could not compile'):
        got = read_asdf(
            SUBSAMPLE, load=('pos', 'mult'), where=lambda mult: _py_gt(mult, 30)
        )
    assert len(got) == len(want) > 0
    for name in ('pos', 'mult'):
        assert_column(got[name], np.asarray(want[name]), name)


def _gt_with_import(mult):
    import operator

    return operator.gt(mult, 30)


def test_where_with_unsupported_bytecode_falls_back_to_numpy():
    # Numba rejects the import with UnsupportedBytecodeError, which is not a NumbaError
    want = read_asdf(SUBSAMPLE, load=('mult',), where=lambda mult: mult > 30)
    with pytest.warns(UserWarning, match='Numba could not compile'):
        got = read_asdf(SUBSAMPLE, load=('mult',), where=_gt_with_import)
    assert len(got) == len(want) > 0
    assert_column(got['mult'], np.asarray(want['mult']))


def _py_eq(a, b):
    return a == b


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('compiled', [True, False], ids=['numba', 'numpy'])
def test_where_redshift_has_the_column_precision(dtype, compiled):
    # a value taken from the loaded column selects exactly the rows that hold it
    z = np.asarray(read_asdf(MAPLOG, load=('redshift',), dtype=dtype)['redshift'])
    zcut = np.sort(z)[len(z) // 2]
    if compiled:
        pred = lambda redshift: redshift == zcut  # noqa: E731
    else:
        pred = lambda redshift: _py_eq(redshift, zcut)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter('error' if compiled else 'ignore')
        got = read_asdf(MAPLOG, load=('redshift',), where=pred, dtype=dtype)
    assert 0 < len(got) == (z == zcut).sum()


def test_where_compares_float32_with_python_floats_in_float64():
    # the difference from NumPy that the `where` docstring describes, and its remedy
    _, want, header = reference_columns(MAPLOG)
    z = want['redshift']
    s2z = np.asarray(header['Step_to_Z'], np.float64)
    # a step redshift that float32 rounds up, so `> c` depends on the precision
    c = next(float(v) for v in s2z[np.unique(want['timestep'])] if np.float32(v) > v)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        wide = read_asdf(
            MAPLOG, load=('redshift',), where=lambda redshift: redshift > c
        )
        narrow = read_asdf(
            MAPLOG, load=('redshift',), where=lambda redshift: redshift > np.float32(c)
        )
    assert len(wide) == (z.astype(np.float64) > c).sum()
    assert len(narrow) == (z > c).sum() < len(wide)


class _Callable:
    def __call__(self, mult):
        return mult > 30


def test_where_callable_kinds():
    import numba

    want = np.asarray(
        read_asdf(SUBSAMPLE, load=('mult',), where=lambda mult: mult > 30)['mult']
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        jitted = read_asdf(
            SUBSAMPLE, load=('mult',), where=numba.njit(lambda mult: mult > 30)
        )
    assert_column(jitted['mult'], want)
    for pred in (lambda mult, /: _py_gt(mult, 30), _Callable()):
        with pytest.warns(UserWarning, match='Numba could not compile'):
            got = read_asdf(SUBSAMPLE, load=('mult',), where=pred)
        assert_column(got['mult'], want)


def _py_scalar(_):
    return True


def test_where_errors():
    with pytest.raises(ValueError, match='unknown fields'):
        read_asdf(MAPLOG, where=lambda mass: mass > 0)
    with pytest.raises(TypeError):
        read_asdf(MAPLOG, where=lambda *a: True)
    with pytest.raises(TypeError):
        read_asdf(MAPLOG, where=lambda: True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='one boolean per record'):
            read_asdf(MAPLOG, where=lambda mult: _py_scalar(mult))
    with pytest.raises(ValueError, match='only supported for Aurora'):
        read_asdf(PACK9[0], where=lambda x: x > 0)
