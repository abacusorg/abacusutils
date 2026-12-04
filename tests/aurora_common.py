"""
Shared paths and helpers for the Aurora reader tests.

The files in `Mini_Aurora/` are cut from a real simulation and laid out like the Abacus
C++ writer's output (see `Mini_Aurora/make_mini_aurora.py`). Results are checked against
`aurora_reference`, the NumPy decoders the generated kernels replaced, applied to records
read through asdf.
"""

from pathlib import Path

import asdf
import numpy as np

import aurora_reference as ref

from abacusnbody.data import _aurora_codegen

MINI = Path(__file__).parent / 'Mini_Aurora'
MAPLOG = MINI / 'maplogs/col000/maplog_z0.00_000_000.asdf'
MAPLOG2 = MINI / 'maplogs/col000/maplog_z0.00_000_001.asdf'
SUBSAMPLE = MINI / 'subsamples/z0.500/col000/particles_subP8_z0.500_000_000.asdf'
LC_RV = MINI / 'lightcone/Step0657/LC00_0657_00_rv.asdf'
LC_RV2 = MINI / 'lightcone/Step0658/LC00_0658_00_rv.asdf'
LC_HEAL = MINI / 'lightcone/Step0657/LC00_0657_00_heal.asdf'
FILES = [MAPLOG, MAPLOG2, SUBSAMPLE, LC_RV, LC_RV2, LC_HEAL]
PACK9 = sorted(
    (Path(__file__).parent / 'Mini_N64_L32/slices/z0.000/field_pack9').glob('*.asdf')
)


def raw_and_header(path):
    """Records and merged header, read through asdf, independent of the new reader."""
    with asdf.open(path, lazy_load=False, memmap=False) as af:
        ((colname, data),) = af.tree['data'].items()
        header = {}
        for k in af.tree:
            if k.startswith('header'):
                for kk, vv in af.tree[k].items():
                    header.setdefault(
                        kk, np.asarray(vv) if hasattr(vv, 'shape') else vv
                    )
        return colname, np.asarray(data), header


def reference_columns(path):
    colname, raw, header = raw_and_header(path)
    if colname == 'maplogs':
        return colname, ref.maplog(raw, header['Step_to_Z']), header
    return colname, ref.BY_COLNAME[colname](raw), header


def assert_column(got, want, name=''):
    got = np.asarray(got)
    assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    assert np.array_equal(got, want, equal_nan=want.dtype.kind == 'f'), name


def decode(layout, records, fields=None, float_dtype=np.float32):
    """Decode ``(N, nwords)`` records with the generated kernel for ``fields``."""
    w = np.ascontiguousarray(records).view(np.uint32).reshape(-1, layout.nwords)
    fields = layout.stored_fields if fields is None else fields
    out = {
        f: np.empty(layout.field_shape(f, len(w)), layout.field_dtype(f, float_dtype))
        for f in fields
    }
    _aurora_codegen.decoder(layout, [f for f in layout.fields if f in fields])(w, out)
    return out


def random_records(nwords, n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2**32, size=(n, nwords), dtype=np.uint32)
