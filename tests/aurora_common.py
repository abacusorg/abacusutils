"""
Shared helpers for the Aurora reader tests.
"""

import numpy as np

from abacusnbody.data import _aurora_codegen


def assert_column(got, want, name=''):
    got = np.asarray(got)
    assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    assert np.array_equal(got, want, equal_nan=want.dtype.kind == 'f'), name


def decode(layout, records, fields=None, float_dtype=np.float32):
    """Decode ``(N, nwords)`` records with the generated kernel for ``fields``."""
    w = np.ascontiguousarray(records).view(np.uint32).reshape(-1, layout.nwords)
    fields = list(layout.fields) if fields is None else fields
    out = {
        f: np.empty(layout.field_shape(f, len(w)), layout.field_dtype(f, float_dtype))
        for f in fields
    }
    _aurora_codegen.decoder(layout, [f for f in layout.fields if f in fields])(w, out)
    return out


def random_records(nwords, n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2**32, size=(n, nwords), dtype=np.uint32)
