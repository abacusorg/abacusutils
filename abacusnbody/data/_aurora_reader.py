"""
Internal: run the generated Aurora decoders (:mod:`._aurora_codegen`) over records.
"""

import numpy as np

from . import _aurora_codegen as codegen
from ._aurora_layouts import FLOAT

__all__ = ['unpack']

_KERNEL_DTYPES = {np.dtype(t) for t in (np.bool_, np.float32, np.float64)} | {
    np.dtype(f'{k}int{b}') for k in ('', 'u') for b in (8, 16, 32, 64)
}


def _writable(dtype):
    """Whether the generated kernels can store into this dtype."""
    return np.dtype(dtype) in _KERNEL_DTYPES


def unpack(layout, data, fields=None, float_dtype=np.float32):
    """Decode ``fields`` (default: all) of an in-memory array of records, as asdf hands
    them over: ``(N, nwords)`` words, bytes, or one integer per record."""
    arr = np.ascontiguousarray(data)
    if arr.dtype.itemsize == 4 * layout.nwords:  # one record per element, e.g. uint64
        arr = arr.reshape(-1)
    w = arr.view(np.uint32)
    if w.ndim == 1:
        if w.size % layout.nwords:
            raise ValueError(
                f'flat input of {w.size} uint32 words is not a whole number of '
                f'{layout.nwords}-word records'
            )
        w = w.reshape(-1, layout.nwords)
    if w.ndim != 2 or w.shape[1] != layout.nwords:
        raise ValueError(
            f'expected (N, {layout.nwords}) uint32 or (N, {4 * layout.nwords}) uint8 records; '
            f'got shape {w.shape} after reinterpretation as uint32'
        )
    fields = list(layout.fields) if fields is None else list(fields)
    unknown = sorted(set(fields) - set(layout.fields))
    if unknown:
        raise ValueError(f'unknown fields {unknown}; valid: {list(layout.fields)}')

    n = len(w)
    kernel_float = float_dtype if _writable(float_dtype) else np.float32
    out = {
        f: np.empty(layout.field_shape(f, n), layout.field_dtype(f, kernel_float))
        for f in fields
    }
    if not out:
        return out
    codegen.decoder(layout, [f for f in layout.fields if f in out])(w, out)
    if kernel_float is not float_dtype:
        for f in out:
            if layout.fields[f].dtype is FLOAT:
                out[f] = out[f].astype(float_dtype)
    return out
