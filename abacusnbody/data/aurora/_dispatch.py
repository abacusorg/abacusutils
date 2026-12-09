"""
Internal: read Aurora files into a table. Shared by
:func:`abacusnbody.data.read_abacus.read_asdf` and the readers in
:mod:`abacusnbody.data.aurora`.
"""

import os

import numpy as np
from astropy.table import Table

from . import _reader
from ._layouts import DEFAULT_LOAD
from ._reader import NotStreamable, read_file_info, read_file_infos


def file_infos(paths, colname, nthreads):
    """Stream metadata for each file and None, or None and why the files cannot be
    streamed."""
    if not all(isinstance(p, (str, os.PathLike)) for p in paths):
        return None, 'Aurora files are read by path, not from file objects'
    try:
        first = read_file_info(paths[0])
    except NotStreamable as e:
        return None, str(e)
    try:
        infos = [first] + read_file_infos(paths[1:], nthreads) if paths[1:] else [first]
    except NotStreamable as e:
        raise ValueError(f'{e}; it has a different format than {paths[0]}') from e
    for info in infos:
        if info.colname != first.colname:
            raise ValueError(
                f'files hold different data columns: {info.path} has {info.colname!r}, '
                f'{first.path} has {first.colname!r}'
            )
    if colname is not None and colname != first.colname:
        raise ValueError(f'{first.path} holds {first.colname!r}, not {colname!r}')
    return infos, None


def read(paths, infos, multi, load, dtype, where, nthreads, nthreads_io):
    """Read ``load`` (None for the product's defaults, a field name, a list of them, or
    ``'all'``) from the files into a table."""
    layout, colname = infos[0].layout, infos[0].colname
    key = layout.layout_keys[colname]
    for info in infos:
        # Absent in files that predate the layout key; present-but-different is an error.
        found = info.header.get(key)
        if found is not None and found != layout.name:
            raise ValueError(
                f'{key} {found!r} in {info.path} does not match the only layout this '
                f'reader supports ({layout.name!r})'
            )

    if load is None:
        load = DEFAULT_LOAD[colname]
    load = (load,) if isinstance(load, str) else tuple(load)
    fields = layout.stored_fields if 'all' in load else tuple(dict.fromkeys(load))
    unknown = [f for f in fields if f not in layout.fields]
    if unknown:
        raise ValueError(
            f'unknown fields {sorted(unknown)}; valid: {list(layout.fields)}'
        )

    cols, rows = _reader.read(
        infos,
        fields,
        where=where,
        float_dtype=dtype,
        nthreads=nthreads,
        nthreads_io=nthreads_io,
    )
    if multi:
        meta = _reader.stack_headers([info.meta for info in infos])
        meta['files'] = list(paths)
        meta['file_offsets'] = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    else:
        meta = infos[0].meta
    table = Table(meta=meta)
    for name in fields:
        table.add_column(cols[name], name=name, copy=False)
    return table
