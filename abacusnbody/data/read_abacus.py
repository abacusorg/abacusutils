"""
This is an interface to read various Abacus file formats,
like ASDF, pack9, and RVint.

For particle-oriented access to the data, one can use
this interface.  For halo-oriented access (e.g. associating
halo particles with their host halo), one should use the
relevant halo module (like :mod:`abacusnbody.data.compaso_halo_catalog`).

The decoding of the binary formats is generally contained
in other modules (e.g. bitpacked); this interface mainly
deals with the container formats and high-level logic of
file names, Astropy tables, etc.

Aurora formats (maplogs, subsamples, light cones) have their own
readers in :mod:`abacusnbody.data.aurora`, and :func:`read_asdf` reads
them too. Both use the streaming reader in
:mod:`.aurora._reader`, which filters and unpacks chunk by chunk.
Everything else goes through asdf, with per-format unpacking routed
through a small registry (``_HANDLERS``).
"""

# TODO: generator to iterate over files

import warnings
from os.path import basename

import numpy as np
from astropy.table import Table

from .aurora._layouts import BY_COLNAME
from .aurora._layouts import DEFAULT_LOAD as _AURORA_DEFAULT_LOAD
from .bitpacked import unpack_pids, unpack_rvint
from .pack9 import unpack_pack9

__all__ = ['read_asdf']

ASDF_DATA_KEY = 'data'
ASDF_HEADER_KEY = 'header'
# keyword arguments accepted besides the named parameters: asdf-level overrides, the pid
# format's ppd, and the deprecated load_pos/load_vel
_EXTRA_KWARGS = {'data_key', 'header_key', 'ppd', 'load_pos', 'load_vel'}


_DEFAULT_LOAD = {
    'rvint': ('pos', 'vel'),
    'pack9': ('pos', 'vel'),
    'pid': ('pid',),
    'packedpid': ('pid',),
    **_AURORA_DEFAULT_LOAD,
}


def read_asdf(
    fn,
    load=None,
    colname=None,
    dtype=np.float32,
    verbose=True,
    where=None,
    nthreads=None,
    nthreads_io=None,
    **kwargs,
):
    """
    Read one or more Abacus ASDF files.  The result will be returned in an Astropy table.

    For the AbacusAurora products, :mod:`abacusnbody.data.aurora` has a reader for
    each, which is the recommended way to read them. ``read_asdf`` reads Aurora files
    too, with the same ``load``, ``where``, ``nthreads`` and ``nthreads_io``.

    Parameters
    ----------
    fn: str, path, or list of them
        The file(s) to load. A string containing ``*``, ``?``, or ``[`` is a glob
        pattern (not recursive). A directory means the ``*.asdf`` files directly inside
        it or, if it has none, those in its subdirectories, so a simulation's
        ``maplogs/`` reads every ``col*/``. A list may mix files, directories, and
        patterns, and a pattern may match directories. Several files are read
        concurrently and concatenated in sorted order (lists keep their own order). All
        files must hold the same data column.

    load: str, list of str, or None, optional
        A list of columns to load. The default (``None``) is to load columns based on
        what's in the file. If the file contains positions and velocities, those will
        be loaded; if it contains PIDs, those will be loaded.
        The special value ``'all'`` loads every field stored by this file's format.

        For AbacusSummit formats (``rvint``, ``pack9``, ``pid``, ``packedpid``), the
        valid load keys are: ``'pos', 'vel', 'pid', 'lagr_pos', 'tagged', 'density',
        'lagr_idx', 'aux'``.

        For Aurora formats, the fields are listed with each reader in
        :mod:`abacusnbody.data.aurora`.

    colname: str or None, optional
        The internal column name in the ASDF file to load.  Probably one of ``'rvint'``,
        ``'packedpid'``, ``'pid'``, ``'pack9'``, ``'timeslice_subsample'``,
        ``'lightcone_particle'``, ``'lightcone_healpix'``, or ``'maplogs'``.
        In most cases, the name can be automatically detected, which is the default
        behavior (``None``).

    dtype: np.dtype, optional
        The precision in which to unpack any floating
        point arrays.  Default: np.float32

    verbose: bool, optional
        Print informational messages. Default: True

    where: callable or None, optional
        Aurora formats only. Keep only the rows for which this function of field names
        returns true; see :ref:`aurora:Selecting rows`.

    nthreads: int or None, optional
        Aurora formats only. Threads for decompressing, filtering and unpacking.
        Default: the number of CPUs available, up to 32.

    nthreads_io: int or None, optional
        Aurora formats only. Threads reading the files, which is also the number of
        files read at once. Default: ``nthreads``.

    Returns
    -------
    table: astropy.Table
        A table whose columns contain the particle
        data from the ASDF file.  The ``meta`` field
        of the table contains the header.  For files
        with a single top-level ``header`` section
        (AbacusSummit), ``meta`` is that section
        flattened. For files with multiple ``header*``
        sections (Aurora), ``meta`` is a dict-of-dicts
        keyed by section name (e.g. ``'header_read'``,
        ``'header_write'``).

        When ``fn`` names several files, the headers are stacked key by key: numeric
        values become arrays with one entry per file (masked where a file lacks the
        key), and other values become lists (``None`` where missing).
        ``meta['files']`` lists the files, and rows ``file_offsets[i]`` up to
        ``file_offsets[i + 1]`` of the table come from file ``i``, where
        ``file_offsets = meta['file_offsets']``.
    """
    from .aurora import _dispatch
    from .aurora import _reader as _aurora_reader

    unknown = sorted(set(kwargs) - _EXTRA_KWARGS)
    if unknown:
        raise TypeError(
            f'read_asdf() got unexpected keyword arguments: {", ".join(unknown)}'
        )
    paths, multi = _aurora_reader.resolve_paths(fn)

    # explicit asdf-level keys ask for the generic asdf path
    infos, why = None, 'data_key and header_key do not apply to Aurora files'
    if not ({'data_key', 'header_key'} & set(kwargs)):
        infos, why = _dispatch.file_infos(paths, colname, nthreads_io or nthreads)
    if infos is not None:
        load = _resolve_columns(infos[0].colname, load, kwargs)
        return _dispatch.read(
            paths, infos, multi, load, dtype, where, nthreads, nthreads_io
        )

    if where is not None:
        raise ValueError(
            '`where` is only supported for Aurora formats (maplogs, subsamples, light '
            'cones) stored as a single bsc2 block'
        )
    tables = [
        _read_asdf_file(p, load, colname, dtype, verbose, dict(kwargs), why)
        for p in paths
    ]
    if not multi:
        return tables[0]

    from astropy.table import vstack

    metas = [t.meta for t in tables]
    rows = [len(t) for t in tables]
    for t in tables:
        t.meta = {}
    table = vstack(tables, join_type='exact')
    table.meta = _aurora_reader.stack_headers(metas)
    table.meta['files'] = list(paths)
    table.meta['file_offsets'] = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    return table


def _read_asdf_file(fn, load, colname, dtype, verbose, kwargs, why):
    """Read one file through asdf: AbacusSummit formats. Aurora data is an error that
    reports ``why`` the streaming reader could not read the file."""
    import asdf

    try:
        import asdf._compression as asdf_compression
    except ImportError:
        import asdf.compression as asdf_compression

    try:
        asdf_compression.validate('blsc')
    except Exception as e:
        raise RuntimeError(
            "Abacus ASDF extension not properly loaded! \
                        Try reinstalling abacusutils: `pip install 'abacusutils>=1'`, \
                        or updating ASDF: `pip install 'asdf>=2.8'`"
        ) from e

    data_key = kwargs.get('data_key', ASDF_DATA_KEY)
    # `header_key` is honored explicitly for back-compat; otherwise we scan for `header*`
    header_key = kwargs.pop('header_key', None)

    with asdf.open(fn, lazy_load=True, memmap=False) as af:
        if colname is None:
            _colnames = list(_DEFAULT_LOAD.keys())
            for cn in _colnames:
                if cn in af.tree[data_key]:
                    if colname is not None:
                        raise ValueError(
                            f'More than one key of {_colnames} found in asdf file {fn}. Need to specify colname!'
                        )
                    colname = cn
            if colname is None:
                raise ValueError(
                    f'Could not find any of {_colnames} in asdf file {fn}. Need to specify colname!'
                )
        elif colname not in af.tree[data_key]:
            held = [cn for cn in _DEFAULT_LOAD if cn in af.tree[data_key]]
            if held:
                raise ValueError(f'{fn} holds {held[0]!r}, not {colname!r}')
            raise ValueError(f'{fn} has no {colname!r} data column')

        if colname in BY_COLNAME:
            raise ValueError(
                f'cannot read {colname!r} data: {why}; asdf.open can still read the '
                'raw records'
            )

        # determine what fields to unpack
        load = _resolve_columns(colname, load, kwargs)

        if header_key is not None:
            meta = af.tree[header_key]
            header = meta
        else:
            meta, header = _gather_headers(af.tree)

        data = af.tree[data_key][colname]

        # determine subsample fraction and add to header (Summit-only)
        OutputType = header.get('OutputType', None)
        if OutputType == 'LightCone' and header.get('SimSet') == 'AbacusSummit':
            SubsampleFraction = (
                header['ParticleSubsampleA'] + header['ParticleSubsampleB']
            )
            header['SubsampleFraction'] = SubsampleFraction
            if verbose:
                print(
                    f'Loading "{basename(fn)}", which contains the A and B subsamples ({int(SubsampleFraction * 100):d}% total)'
                )

        handler = _HANDLERS[colname]
        handler_kwargs = {k: kwargs[k] for k in ('ppd',) if k in kwargs}
        cols, nread = handler(
            data, header, load, dtype, colname=colname, **handler_kwargs
        )

        table = Table(meta=meta)
        for name, col in cols.items():
            table.add_column(col, name=name, copy=False)

    table = table[:nread]  # truncate to amount actually read
    # TODO: could drop some memory here

    return table


def _gather_headers(tree):
    """
    Collect top-level ``header*`` sections from an ASDF tree.

    Returns
    -------
    meta : dict
        Value to use as ``table.meta``. Exactly one section → that section's dict
        (flat, matching the legacy single-``header`` behavior). Multiple sections
        → a dict mapping section name to section (nested).
    header : dict
        Flat dict for field lookup by handlers. Same object as ``meta`` when there
        is a single section (so mutations propagate). For multiple sections this
        is a fresh union of the sections, first-match-wins on conflict.
    """
    sections = {k: v for k, v in tree.items() if k.startswith('header')}
    if len(sections) == 1:
        section = next(iter(sections.values()))
        return section, section
    union = {}
    for section in sections.values():
        for k, v in section.items():
            union.setdefault(k, v)
    return sections, union


def _handle_rvint(data, header, load, dtype, **_unused):
    if load == 'all':
        load = ('pos', 'vel')
    cols = {}
    if 'pos' in load:
        cols['pos'] = np.empty((len(data), 3), dtype=dtype)
    if 'vel' in load:
        cols['vel'] = np.empty((len(data), 3), dtype=dtype)
    posout = cols.get('pos', False)
    velout = cols.get('vel', False)
    npos, nvel = unpack_rvint(
        data, header['BoxSize'], float_dtype=dtype, posout=posout, velout=velout
    )
    return cols, max(npos, nvel)


def _handle_pack9(data, header, load, dtype, **_unused):
    if load == 'all':
        load = ('pos', 'vel')
    cols = {}
    if 'pos' in load:
        cols['pos'] = np.empty((len(data), 3), dtype=dtype)
    if 'vel' in load:
        cols['vel'] = np.empty((len(data), 3), dtype=dtype)
    posout = cols.get('pos', False)
    velout = cols.get('vel', False)
    npos, nvel = unpack_pack9(
        data,
        header['BoxSize'],
        header['VelZSpace_to_kms'],
        float_dtype=dtype,
        posout=posout,
        velout=velout,
    )
    return cols, max(npos, nvel)


def _handle_pid(data, header, load, dtype, *, ppd=None, **_unused):
    if load == 'all':
        load = ('pid', 'lagr_pos', 'tagged', 'density', 'lagr_idx', 'aux')
    if ppd is None:
        ppd = round(float(header['ppd']))
    pid_kwargs = {
        k: (k in load) for k in ('pid', 'lagr_pos', 'tagged', 'density', 'lagr_idx')
    }
    cols = unpack_pids(
        data, box=header['BoxSize'], ppd=ppd, float_dtype=dtype, **pid_kwargs
    )
    if 'aux' in load:
        cols['aux'] = data
    return cols, len(data)


_HANDLERS = {
    'rvint': _handle_rvint,
    'pack9': _handle_pack9,
    'pid': _handle_pid,
    'packedpid': _handle_pid,
}


def _resolve_columns(colname, load, kwargs):
    """Figure out what columns to read. `colname` is the data column in the file,
    `load` is the tuple of strings, `kwargs` might have deprecated load_pos/vel"""

    if type(load) is str:
        load = (load,)

    load_pos = kwargs.pop('load_pos', None)
    load_vel = kwargs.pop('load_vel', None)
    if load_pos is not None or load_vel is not None:
        if load is None:
            warnings.warn(
                '`load_pos` and `load_vel` are deprecated; use '
                '`load=("pos","vel")` instead.',
                FutureWarning,
            )
            load = []
            if load_pos or (load_pos is None and load_vel is False):
                load += ['pos']
            if load_vel or (load_vel is None and load_pos is False):
                load += ['vel']
        else:
            warnings.warn(
                '`load` and deprecated `load_pos` or `load_vel` specified. '
                'Ignoring deprecated parameters.'
            )

    if load is None:
        load = _DEFAULT_LOAD[colname]
    load = tuple(load)
    if 'all' in load:
        return 'all'
    return load
