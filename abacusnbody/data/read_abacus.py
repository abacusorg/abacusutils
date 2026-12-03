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

Aurora formats (maplogs, subsamples, light cones) are read by the
streaming reader in :mod:`.aurora._reader`, which unpacks chunk by
chunk. Everything else goes through asdf, with per-format
unpacking routed through a small registry (``_HANDLERS``).
"""

# TODO: generator to iterate over files
# TODO: load multiple files into concatenated table

import warnings
from os.path import basename

import numpy as np
from astropy.table import Table

from .aurora._layouts import BY_COLNAME
from .bitpacked import unpack_pids, unpack_rvint
from .pack9 import unpack_pack9

__all__ = ['read_asdf']

ASDF_DATA_KEY = 'data'
ASDF_HEADER_KEY = 'header'


_DEFAULT_LOAD = {
    'rvint': ('pos', 'vel'),
    'pack9': ('pos', 'vel'),
    'pid': ('pid',),
    'packedpid': ('pid',),
    'lightcone_particle': ('pos', 'vel', 'is_map', 'mult'),
    'timeslice_subsample': ('pos', 'vel', 'is_map', 'mult'),
    'lightcone_healpix': ('pixel', 'count'),
    'maplogs': ('pos', 'vel', 'mult', 'control'),
}
# Note: rel_vel / rel_vel_healpix are not in the defaults above. They only mean
# anything for MAPs, and a caller who wants them will ask (or pass load='all').


def read_asdf(
    fn,
    load=None,
    colname=None,
    dtype=np.float32,
    verbose=True,
    nthreads=None,
    **kwargs,
):
    """
    Read an Abacus ASDF file.  The result will be returned in an Astropy table.

    Parameters
    ----------
    fn: str
        The filename of the ASDF file to load

    load: str, list of str, or None, optional
        A list of columns to load. The default (``None``) is to load columns based on
        what's in the file. If the file contains positions and velocities, those will
        be loaded; if it contains PIDs, those will be loaded.
        The special value ``'all'`` loads every field supported by this file's format.

        For AbacusSummit formats (``rvint``, ``pack9``, ``pid``, ``packedpid``), the
        valid load keys are: ``'pos', 'vel', 'pid', 'lagr_pos', 'tagged', 'density',
        'lagr_idx', 'aux'``.

        For Aurora ``output_particle`` / ``lightcone_particle``, the valid load keys
        are: ``'pos', 'vel', 'pid', 'density', 'vel_disp', 'is_map', 'mult',
        'rel_vel', 'rel_vel_healpix'``.

        For Aurora ``lightcone_healpix``, the valid load keys are:
        ``'pixel', 'dist_bin', 'count', 'healstruct', 'voxel_id'``.

        For Aurora ``maplogs``, the valid load keys are: ``'pos', 'vel',
        'mult', 'control', 'node_type', 'timestep', 'mult_sec', 'pid',
        'density', 'vel_disp', 'length', 'rel_vel', 'rel_vel_healpix',
        'lc_label'``.

        ``rel_vel`` is a magnitude; ``rel_vel_healpix`` is the matching direction as
        an Nside=4 NEST HEALPix pixel index. The 192 unit vectors are available as
        ``table.meta['rel_vel_healpix_lookup']`` (written into the file header) or as
        ``abacusnbody.data.aurora.output_particle.rel_vel_healpix_lookup``.

    colname: str or None, optional
        The internal column name in the ASDF file to load.  Probably one of ``'rvint'``,
        ``'packedpid'``, ``'pid'``, ``'pack9'``, ``'output_particle'``,
        ``'lightcone_particle'``, ``'lightcone_healpix'``, or ``'maplogs'``.
        In most cases, the name can be automatically detected, which is the default
        behavior (``None``).

    dtype: np.dtype, optional
        The precision in which to unpack any floating
        point arrays.  Default: np.float32

    verbose: bool, optional
        Print informational messages. Default: True

    nthreads: int or None, optional
        Aurora formats only. Threads for decompressing and unpacking. Default: the
        number of CPUs available, up to 32.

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

    """
    import os

    from .aurora._reader import NotStreamable, read_file_info

    info = None
    if not isinstance(fn, (str, os.PathLike)):
        why = 'Aurora files are read by path, not from file objects'
    elif {'data_key', 'header_key'} & set(kwargs):
        why = 'data_key and header_key do not apply to Aurora files'
    else:
        try:
            info = read_file_info(fn)
        except NotStreamable as e:
            why = str(e)
    if info is None:
        return _read_asdf_file(fn, load, colname, dtype, verbose, dict(kwargs), why)
    if colname is not None and colname != info.colname:
        raise ValueError(f'{info.path} holds {info.colname!r}, not {colname!r}')
    return _read_aurora(info, load, dtype, nthreads, kwargs)


def _read_aurora(info, load, dtype, nthreads, kwargs):
    from .aurora import _reader as _aurora_reader

    layout, colname = info.layout, info.colname
    key = layout.layout_keys[colname]
    # Absent in files that predate the layout key; present-but-different is an error.
    found = info.header.get(key)
    if found is not None and found != layout.name:
        raise ValueError(
            f'{key} {found!r} in {info.path} does not match the only layout this '
            f'reader supports ({layout.name!r})'
        )

    load = _resolve_columns(colname, load, kwargs)
    fields = tuple(layout.fields) if load == 'all' else tuple(dict.fromkeys(load))
    unknown = [f for f in fields if f not in layout.fields]
    if unknown:
        raise ValueError(
            f'unknown fields {sorted(unknown)}; valid: {list(layout.fields)}'
        )

    cols, _ = _aurora_reader.read([info], fields, float_dtype=dtype, nthreads=nthreads)
    table = Table(meta=info.meta)
    for name in fields:
        table.add_column(cols[name], name=name, copy=False)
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
        raise Exception(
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
        ppd = int(round(header['ppd']))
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
