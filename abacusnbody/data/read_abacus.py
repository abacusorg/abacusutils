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
readers (:func:`read_maplogs`, :func:`read_subsamples`,
:func:`read_lightcone_particles`, :func:`read_lightcone_healpix`), and
:func:`read_asdf` reads them too. Both use the streaming reader in
:mod:`._aurora_reader`, which filters and unpacks chunk by chunk.
Everything else goes through asdf, with per-format unpacking routed
through a small registry (``_HANDLERS``).
"""

# TODO: generator to iterate over files

import warnings
from os.path import basename

import numpy as np
from astropy.table import Table

from ._aurora_layouts import BY_COLNAME
from .bitpacked import unpack_pids, unpack_rvint
from .pack9 import unpack_pack9

__all__ = [
    'read_asdf',
    'read_maplogs',
    'read_subsamples',
    'read_lightcone_particles',
    'read_lightcone_healpix',
]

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
    where=None,
    nthreads=None,
    nthreads_io=None,
    **kwargs,
):
    """
    Read one or more Abacus ASDF files.  The result will be returned in an Astropy table.

    Aurora files can also be read with :func:`read_maplogs`, :func:`read_subsamples`,
    :func:`read_lightcone_particles`, and :func:`read_lightcone_healpix`, which take
    only the arguments that apply to each and check that the files hold that product.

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

        For Aurora ``timeslice_subsample`` / ``lightcone_particle``, the valid load keys
        are: ``'pos', 'vel', 'pid', 'density', 'vel_disp', 'is_map', 'mult',
        'rel_vel', 'rel_vel_healpix'``.

        For Aurora ``lightcone_healpix``, the valid load keys are:
        ``'pixel', 'dist_bin', 'count', 'healstruct', 'voxel_id'``.

        For Aurora ``maplogs``, the valid load keys are: ``'pos', 'vel',
        'mult', 'control', 'node_type', 'timestep', 'mult_sec', 'pid',
        'density', 'vel_disp', 'length', 'rel_vel', 'rel_vel_healpix',
        'lc_label'``, plus ``'redshift'``: the redshift at the start of each node's
        timestep, from the header's ``Step_to_Z`` (not included in ``'all'``).

        ``rel_vel`` is a magnitude; ``rel_vel_healpix`` is the matching direction as
        an Nside=4 NEST HEALPix pixel index. The 192 unit vectors are available as
        ``table.meta['rel_vel_healpix_lookup']`` (written into the file header) or as
        ``abacusnbody.data.output_particle.rel_vel_healpix_lookup``.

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
        Aurora formats only. Keep only the rows for which this function returns true.
        Its parameter names choose the fields it sees, with vector fields split into
        components: ``x, y, z`` (``pos``), ``vx, vy, vz`` (``vel``), and
        ``pid_i, pid_j, pid_k`` (``pid``); maplogs also offer ``redshift``. It is
        called once per row with scalar arguments, compiled by Numba, and applied to
        the packed data before anything is unpacked, so fields used only for the
        selection need not be in ``load``. For example::

            from abacusnbody.data.maplog import NODE_TIMESLICE

            where = lambda node_type, timestep, mult: (
                (node_type == NODE_TIMESLICE) & (timestep == 800) & (mult >= 200)
            )

        Use ``&``, ``|``, ``~``, comparisons, and arithmetic (division by zero gives
        inf or nan, as in NumPy); variables it refers to are frozen when it is
        compiled, and helper functions it calls must be decorated with
        ``numba.njit``. If Numba cannot compile it, a warning is issued and it is
        evaluated on NumPy arrays instead, which is slower. HEALPix files offer
        ``pixel``, ``dist_bin``, ``count`` and ``voxel_id``, but not ``healstruct``.

    nthreads: int or None, optional
        Aurora formats only. Threads for decompressing, filtering and unpacking.
        Default: the number of CPUs available, up to 32.

    nthreads_io: int or None, optional
        Aurora formats only. Threads reading the files, which is also the number of
        files read at once. Default: the same as ``nthreads``.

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
    from . import _aurora_reader

    unknown = sorted(set(kwargs) - _EXTRA_KWARGS)
    if unknown:
        raise TypeError(
            f'read_asdf() got unexpected keyword arguments: {", ".join(unknown)}'
        )
    paths, multi = _aurora_reader.resolve_paths(fn)

    # explicit asdf-level keys ask for the generic asdf path
    infos, why = None, 'data_key and header_key do not apply to Aurora files'
    if not ({'data_key', 'header_key'} & set(kwargs)):
        infos, why = _aurora_file_infos(paths, colname, nthreads_io or nthreads)
    if infos is not None:
        return _read_aurora(
            paths, infos, multi, load, dtype, where, nthreads, nthreads_io, kwargs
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


def read_maplogs(
    fn, load=None, where=None, dtype=np.float32, nthreads=None, nthreads_io=None
):
    """
    Read Aurora MAP logs into an Astropy table.

    A MAP log holds one ``MapNode`` record per event in the life of a MAP: its
    formation, a merger, a light cone crossing, or a timeslice output. ``node_type``
    tells them apart (compare it with the ``NODE_*`` constants in
    :mod:`abacusnbody.data.maplog`), and fields that do not apply to a node are zero.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``maplogs`` file, a directory of them, a glob pattern, or a list of these.
        Several files are read concurrently and concatenated (see :func:`read_asdf`).

    load: str, list of str, or None, optional
        The fields to load, or ``'all'`` for every field but ``redshift``. Default:
        ``('pos', 'vel', 'mult', 'control')``.

        - ``pos``, ``vel``: position (Mpc/h) and velocity (km/s), shape (N, 3)
        - ``mult``: multiplicity
        - ``control``: the raw control word, which holds ``node_type`` and ``timestep``
        - ``node_type``, ``timestep``
        - ``mult_sec``: multiplicity of the secondary (merger nodes)
        - ``pid``: Lagrangian index, shape (N, 3) (formation nodes)
        - ``density``, ``vel_disp`` (all but formation nodes)
        - ``length``, ``rel_vel``, ``rel_vel_healpix`` (light cone and timeslice nodes)
        - ``lc_label`` (light cone nodes)
        - ``redshift``: the redshift at the start of the node's timestep

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above, with ``pos``, ``vel`` and ``pid``
        split into ``x, y, z``, ``vx, vy, vz`` and ``pid_i, pid_j, pid_k``. It is
        compiled by Numba and applied before unpacking; see :func:`read_asdf` for
        what it may contain. For example, the MAPs of at least 200 particles in the
        timeslice at step 800::

            from abacusnbody.data.maplog import NODE_TIMESLICE

            t = read_maplogs(
                fn,
                where=lambda node_type, timestep, mult: (
                    (node_type == NODE_TIMESLICE) & (timestep == 800) & (mult >= 200)
                ),
            )

    dtype: np.dtype, optional
        The precision of floating-point fields. Default: ``np.float32``.

    nthreads: int or None, optional
        Threads for decompressing, filtering and unpacking. Default: the number of
        CPUs available, up to 32.

    nthreads_io: int or None, optional
        Threads reading the files, which is also the number of files read at once.
        Default: the same as ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :func:`read_asdf` for how the headers of
        several files are stacked.
    """
    return _read_product('maplogs', fn, load, where, dtype, nthreads, nthreads_io)


def read_subsamples(
    fn, load=None, where=None, dtype=np.float32, nthreads=None, nthreads_io=None
):
    """
    Read Aurora timeslice subsamples into an Astropy table.

    A subsample holds the dark matter particles and the MAPs (multi-particle
    aggregates) output at one epoch, as ``output_particle`` records; ``is_map`` tells
    them apart.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``timeslice_subsample`` file, a directory of them, a glob pattern, or a list
        of these. Several files are read concurrently and concatenated (see
        :func:`read_asdf`).

    load: str, list of str, or None, optional
        The fields to load, or ``'all'``. Default:
        ``('pos', 'vel', 'is_map', 'mult')``.

        - ``pos``, ``vel``: position (Mpc/h) and velocity (km/s), shape (N, 3)
        - ``pid``: Lagrangian index, shape (N, 3) (undefined for MAPs)
        - ``density``, ``vel_disp``
        - ``is_map``
        - ``mult``: multiplicity (MAPs; zero for particles)
        - ``rel_vel``, ``rel_vel_healpix``: the magnitude of the MAP's velocity
          relative to the local dark matter, and its direction as an Nside=4 NEST
          HEALPix pixel (MAPs; zero for particles). See
          :mod:`abacusnbody.data.output_particle`.

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above, with ``pos``, ``vel`` and ``pid``
        split into ``x, y, z``, ``vx, vy, vz`` and ``pid_i, pid_j, pid_k``. It is
        compiled by Numba and applied before unpacking; see :func:`read_asdf` for
        what it may contain. For example, the MAPs of at least 100 particles with
        ``z < 0``::

            t = read_subsamples(
                fn, where=lambda is_map, mult, z: is_map & (mult >= 100) & (z < 0)
            )

    dtype: np.dtype, optional
        The precision of floating-point fields. Default: ``np.float32``.

    nthreads: int or None, optional
        Threads for decompressing, filtering and unpacking. Default: the number of
        CPUs available, up to 32.

    nthreads_io: int or None, optional
        Threads reading the files, which is also the number of files read at once.
        Default: the same as ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :func:`read_asdf` for how the headers of
        several files are stacked.
    """
    return _read_product(
        'timeslice_subsample', fn, load, where, dtype, nthreads, nthreads_io
    )


def read_lightcone_particles(
    fn, load=None, where=None, dtype=np.float32, nthreads=None, nthreads_io=None
):
    """
    Read Aurora light cone particles into an Astropy table.

    These are the dark matter particles and MAPs recorded as they cross the light
    cone, in the same ``output_particle`` records as the timeslice subsamples, so the
    fields, defaults and arguments are those of :func:`read_subsamples`. ``fn`` names
    ``lightcone_particle`` files (``LC*_rv.asdf``); from a directory or glob only those
    are read, so a step directory, or all of ``lightcone/``, can be passed as is.
    """
    return _read_product(
        'lightcone_particle', fn, load, where, dtype, nthreads, nthreads_io
    )


def read_lightcone_healpix(fn, load=None, where=None, nthreads=None, nthreads_io=None):
    """
    Read Aurora light cone HEALPix counts into an Astropy table.

    Each row counts the particles in a voxel, a HEALPix pixel and a radial distance
    bin. A voxel can occupy more than one row: rows with equal ``voxel_id`` are the
    same voxel, and their counts add.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``lightcone_healpix`` file (``LC*_heal.asdf``), a directory, a glob pattern,
        or a list of these. From a directory or glob only the ``*_heal.asdf`` files are
        read, so a step directory, or all of ``lightcone/``, can be passed as is.
        Several files are read concurrently and concatenated (see :func:`read_asdf`).

    load: str, list of str, or None, optional
        The fields to load, or ``'all'``. Default: ``('pixel', 'count')``.

        - ``pixel``: HEALPix pixel index, NEST ordering
        - ``dist_bin``: radial bin, in 0.2 Mpc/h quanta, wrapping every 102.4 Mpc/h
        - ``count``: number of particles
        - ``voxel_id``: ``pixel`` and ``dist_bin`` packed together
        - ``healstruct``: the raw 64-bit record. See :mod:`abacusnbody.data.healstruct`.

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above but ``healstruct``. It is compiled
        by Numba and applied before unpacking; see :func:`read_asdf` for what it may
        contain. For example, ``where=lambda count: count >= 2``.

    nthreads: int or None, optional
        Threads for decompressing, filtering and unpacking. Default: the number of
        CPUs available, up to 32.

    nthreads_io: int or None, optional
        Threads reading the files, which is also the number of files read at once.
        Default: the same as ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :func:`read_asdf` for how the headers of
        several files are stacked.
    """
    return _read_product(
        'lightcone_healpix', fn, load, where, np.float32, nthreads, nthreads_io
    )


# a light cone step directory holds both products; the writer's file names tell them apart
_PRODUCT_FILES = {
    'lightcone_particle': '*_rv.asdf',
    'lightcone_healpix': '*_heal.asdf',
}


def _read_product(colname, fn, load, where, dtype, nthreads, nthreads_io):
    """What read_asdf does for Aurora files, with the product fixed."""
    from ._aurora_reader import resolve_paths

    paths, multi = resolve_paths(fn, _PRODUCT_FILES.get(colname))
    infos, why = _aurora_file_infos(paths, colname, nthreads_io or nthreads)
    if infos is None:
        raise ValueError(f'cannot read {colname!r} data: {why}')
    return _read_aurora(
        paths, infos, multi, load, dtype, where, nthreads, nthreads_io, {}
    )


def _aurora_file_infos(paths, colname, nthreads):
    """Stream metadata for each file and None, or None and why the files cannot be
    streamed."""
    import os

    from ._aurora_reader import NotStreamable, read_file_info, read_file_infos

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


def _read_aurora(
    paths, infos, multi, load, dtype, where, nthreads, nthreads_io, kwargs
):
    from . import _aurora_reader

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

    load = _resolve_columns(colname, load, kwargs)
    fields = layout.stored_fields if load == 'all' else tuple(dict.fromkeys(load))
    unknown = [f for f in fields if f not in layout.fields]
    if unknown:
        raise ValueError(
            f'unknown fields {sorted(unknown)}; valid: {list(layout.fields)}'
        )

    cols, rows = _aurora_reader.read(
        infos,
        fields,
        where=where,
        float_dtype=dtype,
        nthreads=nthreads,
        nthreads_io=nthreads_io,
    )
    if multi:
        meta = _aurora_reader.stack_headers([info.meta for info in infos])
        meta['files'] = list(paths)
        meta['file_offsets'] = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    else:
        meta = infos[0].meta
    table = Table(meta=meta)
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
