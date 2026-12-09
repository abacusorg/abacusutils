"""
Readers for the AbacusAurora data products, one per product:

- :func:`read_maplogs`: MAP logs (``maplogs/``)
- :func:`read_subsamples`: timeslice subsamples (``subsamples/z*/``)
- :func:`read_lightcone_particles`: light cone particles
  (``lightcone/Step*/LC*_rv.asdf``)
- :func:`read_lightcone_healpix`: light cone HEALPix counts
  (``lightcone/Step*/LC*_heal.asdf``)

Each returns an Astropy table, and raises if the files hold another product. The record
layouts are described in :mod:`.maplog`, :mod:`.output_particle`, and
:mod:`.healstruct`; the constants used most often (``NODE_FORMATION``,
``NODE_MERGER``, ``NODE_LIGHTCONE``, ``NODE_TIMESLICE``, and
``rel_vel_healpix_lookup``) are available here too.
:func:`abacusnbody.data.read_abacus.read_asdf` reads these files too, along with the
AbacusSummit formats.

**Files.** ``fn`` may be a file, a list of files, a directory, or a glob pattern (not
recursive). A directory means the ``*.asdf`` files directly inside it or, if it has
none, those in its subdirectories, so a simulation's ``maplogs/`` reads every
``col*/``; a pattern may match directories. Several files are read concurrently and
concatenated in sorted order (lists keep their own order). A light cone step directory
holds both light cone products, so from a directory or glob each light cone reader
takes only its own files.

**Metadata.** ``table.meta`` holds the file's header sections. For several files, the
headers are stacked key by key: numeric values become arrays with one entry per file
(masked where a file lacks the key), and other values become lists (``None`` where
missing). ``meta['files']`` lists the files, and rows ``file_offsets[i]`` up to
``file_offsets[i + 1]`` come from file ``i``, where
``file_offsets = meta['file_offsets']``.

**Selecting rows.** ``where`` is a function of field names that returns whether to
keep a row. Its parameter names choose the fields it sees, with vector fields split
into components: ``x, y, z`` (``pos``), ``vx, vy, vz`` (``vel``), and
``pid_i, pid_j, pid_k`` (``pid``). It is called once per row with scalar arguments,
compiled by Numba, and applied to the packed records before anything is unpacked, so
only the rows kept are decoded, and fields used only for the selection need not be
loaded.

Use ``&``, ``|``, ``~``, comparisons, and arithmetic (division by zero gives inf or
nan, as in NumPy). Variables it refers to are frozen when it is compiled, and helper
functions it calls must be decorated with ``numba.njit``. If Numba cannot compile it,
a warning is issued and it is evaluated on NumPy arrays instead, which is slower.

Numba mixes float types differently from NumPy. It compares a float32 field with a
Python float such as ``0.3`` in float64, whereas NumPy rounds ``0.3`` to float32 to
compare it with a float32 column. So a row whose value is exactly ``np.float32(0.3)``,
such as every node of a step starting at redshift 0.3, passes ``redshift > 0.3`` in
``where`` but fails ``t['redshift'] > 0.3`` on the loaded table. With float32
``dtype``, write ``redshift > np.float32(0.3)`` in ``where`` to get NumPy's result. The
NumPy fallback follows NumPy's rules.

``where`` suits selective filters: the rows kept are held in packed form until every
file has been scanned, so that the output can be allocated once, at its final size. A
filter that keeps most rows needs memory for those packed rows on top of the output.
"""

import numpy as np

from ._healpix_nside4 import rel_vel_healpix_lookup
from .maplog import NODE_FORMATION, NODE_LIGHTCONE, NODE_MERGER, NODE_TIMESLICE

__all__ = [
    'read_maplogs',
    'read_subsamples',
    'read_lightcone_particles',
    'read_lightcone_healpix',
    'NODE_FORMATION',
    'NODE_MERGER',
    'NODE_LIGHTCONE',
    'NODE_TIMESLICE',
    'rel_vel_healpix_lookup',
]


def read_maplogs(
    fn, load=None, where=None, dtype=np.float32, nthreads=None, nthreads_io=None
):
    """
    Read Aurora MAP logs into an Astropy table.

    A MAP log holds one ``MapNode`` record per event in the life of a MAP: its
    formation, a merger, a light cone crossing, or a timeslice output. ``node_type``
    tells them apart (compare it with the ``NODE_*`` constants in
    :mod:`abacusnbody.data.aurora.maplog`), and fields that do not apply to a node are zero.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``maplogs`` file, a directory of them, a glob pattern, or a list of these.
        Several files are read concurrently and concatenated (see the module docs).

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
        compiled by Numba and applied before unpacking; see the module docs for
        what it may contain. For example, the MAPs of at least 200 particles in the
        timeslice at step 800::

            from abacusnbody.data.aurora import NODE_TIMESLICE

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
        ``meta`` holds the file headers; see the module docs for how the headers of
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
        of these. Several files are read concurrently and concatenated (see the
        module docs).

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
          :mod:`abacusnbody.data.aurora.output_particle`.

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above, with ``pos``, ``vel`` and ``pid``
        split into ``x, y, z``, ``vx, vy, vz`` and ``pid_i, pid_j, pid_k``. It is
        compiled by Numba and applied before unpacking; see the module docs for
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
        ``meta`` holds the file headers; see the module docs for how the headers of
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
        Several files are read concurrently and concatenated (see the module docs).

    load: str, list of str, or None, optional
        The fields to load, or ``'all'``. Default: ``('pixel', 'count')``.

        - ``pixel``: HEALPix pixel index, NEST ordering
        - ``dist_bin``: radial bin, in 0.2 Mpc/h quanta, wrapping every 102.4 Mpc/h
        - ``count``: number of particles
        - ``voxel_id``: ``pixel`` and ``dist_bin`` packed together
        - ``healstruct``: the raw 64-bit record. See :mod:`abacusnbody.data.aurora.healstruct`.

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above but ``healstruct``. It is compiled
        by Numba and applied before unpacking; see the module docs for what it may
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
        ``meta`` holds the file headers; see the module docs for how the headers of
        several files are stacked.
    """
    return _read_product(
        'lightcone_healpix', fn, load, where, np.float32, nthreads, nthreads_io
    )


# a light cone step directory holds both products; the writer's file names tell them
# apart
_PRODUCT_FILES = {
    'lightcone_particle': '*_rv.asdf',
    'lightcone_healpix': '*_heal.asdf',
}


def _read_product(colname, fn, load, where, dtype, nthreads, nthreads_io):
    """What read_asdf does for Aurora files, with the product fixed."""
    from . import _dispatch
    from ._reader import resolve_paths

    paths, multi = resolve_paths(fn, _PRODUCT_FILES.get(colname))
    infos, why = _dispatch.file_infos(paths, colname, nthreads_io or nthreads)
    if infos is None:
        raise ValueError(f'cannot read {colname!r} data: {why}')
    return _dispatch.read(
        paths, infos, multi, load, dtype, where, nthreads, nthreads_io
    )
