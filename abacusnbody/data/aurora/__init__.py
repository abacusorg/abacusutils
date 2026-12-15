"""
Readers for the AbacusAurora data products, one per product:

- :func:`read_maplogs`: MAP logs (``maplogs/``)
- :func:`read_subsamples`: timeslice subsamples (``subsamples/z*/``)
- :func:`read_lightcone_particles`: light cone particles
  (``lightcone/Step*/LC*_rv.asdf``)
- :func:`read_lightcone_healpix`: light cone HEALPix counts
  (``lightcone/Step*/LC*_heal.asdf``)

Each returns an Astropy table. The guide to the products, their fields, ``where``, and
how the readers use threads and memory is at
https://abacusutils.readthedocs.io/en/latest/aurora.html.
"""

import numpy as np

from ._healpix_nside4 import rel_vel_healpix_lookup
from ._layouts import NODE_FORMATION, NODE_LIGHTCONE, NODE_MERGER, NODE_TIMESLICE

__all__ = [
    'read_maplogs',
    'read_subsamples',
    'read_lightcone_particles',
    'read_lightcone_healpix',
    'read_one_header',
    'timeslice_step',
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
    tells them apart (compare it with ``NODE_FORMATION``, ``NODE_MERGER``,
    ``NODE_LIGHTCONE`` and ``NODE_TIMESLICE``), and fields that do not apply to a node
    are zero. See :ref:`aurora:MAP logs`.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``maplogs`` file, a directory of them, a glob pattern, or a list of these.
        Several files are read concurrently and concatenated; see :ref:`aurora:Paths`.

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
        compiled by Numba and applied before unpacking; see :ref:`aurora:Selecting rows`
        for what it may contain. For example, the MAPs of at least 200 particles in the
        timeslice at z = 0.5, whose step :func:`timeslice_step` finds::

            from abacusnbody.data import aurora

            header = aurora.read_one_header(fn)
            step = aurora.timeslice_step(header, 0.5)
            t = aurora.read_maplogs(
                fn,
                where=lambda node_type, timestep, mult: (
                    (node_type == aurora.NODE_TIMESLICE)
                    & (timestep == step)
                    & (mult >= 200)
                ),
            )

    dtype: np.dtype, optional
        The precision of floating-point fields. Default: ``np.float32``.

    nthreads: int or None, optional
        Threads for decompressing, filtering and unpacking. Default: the number of
        CPUs available, up to 32.

    nthreads_io: int or None, optional
        Threads reading the files, which is also the number of files read at once.
        Default: ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :ref:`aurora:Metadata` for how the
        headers of several files are stacked.
    """
    return _read_product('maplogs', fn, load, where, dtype, nthreads, nthreads_io)


def read_one_header(fn):
    """
    Read the header of the first file that ``fn`` names, and of no other file.

    Simulation-level values, such as ``ParticleMassHMsun``, ``BoxSizeHMpc``,
    ``MapLogRedshifts`` or the ``LC*`` keys, are the same in every file, so this gets
    them before a read from a single header, however many files ``fn`` names. Values
    that vary from file to file, such as ``NodeRankX`` and ``NodeRankZ``, need
    ``read_*(fn, load=[]).meta``, which stacks every file's header.

    Parameters
    ----------
    fn: str, path, or list of them
        Anything the readers take: a file, a directory, a glob pattern, or a list of
        these, with its files in the same order; see :ref:`aurora:Paths`.

    Returns
    -------
    header: dict
        What ``meta`` is for a read of that file alone: the header for MAP logs and
        subsamples, and a dict of the ``header_read`` and ``header_write`` sections for
        light cone files. The first file in a light cone step directory is a
        ``*_heal.asdf`` file, whose header has ``HealStructLayout`` and
        ``HealStructDistQuantumHMpc``, where a ``*_rv.asdf`` file's has
        ``LightconeParticleLayout`` and ``rel_vel_healpix_lookup``.
    """
    from . import _dispatch
    from ._reader import resolve_paths

    paths, _ = resolve_paths(fn)
    infos, why = _dispatch.file_infos(paths[:1], None, 1)
    if infos is None:
        raise ValueError(f'cannot read an Aurora header: {why}')
    return infos[0].meta


# Step_to_Z is written with 6 decimals, so entries for the same redshift can differ in the
# last one.
_STEP_Z_TOL = 2e-6


def timeslice_step(meta, z):
    """
    The step whose ``NODE_TIMESLICE`` nodes are the MAP log timeslice at redshift ``z``.

    The steps differ from simulation to simulation; see
    :ref:`aurora:Timesteps and redshifts`.

    Parameters
    ----------
    meta: dict
        The ``meta`` of a table read with :func:`read_maplogs`, from one file or
        several. Only MAP log headers have ``Step_to_Z``.

    z: float
        The redshift requested for the timeslice: an entry of the header's
        ``MapLogRedshifts`` or ``TimeSliceRedshifts_Subsample``, or the final redshift.

    Returns
    -------
    step: int
        The timeslice's actual redshift is ``Step_to_Z[step]``, which the ``redshift``
        field returns. It is ``z`` for the redshifts in
        ``TimeSliceRedshifts_Subsample``, but only near ``z`` for those only in
        ``MapLogRedshifts``.
    """
    if 'Step_to_Z' not in meta:
        raise ValueError(
            "meta has no 'Step_to_Z'; pass the meta of a MAP log table, since only MAP "
            'log headers have it'
        )
    step_to_z = np.asarray(meta['Step_to_Z'], dtype=np.float64)
    if step_to_z.ndim == 2:  # stacked from several files
        if not (step_to_z == step_to_z[0]).all():
            raise ValueError("the files' Step_to_Z differ")
        step_to_z = step_to_z[0]

    # Abacus does not shorten a step to land on a MapLogRedshifts entry; it records the
    # timeslice at whichever of the two bracketing steps starts nearer in scale factor.
    nearest = np.argmin(np.abs(1 / (1 + step_to_z) - 1 / (1 + z)))
    # A restart's recovery step repeats the next step's redshift but makes no outputs,
    # passing them on, so of repeated entries the last holds the nodes.
    same = np.flatnonzero(np.abs(step_to_z - step_to_z[nearest]) <= _STEP_Z_TOL)
    return int(same[-1])


def read_subsamples(
    fn, load=None, where=None, dtype=np.float32, nthreads=None, nthreads_io=None
):
    """
    Read Aurora timeslice subsamples into an Astropy table.

    A subsample holds the dark matter particles and the MAPs at one epoch, as
    ``output_particle`` records; ``is_map`` tells them apart.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``timeslice_subsample`` file, a directory of them, a glob pattern, or a list
        of these. Several files are read concurrently and concatenated; see
        :ref:`aurora:Paths`.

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
          :ref:`aurora:Relative velocities of MAPs`.

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above, with ``pos``, ``vel`` and ``pid``
        split into ``x, y, z``, ``vx, vy, vz`` and ``pid_i, pid_j, pid_k``. It is
        compiled by Numba and applied before unpacking; see :ref:`aurora:Selecting rows`
        for what it may contain. For example, the MAPs of at least 100 particles with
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
        Default: ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :ref:`aurora:Metadata` for how the
        headers of several files are stacked.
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

    Each row counts the dark matter particles in a voxel, a HEALPix pixel and a radial
    distance bin, whose density exceeds the header's ``LCHealpixDensMin`` (see
    :ref:`aurora:Light cone HEALPix counts`). A voxel can occupy more than one row:
    rows with equal ``voxel_id`` are the same voxel, and their counts add.

    Parameters
    ----------
    fn: str, path, or list of them
        A ``lightcone_healpix`` file (``LC*_heal.asdf``), a directory, a glob pattern,
        or a list of these. From a directory or glob only the ``*_heal.asdf`` files are
        read, so a step directory, or all of ``lightcone/``, can be passed as is.
        Several files are read concurrently and concatenated; see :ref:`aurora:Paths`.

    load: str, list of str, or None, optional
        The fields to load, or ``'all'``. Default: ``('pixel', 'count')``.

        - ``pixel``: HEALPix pixel index, NEST ordering
        - ``dist_bin``: radial bin, in 0.2 Mpc/h quanta, wrapping every 102.4 Mpc/h
        - ``count``: number of particles
        - ``voxel_id``: ``pixel`` and ``dist_bin`` packed together
        - ``healstruct``: the raw 64-bit record

    where: callable or None, optional
        Keep only the rows for which this function returns true. Its parameter names
        choose the fields it sees: any field above but ``healstruct``. It is compiled
        by Numba and applied before unpacking; see :ref:`aurora:Selecting rows` for what
        it may contain. For example, ``where=lambda count: count >= 2``.

    nthreads: int or None, optional
        Threads for decompressing, filtering and unpacking. Default: the number of
        CPUs available, up to 32.

    nthreads_io: int or None, optional
        Threads reading the files, which is also the number of files read at once.
        Default: ``nthreads``.

    Returns
    -------
    table: astropy.table.Table
        ``meta`` holds the file headers; see :ref:`aurora:Metadata` for how the
        headers of several files are stacked.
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
