AbacusAurora Data
=================

The :mod:`abacusnbody.data.aurora` module reads the data products of the AbacusAurora
simulations. It has one reader function per product. Each reader takes a file, a directory,
a glob pattern, or list and returns an Astropy table with one column per field. The reading
is parallel over files, and decompression/unpacking is multi-threaded.


Data products
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 35 25 20

   * - Product
     - Files
     - Reader
     - Packed data type
   * - MAP logs
     - ``maplogs/col*/maplog_*.asdf``
     - :func:`~abacusnbody.data.aurora.read_maplogs`
     - ``MapNode``, 24 bytes
   * - Timeslice subsamples
     - ``subsamples/z*/col*/particles_*.asdf``
     - :func:`~abacusnbody.data.aurora.read_subsamples`
     - ``output_particle``, 24 bytes
   * - Light cone particles
     - ``lightcone/Step*/LC*_rv.asdf``
     - :func:`~abacusnbody.data.aurora.read_lightcone_particles`
     - ``output_particle``, 24 bytes
   * - Light cone HEALPix counts
     - ``lightcone/Step*/LC*_heal.asdf``
     - :func:`~abacusnbody.data.aurora.read_lightcone_healpix`
     - ``HealStruct``, 8 bytes

Each product is split over many files with naming as follows:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Product
     - Path
   * - MAP logs
     - ``maplogs/col<Z>/maplog_z<z>_<Z>_<X>.asdf``
   * - Timeslice subsamples
     - ``subsamples/z<z>/col<Z>/particles_<sampler>_z<z>_<Z>_<X>.asdf``
   * - Light cone particles
     - ``lightcone/Step<step>/LC<lc>_<step>_<Z>_rv.asdf``
   * - Light cone HEALPix counts
     - ``lightcone/Step<step>/LC<lc>_<step>_<Z>_heal.asdf``

- ``<Z>``: the column in Z (``NodeRankZ`` in the header). A light cone file holds all of
  X for its column.
- ``<X>``: the range in X (``NodeRankX``). The ranges are numbered from the slab
  ``FirstSlabRank0`` in the header, which changes during the run, so ``000`` need not
  start at the edge of the box or match from sim to sim.
- ``<z>``: the redshift of a subsample; for MAP logs, the redshift at which the log was
  written, i.e. the end of the run.
- ``<sampler>``: ``subP8`` keeps the particles whose Lagrangian indices are all even (1/8),
  and ``subP64`` those whose indices are all multiples of 4 (1/64).
- ``<step>``: the time step; see `Timesteps and redshifts`_ for the redshift.
- ``<lc>``: the light cone observer, as in ``lc_label`` in MAP logs.

Each file is an ASDF file holding a header and one column of fixed-size binary records, compressed
with Blosc2. The readers unpack the requested fields into table columns.


Quick start
-----------

.. code-block:: python

    import numpy as np
    from abacusnbody.data import aurora

    sim = '/path/to/AbacusAurora_emulatormax_c000_ph310'

    # The MAPs of at least 200 particles at z = 0.5
    t = aurora.read_subsamples(
        f'{sim}/subsamples/z0.500/',
        load=('pos', 'vel', 'mult'),
        where=lambda is_map, mult: is_map & (mult >= 200),
    )

    # Downsampling subsample particles to 1/512 and removing MAPs
    t = aurora.read_subsamples(
        f'{sim}/subsamples/z0.500/',
        load=('pos', 'vel'),
        where=lambda is_map, pid_i, pid_j, pid_k: (
            ~is_map & ((pid_i & 7) == 0) & ((pid_j & 7) == 0) & ((pid_k & 7) == 0)
        ),
    )

    # The MAPs in the light cone between redshifts 0.1 and 0.2
    t = aurora.read_maplogs(
        f'{sim}/maplogs/',
        where=lambda node_type, redshift: (
            (node_type == aurora.NODE_LIGHTCONE)
            & (redshift > 0.1) & (redshift < 0.2)
        ),
    )

    # The MAPs of at least 200 particles at z = 0.1228, a MAP log timeslice
    # with no subsample output
    header = aurora.read_one_header(f'{sim}/maplogs/')
    step = aurora.timeslice_step(header, 0.1228)
    t = aurora.read_maplogs(
        f'{sim}/maplogs/',
        where=lambda node_type, timestep, mult: (
            (node_type == aurora.NODE_TIMESLICE) & (timestep == step) & (mult >= 200)
        ),
    )


Reading files
-------------

Read files with one of the reader functions: ``read_maplogs()``, ``read_subsamples()``,
``read_lightcone_particles()``, or ``read_lightcone_healpix()``. They all share the
signature::

  read_*(fn=<file or dir name(s)>, load=<columns to load>, where=<filter function>, ...)

``read_asdf()`` can also be used, but it is discouraged for Aurora in favor of the
per-product functions.

Paths
~~~~~

``fn`` may be:

- a file;
- a directory, meaning the ``*.asdf`` files directly inside it or, if it has none, those
  one level down: ``maplogs/`` reads every ``maplogs/col*/``;
- a glob pattern (not recursive), whose matches may be directories, such as
  ``lightcone/Step07*``;
- a list mixing any of these.

Files from directories and patterns are read in sorted order; lists are read in the
provided order. A light cone step directory holds both light cone products, but the
light cone readers select their own file types (``*_rv.asdf`` or ``*_heal.asdf``).
All the files must hold the same product, or a :class:`ValueError` is raised.

Fields
~~~~~~

``load`` names the fields to read, as a string, a list, or ``'all'`` for every field.
The fields are listed below for each product, and each reader has a default set. Reading
fewer fields saves memory and time. ``load=[]`` reads only the headers: the table is
empty, and its ``meta`` holds the headers. To get simulation-level values, such as
``ParticleMassHMsun`` or ``MapLogRedshifts``, before a read,
:func:`~abacusnbody.data.aurora.read_one_header` is quicker: it reads the header of just
the first file, unstacked, where ``load=[]`` reads every file's header and stacks them
(see :ref:`aurora:Metadata`).

``dtype`` sets the precision of the floating-point fields: ``np.float32`` (the default)
or ``np.float64``. Integer fields have the types listed in the tables below.

Metadata
~~~~~~~~

``table.meta`` holds the file's header. MAP logs and subsamples have one header
in the ASDF file, so ``meta`` corresponds to that: for example, ``t.meta['BoxSizeHMpc']``.
Each light cone file holds two headers, ``'header_read'`` and ``'header_write'``,
corresponding to the beginning and end of the step, so ``meta`` holds both:
``t.meta['header_read']['Redshift']``.

If ``fn`` is a directory, a glob pattern, or a list, the headers are stacked key-by-key
into arrays or lists with one entry per file, even if only one file matches; a single
file path gives its header unstacked. ``meta['files']`` lists the files, and
``meta['file_offsets']`` holds the row boundaries for each file, if needed.


Selecting rows
--------------

Users can pass a function to ``where`` that filters rows. This filtering is highly
efficient: selection is done on the raw records in parallel over small chunks, so
the entire file is never loaded into memory or unpacked all at once. Users are
encouraged to use this instead of loading entire files and then filtering the
resulting table.

A "magic" aspect of ``where`` is that abacusutils inspects the
names of the function arguments to determine what values to pass to the function.
For example, in the following, abacusutils sees the names ``is_map`` and ``mult``
and knows to pass (effectively) ``((bytes[21] & 0xFF) == 0xFF)`` and
``(bytes[16:20] & 0xFFFFFF00) >> 8``:

.. code-block:: python

    t = aurora.read_subsamples(fn, where=lambda is_map, mult: is_map & (mult >= 100))

Vector fields are split into components: ``x, y, z`` for ``pos``, ``vx, vy, vz``
for ``vel``, and ``pid_i, pid_j, pid_k`` for ``pid``. The fields that ``where`` uses
don't need to be specified in ``load``, in which case the field will be used
for filtering but its value discarded after that. This has small-chunk granularity
so is memory efficient.

Another important aspect of ``where`` is that it is compiled into a Numba loop for
efficiency, with scalar arguments passed to the function. Most simple NumPy-like
expressions can be compiled. If a function can't be compiled, a warning will be raised
and the function will fall back to slower NumPy array operations.

Some tips:

- use comparisons, arithmetic, and bitwise operations ``&``, ``|`` and ``~``;
- variables from the enclosing scope are frozen when it is compiled;
- helper functions it calls must be decorated with ``numba.njit``.

A longer function works too:

.. code-block:: python

    import numba

    @numba.njit  # optional, the jit will be applied for you
    def in_sphere(x, y, z):
        return x * x + y * y + z * z < 100.0**2

    t = aurora.read_subsamples(fn, where=in_sphere)

Numba compares floats differently from NumPy. It compares a ``float32`` field with a
Python float such as ``0.3`` in ``float64``, whereas NumPy rounds ``0.3`` to ``float32``
first. So a row whose value is exactly ``np.float32(0.3)``, such as any node whose
``redshift`` is 0.3, passes ``redshift > 0.3`` in ``where`` but fails ``t['redshift'] >
0.3`` on the loaded table. Write ``redshift > np.float32(0.3)`` in ``where`` if an
exact NumPy match is desired.

``where`` is optimized for filters that select relatively few rows. The entries kept
are all held simultaneously in packed form until every file has been filtered so that
the output can be allocated once at its final size. A filter that keeps most rows
needs memory for those packed rows on top of the output; see :ref:`aurora:Memory Summary`.
The all-rows case (``where=None``) has a fast path that directly unpacks the outputs
into the final array.


MAP logs
--------

A MAP (massless aggregate particle) log records the history of each MAP as a list of
``MapNode`` records, one per event. ``node_type`` labels the event type:

.. list-table::
   :header-rows: 1
   :widths: 30 10 60

   * - ``node_type``
     - Value
     - Event
   * - ``aurora.NODE_FORMATION``
     - 0
     - The MAP formed.
   * - ``aurora.NODE_MERGER``
     - 1
     - A smaller MAP (the secondary) merged into this one.
   * - ``aurora.NODE_LIGHTCONE``
     - 2
     - The MAP crossed a light cone.
   * - ``aurora.NODE_TIMESLICE``
     - 3
     - A timeslice recorded the MAP.

These constants will often be used in ``where`` function selections.

Light cone and timeslice nodes are called epoch nodes. A simulation writes a single
MAP log data product, split over many files, at the end of the simulation containing
the entire history. To get the MAPs of one timeslice or light cone, select its epoch
nodes, as in the quick start.

MAP log fields
~~~~~~~~~~~~~~

Fields that do not pertain to a particular node type are zero.

.. list-table::
   :header-rows: 1
   :widths: 18 18 22 42

   * - Field
     - Type
     - Nodes
     - Meaning
   * - ``pos``
     - float, (N, 3)
     - all
     - Position, Mpc/h, to 1/128 Mpc/h. Relative to the box center, except on light cone
       nodes, which are relative to the light cone's origin. In ``where`` selections, use
       ``x, y, z``.
   * - ``vel``
     - float, (N, 3)
     - all
     - Velocity, km/s; see :ref:`aurora:Velocities`. In ``where`` selections, use
       ``vx, vy, vz``.
   * - ``mult``
     - int32
     - all
     - Multiplicity.
   * - ``control``
     - uint16
     - all
     - The raw control word, ``timestep << 2 | node_type``.
   * - ``node_type``
     - uint8
     - all
     - See above.
   * - ``timestep``
     - int32
     - all
     - The step in which the event happened.
   * - ``redshift``
     - float
     - all
     - The redshift at the start of ``timestep``. Derived from the header rather than
       stored, so ``'all'`` leaves it out.
   * - ``mult_sec``
     - int32
     - merger
     - Multiplicity of the secondary.
   * - ``pid``
     - uint16, (N, 3)
     - formation
     - Lagrangian index. In ``where`` selections, use ``pid_i, pid_j, pid_k``.
   * - ``density``, ``vel_disp``
     - float
     - all but formation
     - Kernel estimates of the local dark matter density and velocity dispersion.
   * - ``length``
     - int32
     - epoch
     - The number of nodes in the MAP's history from this node on; see below.
   * - ``rel_vel``, ``rel_vel_healpix``
     - float, uint8
     - epoch
     - The MAP's velocity relative to the local dark matter; see
       :ref:`aurora:Relative velocities of MAPs`.
   * - ``lc_label``
     - uint8
     - light cone
     - The light cone: 0 for ``LC00``, 1 for ``LC01``, and so on.

These fields can all be used in ``where`` selections, except as noted. The default fields are ``pos``,
``vel``, ``mult`` and ``control``.

Following a MAP's history
~~~~~~~~~~~~~~~~~~~~~~~~~

A MAP's history is stored newest first: an epoch node, then the events before it, going
back in time. At a merger node the history splits in two: first comes the history of the
primary (the larger MAP), then that of the secondary, each going back to a formation
node. So a history has one more formation node than merger nodes.

An epoch node's ``length`` counts the rows of its history, the node itself included. The
rows from an epoch node up to the first formation node are the dominant branch: the
MAP's history through its larger progenitor at every merger, with each secondary's
multiplicity in ``mult_sec``:

.. code-block:: python

    t = aurora.read_maplogs(
        fn, load=['node_type', 'timestep', 'mult', 'mult_sec', 'length']
    )
    step = aurora.timeslice_step(t.meta, 0.5)
    heads = np.flatnonzero(
        (t['node_type'] == aurora.NODE_TIMESLICE) & (t['timestep'] == step)
    )

    i = heads[0]
    history = t[i : i + t['length'][i]]
    dominant = history[: np.argmax(history['node_type'] == aurora.NODE_FORMATION) + 1]

The histories of the MAPs at the final timeslice follow each other through the file, so
no history spans two files. ``where`` keeps only the rows it selects, so it can find
epoch nodes but not their histories: to follow histories, read the files whole, loading
only the fields you need.

The MAP log files divide the box by each MAP's final position. To select a region at an
earlier time, allow for how far MAPs move.

Timesteps and redshifts
~~~~~~~~~~~~~~~~~~~~~~~

Nodes record a timestep, not a redshift. If a redshift is needed, use the ``redshift``
field: it looks up the redshift corresponding to the step number from the header's
``Step_to_Z`` key. The redshift is the beginning of the time step.

Note that timestepping varies from simulation to simulation. The same step number
in different simulations will correspond to different redshifts. And note that for
``TimeSliceRedshifts_Subsample``, the simulation foreshortens the timestep to land
on exactly the output epoch, but this is not true for ``MapLogRedshifts``, so
MAP log epochs may not line up exactly from sim to sim.

To look up the step number corresponding to a redshift for a given simulation, use the
:func:`~abacusnbody.data.aurora.timeslice_step` helper. It attempts to break ties in the
same way that Abacus does:

.. code-block:: python

    header = aurora.read_one_header(f'{sim}/maplogs/')
    step = aurora.timeslice_step(header, 0.1228)

    t = aurora.read_maplogs(
        f'{sim}/maplogs/',
        where=lambda node_type, timestep: (
            (node_type == aurora.NODE_TIMESLICE) & (timestep == step)
        ),
    )

For a redshift only in ``MapLogRedshifts``, like 0.1228 here, Abacus does not shorten a
step to land on it: it records the timeslice at the start of the step that starts nearest
to it, which is the step this returns. The nodes' ``redshift`` is that step's, the epoch
of their positions and velocities.

At the ``TimeSliceRedshifts_Subsample`` redshifts, the subsamples also hold the MAPs:
every subsample includes every MAP, written in the same step as the timeslice nodes,
with finer positions (2\ :sup:`-17` Mpc/h rather than 1/128 Mpc/h). Select them with
``where=lambda is_map: is_map``. The MAP log timeslices add the other ``MapLogRedshifts``,
and the MAPs' histories.


Subsamples and light cone particles
-----------------------------------

Timeslice subsamples and light cone particles use the same record type,
``output_particle``. They hold both dark matter particles and MAPs,
which can be filtered on the ``is_map`` field.

A subsample holds a sample of the dark matter particles and every MAP, at one redshift.
The "sampler" determines the subsampling rate and is included in the file name, such as
``subP8`` for 1/8.

A light cone particle file holds the particles and MAPs that crossed one light cone
during one step: ``LC00_0700_*_rv.asdf`` for light cone 0 at step 700. It holds every
MAP and the dark matter particles chosen by the step's sampler: ``LCSamplerInner`` below
redshift ``LCZMax1`` and ``LCSamplerOuter`` below ``LCZMax2``, with no particle file
beyond. The light cones are described by the header's ``LC*`` keys, most of which hold
one entry per light cone, such as ``LCZMax1`` or ``LCSamplerInner``. ``LCOrigins`` holds
three per light cone: the observer's x, y and z.

Particle fields
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 18 62

   * - Field
     - Type
     - Meaning
   * - ``pos``
     - float, (N, 3)
     - Position, Mpc/h, to 1/64 Mpc/h. Subsamples: relative to the box center.
       Light cones: relative to the light cone's origin, and not wrapped into the box.
       In ``where`` selections, use ``x, y, z``.
   * - ``vel``
     - float, (N, 3)
     - Velocity, km/s; see :ref:`aurora:Velocities`. In ``where`` selections, use
       ``vx, vy, vz``.
   * - ``pid``
     - uint16, (N, 3)
     - Lagrangian index. In ``where`` selections, use ``pid_i, pid_j, pid_k``.
       Meaningless for MAPs.
   * - ``density``, ``vel_disp``
     - float
     - Kernel estimates of the local dark matter density and velocity dispersion.
   * - ``is_map``
     - bool
     - Whether the row is a MAP.
   * - ``mult``
     - int32
     - Multiplicity of a MAP; 0 for particles.
   * - ``rel_vel``, ``rel_vel_healpix``
     - float, uint8
     - The MAP's velocity relative to the local dark matter (0 for particles); see
       :ref:`aurora:Relative velocities of MAPs`.

These fields can all be used in ``where`` selections, except as noted. The default fields are ``pos``, ``vel``,
``is_map`` and ``mult``.


Light cone HEALPix counts
-------------------------

A HEALPix file counts dark matter particles that crossed one light cone during one
step, in voxels: a HEALPix pixel and a radial bin. Unlike the particle files, it is not
a sample by particle index. Instead, it counts only the dark matter particles (MAPs
excluded) whose kernel density, in the units of the ``density`` field, exceeds the
header's ``LCHealpixDensMin``: by default 30. So the maps cover halos and other dense
regions completely, but not low-density regions. Light cones record counts below
redshift ``LCHealpixZMax``.

HEALPix fields
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Field
     - Type
     - Meaning
   * - ``pixel``
     - uint64
     - HEALPix pixel, NEST ordering, at ``Nside = LCHealpixNside`` (65536).
   * - ``dist_bin``
     - int32
     - Distance from the light cone's origin, in 0.2 Mpc/h bins
       (``HealStructDistQuantumHMpc``), rounded, modulo 512 (102.4 Mpc/h).
   * - ``count``
     - int32
     - The number of particles.
   * - ``voxel_id``
     - uint64
     - ``pixel`` and ``dist_bin`` together: ``pixel << 9 | dist_bin``.
   * - ``healstruct``
     - uint64
     - The raw 64-bit record. Not available to ``where``.

These fields can all be used in ``where`` selections, except where noted. The default
fields are ``pixel`` and ``count``.

A voxel can occupy several rows. Rows with equal ``voxel_id`` are the same voxel. Voxel
counts can be co-added. The following code illustrates the logic, though a more efficient
method might be desired:

.. code-block:: python

    t = aurora.read_lightcone_healpix(
        f'{sim}/lightcone/Step0700/', load=['voxel_id', 'count']
    )
    voxels, inverse = np.unique(t['voxel_id'], return_inverse=True)
    counts = np.bincount(inverse, weights=t['count'])

The shell a step covers lies between the ``CoordinateDistanceHMpc`` of ``header_write``
and ``header_read``, and is thinner than 102.4 Mpc/h, so the distance that ``dist_bin``
wraps can be recovered. For the voxels above, all from one step:

.. code-block:: python

    pixel = voxels >> 9
    dist_bin = (voxels & 0x1FF).astype(np.int64)

    r_min = np.min(t.meta['header_write']['CoordinateDistanceHMpc'])
    r_max = np.max(t.meta['header_read']['CoordinateDistanceHMpc'])
    mid = round((r_min + r_max) / 2 / 0.2)
    r = 0.2 * (mid + (dist_bin - mid + 256) % 512 - 256)  # bin centers, Mpc/h


Velocities
----------

Velocities are stored in 32 bits: one exponent shared by the three components, and a
sign and an 8-bit magnitude for each. Abacus deliberately rounds the magnitudes more
coarsely than 8 bits allow, so velocities come in steps. The step is set by the largest
of the three components and applies to all three:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Largest component (km/s)
     - Step, particles (km/s)
     - Step, MAP logs (km/s)
   * - below 512
     - 4
     - 2
   * - 512 to 1023
     - 8
     - 4
   * - 1024 to 2047
     - 16
     - 8
   * - each doubling beyond
     - doubles
     - doubles

The particles are the subsamples and the light cone particles. A particle velocity whose
largest component rounds up to a power of two, such as 512 km/s, keeps the step of the
range below. Above 256 km/s, the step is 1/64 to 1/128 of the largest component for particles,
and half that for MAP logs; below, it stays at 4 or 2 km/s. A component much smaller
than the largest is therefore stored coarsely. A velocity too large for the encoding
decodes as NaN.


Relative velocities of MAPs
---------------------------

MAPs have their own velocity, but in some cases, it may be more desirable to work with
the mean velocity of the dark matter local to a MAP.  ``rel_vel`` and ``rel_vel_healpix``
are recorded for this purpose: the former is the speed of a MAP relative to the mean
local DM velocity, and the latter is a HEALPix encoding (Nside 4, NEST ordering) of the
direction of this relative velocity vector.

To get the vector, multiply the unit vector of the pixel by the speed:

.. code-block:: python

    v_rel = t['rel_vel'][:, None] * aurora.rel_vel_healpix_lookup[t['rel_vel_healpix']]

``aurora.rel_vel_healpix_lookup`` holds the 192 unit vectors. The file headers hold the
same table, under ``rel_vel_healpix_lookup``.


How reading works
-----------------

This section describes implementation details of the high-performance data loaders.
This may be relevant to users who want to understand the threading strategy and
memory profile of the readers for planning efficient usage or incorporation
into larger pipelines.

Overview
~~~~~~~~
The data products on disk are Blosc2-compressed, byte-packed records in ASDF files.
Each ASDF file has a header and one data column, which is a single Blosc2 frame.
Within the frame, the data is split into Blosc2 chunks of a few MB that can be
decompressed independently.

Getting the data products from disk to the final in-memory storage consists of:

1. reading the raw Blosc2 chunks from the ASDF file;
2. decompressing the chunks into packed records;
3. (optional) filtering the packed records;
4. unpacking the records.

Reading
~~~~~~~
Reading the ASDF files bypasses the asdf package, because the package assumes one
wants to load the entire file into memory. Instead, we parse the ASDF files manually,
which is safe because we control how the files are produced in Abacus, so we can parse
against the subset of the ASDF specification we actually use.

The files are read with a thread pool of size ``nthreads_io`` (default: ``nthreads``).
Each file is read by one thread, so parallel IO only happens with multiple files.
Each thread yields Blosc2 chunks as they are read, which allows the worker threads
to overlap with the IO and means that filtering can happen without holding the whole
file in memory. Decompressed chunks are typically 16 MB.

Chunk handoff between the IO thread pool and worker thread pool goes through a fixed-size
buffer pool, which provides backpressure to slow the IO if the workers can't keep up
(thus avoiding an unnecessary peak in memory usage).

Note that parallelizing reads with multiple threads per file is possible, but is not
beneficial with the default Lustre striping settings on Aurora Flare, nor is it beneficial
on Flatiron Ceph. As these two are the main data mirrors at time of implementation,
we have not pursued this optimization, but may in the future.

Decompression, Filtering, Unpacking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A second thread pool, size ``nthreads``, processes Blosc2 chunks handed to it by the
reader thread pool:

1. A chunk is decompressed with Blosc2 (single-threaded) as it is processed.
2. If the ``where`` filter is given, that chunk is filtered in the same thread.
   The filters are expressed as bitwise operations on the packed data, so they can be
   applied without materializing an unpacked copy. Surviving rows are saved to a new buffer.
3. Once all chunks have been filtered, the output arrays are allocated based on the count
   of surviving rows.
4. The rows are unpacked to these arrays based on the requested ``load`` columns.

A fast path also exists for the ``where=None`` case, since the row count is known in
that case. The output arrays are allocated at that size and the data is unpacked into them
directly rather than staging through new buffers.

``nthreads`` defaults to the number of CPUs in the affinity mask, up to 32. Using more threads
than this has diminishing returns, probably because the work is limited by memory bandwidth.

Note that parallel decompression within chunks is possible, but we do not implement
this as we usually have plenty of chunks to saturate the thread pool with good granularity.

Threading Summary
~~~~~~~~~~~~~~~~~

1. A thread pool of ``nthreads_io``, releasing the GIL during IO, typically at granularity
   of 16 MB chunks.
2. A second thread pool of size ``nthreads``, releasing the GIL while filtering and
   unpacking using Numba kernels.

``nthreads_io`` defaults to ``nthreads``, which defaults to the fewer of CPUs in the affinity
mask or 32.

We call ``blosc2.set_releasegil(True)`` to ask Blosc2 to release the GIL during decompression,
which affects global process state.

Since most operations release the GIL, free-threaded Python only provides a modest speedup.
We measure at most 10%, less if the work is IO limited. Some abacusutils dependencies do not
natively support free-threading, so our recommendation is that free-threading is not worth
the trouble for this workload alone.

Memory Summary
~~~~~~~~~~~~~~

The main contributors to peak memory usage are:

1. the output arrays (columns requested via ``load``),
2. when filtering with ``where``, a decompressed (but packed) copy of the surviving rows.

There is about 24 MB of additional memory usage per worker thread from holding the
decompressed chunk alongside the compressed chunk. With the default of 32 workers, this
is about 1 GB more.

Although we release the packed chunks as they're written to the output arrays, the
reduction in peak memory requirement is actually quite small in many cases, because
the default allocator may not release the chunk memory back to the operating system
because of their relatively small individual sizes. We recommend planning for peak
usage of output + packed.

By default, float data is unpacked into ``float32``. The default columns take about
30 bytes per row for MAP logs, 29 for particles, and 12 for HEALPix counts.

Compiling kernels
~~~~~~~~~~~~~~~~~

Unpacking and filtering run in Numba kernels generated for the fields requested.
The proper bitwise operations for the requested set of fields are string-interpolated
into a skeleton Numba for-loop which is then JIT-compiled.

An unpacking kernel is compiled the first time a process reads a given set of fields,
which takes under a second, and is reused after that. A ``where`` filter is compiled
on every call, since each call can pass a different function.

Not implemented
~~~~~~~~~~~~~~~

As referenced above, we have deferred two notable optimizations:

- **Parallel reads within a file.** Each file is read by one thread, sequentially.
  Splitting a file among several reader threads does not speed up IO on the main
  data mirrors currently, and can in fact hurt performance. IO parallelism is only
  achieved with multiple files.
- **Unpacking rows while scanning.** With ``where``, the surviving rows are held in
  memory in packed form until all rows have been filtered. Then the output arrays
  are allocated and the data unpacked. An alternative would be to over-allocate
  the output array and fill rows sequentially as they are filtered, which would
  require less memory. However, in memory-constrained environments like a user's
  laptop, this would rely on the operating system to overcommit allocations, which is
  not the default on many platforms. So this optimization would actually have the
  opposite effect and prevent loading the data in a memory-constrained environment.
  Plus, we would not be able to achieve as much parallelism in the unpacking.


Raw records
-----------

To work with the packed records yourself, open a file with the ``asdf`` package
directly. Installing abacusutils installs an ``asdf`` decompression plugin for the
Abacus Blosc2 codec. Note, however, that this is a separate code path from the
high-performance loaders.

.. code-block:: python

    import asdf

    with asdf.open(fn) as af:
        words = np.asarray(af['data']['maplogs']).view(np.uint32)  # shape (N, 6)

The column is named ``maplogs``, ``timeslice_subsample``, ``lightcone_particle`` or
``lightcone_healpix``.


API
---

.. py:module:: abacusnbody.data.aurora

.. autofunction:: read_maplogs

.. autofunction:: read_subsamples

.. autofunction:: read_lightcone_particles

.. autofunction:: read_lightcone_healpix

.. autofunction:: read_one_header

.. autofunction:: timeslice_step
