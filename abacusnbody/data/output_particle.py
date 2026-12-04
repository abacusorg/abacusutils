"""
The Aurora ``output_particle`` format.

The ``output_particle`` format is part of the **Aurora** simulation data model
(distinct from AbacusSummit's ``rvint``/``pack9``/``pid`` formats handled by
:mod:`abacusnbody.data.bitpacked` and :mod:`abacusnbody.data.pack9`). The same
binary layout is stored under the ASDF data column name ``timeslice_subsample`` for
timeslice outputs and ``lightcone_particle`` for lightcone outputs.

Each row of the on-disk array is 6 ``uint32`` words (24 bytes) encoding **nine
distinct fields**: pos, vel, pid, density, vel_disp, is_map, mult, rel_vel,
rel_vel_healpix. Positions are in Mpc/h and velocities in km/s (NaN where the
vect32 encoding overflows).
DM particles and MAPs (multi-particle aggregates) are interleaved; a row is a
MAP iff the upper byte of ``pid_k`` (the low 16 bits of ``data[:, 5]``) is
``0xFF``, i.e. ``pid_k`` lies in ``0xFF00``--``0xFFFF``. That whole band is out
of range for a real Lagrangian index. For MAP rows the ``mult``, ``rel_vel`` and
``rel_vel_healpix`` fields are meaningful and ``pid`` is undefined; for DM rows
those three are zero by convention.

``rel_vel`` is only the *magnitude* of the MAP's velocity relative to the mean
local dark matter. Its *direction* is ``rel_vel_healpix``, the index of an
Nside=4 NEST HEALPix pixel (0--191, hence one byte, stored in the low byte of
``pid_k``). It is deliberately coarse: it exists so that analyses can treat some
MAPs as moving with the DM halo rather than with the MAP itself, which is a
statistical correction, and a near-random direction would not compress anyway.
Multiply the unit vector for that pixel by ``rel_vel`` to recover the vector::

    from abacusnbody.data.output_particle import rel_vel_healpix_lookup

    v3 = t['rel_vel'][:, None] * rel_vel_healpix_lookup[t['rel_vel_healpix']]

The same 192x3 table is written into every Abacus ASDF header as the
``rel_vel_healpix_lookup`` ndarray, so files are self-describing; the module-level
copy here just saves opening one.

Read these files with :func:`~abacusnbody.data.read_abacus.read_subsamples` or
:func:`~abacusnbody.data.read_abacus.read_lightcone_particles`.
"""

from ._aurora_layouts import OUTPUT_PARTICLE
from ._healpix_nside4 import rel_vel_healpix_lookup

__all__ = ['LAYOUT', 'rel_vel_healpix_lookup']

# The LightconeParticleLayout / TimesliceSubsampleLayout string stored in file
# headers under those keys. This module only supports this exact layout;
# readers should validate before unpacking.
#
# The "b" revision moved the MAP flag from the single pid_k value 0xFFFF to the
# 0xFF00-0xFFFF band, freeing pid_k's low byte for rel_vel_healpix. An older
# reader would decode most MAPs as DM particles without any error, which is why
# the layout string had to change even though the record size did not.
LAYOUT = OUTPUT_PARTICLE.name
