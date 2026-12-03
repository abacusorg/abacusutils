"""
The Aurora ``MapNode`` format (ASDF colname ``maplogs``).

The ``maplogs`` format is part of the **Aurora** simulation data model. Each
on-disk element is a 24-byte ``MapNode``: one entry in a per-particle MAP
binary tree log. A MapNode has four modalities (FORMATION / MERGER /
LIGHTCONE / TIMESLICE) distinguished by the low 2 bits of a ``control``
word; several fields are overlapping C unions whose meaning depends on the
modality. The readers expose the full union as separate columns; fields
that aren't meaningful for a row's modality are zeroed (matching the
reference unpacker's pattern for ``mult_sec`` and ``pid``) so columns are
safe to read without filtering. Use ``node_type`` as the discriminator.

Position is returned in Mpc/h (5 kpc/h quantum, fixed); velocity in km/s
(via the vect32 encoding shared with ``output_particle``).

For epoch nodes (LIGHTCONE / TIMESLICE), ``rel_vel`` is the *magnitude* of the
MAP's velocity relative to the mean local dark matter and ``rel_vel_healpix`` is
its *direction*, as an Nside=4 NEST HEALPix pixel index (0--191). The direction
occupies the top byte of the multiplicity word, so ``mult`` is the low 24 bits of
that word rather than all 32. Multiply the unit vector for the pixel by
``rel_vel`` to recover the vector::

    from abacusnbody.data.aurora.maplog import rel_vel_healpix_lookup

    v3 = t['rel_vel'][:, None] * rel_vel_healpix_lookup[t['rel_vel_healpix']]

Both are zero for FORMATION and MERGER nodes. See
:mod:`abacusnbody.data.aurora.output_particle` for the same pair of fields on the
particle outputs.

The C++ source-of-truth is ``maplog.cc`` / ``vect32.cc`` in the Abacus
codebase. The reference Python unpacker is
``scripts/aurora/dje-maplogs.py``.

Read MAP logs with :func:`abacusnbody.data.read_abacus.read_asdf`.
"""

from ._layouts import MAPNODE
from ._healpix_nside4 import rel_vel_healpix_lookup

__all__ = [
    'LAYOUT',
    'NODE_FORMATION',
    'NODE_MERGER',
    'NODE_LIGHTCONE',
    'NODE_TIMESLICE',
    'NODE_CONTROL_MASK',
    'rel_vel_healpix_lookup',
]

# The MapLogLayout string stored in the file header under that key. Earlier files
# carry no such key at all; "b" is the first version, introduced when the
# multiplicity word's top byte was claimed for rel_vel_healpix. A reader that took
# the whole uint32 as the multiplicity would silently be wrong on epoch nodes.
LAYOUT = MAPNODE.name

# Node modality codes (low 2 bits of the `control` word). Mirrors the
# #defines in maplog.cc.
NODE_FORMATION = 0
NODE_MERGER = 1
NODE_LIGHTCONE = 2
NODE_TIMESLICE = 3
NODE_CONTROL_MASK = 0x3
