"""
The Aurora ``HealStruct`` format (ASDF colname ``lightcone_healpix``).

The ``HealStruct`` format is part of the **Aurora** simulation data model. Each
on-disk element is a single ``uint64`` packed as::

    bits 63 .. 28 : pixel    (36 bits) — HEALPix NEST64 pixel index
    bits 27 .. 19 : dist_bin ( 9 bits) — radial bin in 0.2 Mpc/h quanta
                                          (wraps every 102.4 Mpc/h)
    bits 18 ..  0 : count    (19 bits) — particle count in this voxel

The top 45 bits (``pixel | dist_bin``) form a **voxel_id**: rows with equal
``voxel_id`` lie in the same 3D voxel and can be coadded by summing their
``count`` values.

This module also exposes the bit-layout constants (``PIXEL_BITS``,
``PIXEL_SHIFT``, ``PIXEL_MASK``, etc.) so callers who want to do their own bit
manipulation can do so without redefining magic numbers.

Read these files with
:func:`~abacusnbody.data.read_abacus.read_lightcone_healpix`.
"""

from ._aurora_layouts import HEALSTRUCT

__all__ = [
    'LAYOUT',
    'PIXEL_BITS',
    'DIST_BITS',
    'COUNT_BITS',
    'VOXEL_ID_BITS',
    'PIXEL_SHIFT',
    'DIST_SHIFT',
    'COUNT_SHIFT',
    'VOXEL_ID_SHIFT',
    'PIXEL_MASK',
    'DIST_MASK',
    'COUNT_MASK',
    'VOXEL_ID_MASK',
]

# The HealStructLayout string stored in file headers under that key. This
# module only supports this exact layout; readers should validate before
# unpacking.
LAYOUT = HEALSTRUCT.name

# Bit widths
PIXEL_BITS = 36
DIST_BITS = 9
COUNT_BITS = 19
VOXEL_ID_BITS = PIXEL_BITS + DIST_BITS  # 45 — top 45 bits, coaddition key

# Right-shifts: how far to shift `packed` to get the field at bit 0
COUNT_SHIFT = 0
DIST_SHIFT = COUNT_BITS  # 19
PIXEL_SHIFT = COUNT_BITS + DIST_BITS  # 28
VOXEL_ID_SHIFT = COUNT_BITS  # 19 (same as DIST_SHIFT)

# Masks: for use after right-shifting, e.g. `(packed >> DIST_SHIFT) & DIST_MASK`
COUNT_MASK = (1 << COUNT_BITS) - 1  # 0x7FFFF
DIST_MASK = (1 << DIST_BITS) - 1  # 0x1FF
PIXEL_MASK = (1 << PIXEL_BITS) - 1  # 0xFFFFFFFFF
VOXEL_ID_MASK = (1 << VOXEL_ID_BITS) - 1  # 0x1FFFFFFFFFFFF
