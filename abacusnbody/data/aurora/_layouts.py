"""
Internal: the Aurora data type layouts and instructions for decoding them from raw bytes

Each layout is described once, as a table of fields. A field lists the 32-bit words of
the record it reads and one Numba expression per output component, written in terms of
locals ``w0, w1, ...`` (the record's 32-bit words). The decode and filter kernels
in :mod:`._codegen` are generated from these tables.

Expressions may index the lookup tables in :data:`LUTS` and the per-file arrays named in
``Field.extra`` (built from the file header by ``Layout.extras``); both are passed to the
kernels as arguments. The kernels load each word as ``int64``, so integer arithmetic
stays in ``int64``: with ``uint32`` words, Numba would type ``w >> k`` as ``uint64`` and
turn expressions mixing it with ``int64`` into ``float64``.

The C++ definitions in the Abacus source are authoritative: ``MapNode`` in
``src/DataModel/maplog.cpp`` (velocities in ``vect32.cc``), ``output_particle`` in
``src/DataModel/output_particle.cpp``, and ``HealStruct`` in
``src/Output/LightCones.cpp``. ``scripts/aurora/dje-maplogs.py`` is a reference NumPy
unpacker for ``MapNode``.
"""

from dataclasses import dataclass
from dataclasses import field as dc_field

import numpy as np

from ._encodings import _unpack_ufloat8_35, _unpack_ufloat8_44

# vect32 scale per exponent. 31 flags overflow (NaN). Exponents 24-30 are capped at
# 2^23, matching the NumPy reader this replaced; no physical velocity reaches them.
_POW2 = np.array([2.0 ** min(e, 23) for e in range(32)], dtype=np.float32)
_POW2[31] = np.nan

LUTS = {
    'UF44': _unpack_ufloat8_44(np.arange(256)).astype(np.float32),
    'UF35': _unpack_ufloat8_35(np.arange(256)).astype(np.float32),
    'POW2': _POW2,
}

FLOAT = 'float'  # placeholder dtype: the caller's float dtype


@dataclass(frozen=True)
class Field:
    words: tuple
    exprs: tuple
    dtype: object
    # scalar names that `where` functions use, one per component
    components: tuple
    # header-derived arrays the expressions index; also marks the field as derived
    extra: tuple = ()
    # the decoded value can exceed the default integer dtype, so the decoder checks it
    wide: bool = False


@dataclass(frozen=True)
class Layout:
    name: str
    nwords: int
    fields: dict
    # header key holding the layout string, per ASDF data column name
    layout_keys: dict
    # name -> function(flat header dict, kernel float dtype) -> array, for Field.extra
    extras: dict = dc_field(default_factory=dict)

    @property
    def stored_fields(self):
        return tuple(k for k, f in self.fields.items() if not f.extra)

    @property
    def components(self):
        """scalar name -> (field name, component index)"""
        return {
            c: (name, i)
            for name, f in self.fields.items()
            for i, c in enumerate(f.components)
        }

    def field_shape(self, name, n):
        return (
            (n,)
            if len(self.fields[name].exprs) == 1
            else (n, len(self.fields[name].exprs))
        )

    def field_dtype(self, name, float_dtype):
        dt = self.fields[name].dtype
        return np.dtype(float_dtype if dt is FLOAT else dt)


def _vect32(w, c):
    """Component c (0, 1, 2 = x, y, z) of the vect32 velocity in word w."""
    return (
        f'np.float32(1 - 2 * (({w} >> {7 - c}) & 1)) * np.float32(({w} >> {8 * (c + 1)}) & 0xFF)'
        f' * POW2[{w} & 0x1F]'
    )


def _scalar(words, expr, dtype, name):
    return Field(words, (expr,), dtype, (name,))


# --------------------------------------------------------------------------------------
# MapNode (maplogs). Word 4 is control (low 16 bits: timestep << 2 | node type) and
# flex1 (high 16 bits); word 5 is flex2. Fields that a node type does not carry are 0.
# --------------------------------------------------------------------------------------

# node_type values: the #defines in maplog.cpp
NODE_FORMATION = 0
NODE_MERGER = 1
NODE_LIGHTCONE = 2
NODE_TIMESLICE = 3

_NT = '(w4 & 3)'
# 21-bit positions centered at 2^20, 128 quanta per Mpc/h, packed z | y << 21 | x << 42
_MAPPOS = 'np.float32(np.int64({}) - 1048576) * np.float32(0.0078125)'


def _step_to_z(header, float_dtype):
    # Indexed by timestep (14 bits). Pad so that any control word stays in bounds.
    # Rounded to the float dtype so that `where` sees what the redshift column holds.
    z = np.full(1 << 14, np.nan, dtype=float_dtype)
    z[: len(header['Step_to_Z'])] = np.asarray(header['Step_to_Z'], dtype=np.float64)
    return z


# mapnode_24b, the first MapLogLayout, gave the multiplicity word's top byte to
# rel_vel_healpix. Older files, which lack the key, leave that byte zero.
MAPNODE = Layout(
    name='mapnode_24b',
    nwords=6,
    fields={
        'pos': Field(
            (0, 1),
            (
                _MAPPOS.format('(w1 >> 10) & 0x1FFFFF'),
                _MAPPOS.format('((w0 >> 21) | (w1 << 11)) & 0x1FFFFF'),
                _MAPPOS.format('w0 & 0x1FFFFF'),
            ),
            FLOAT,
            ('x', 'y', 'z'),
        ),
        'vel': Field(
            (2,), tuple(_vect32('w2', c) for c in range(3)), FLOAT, ('vx', 'vy', 'vz')
        ),
        # low 24 bits; the top byte is rel_vel_healpix on epoch nodes
        'mult': _scalar((3,), 'w3 & 0xFFFFFF', np.int32, 'mult'),
        'control': _scalar((4,), 'w4 & 0xFFFF', np.uint16, 'control'),
        'node_type': _scalar((4,), 'w4 & 3', np.uint8, 'node_type'),
        'timestep': _scalar((4,), '(w4 & 0xFFFF) >> 2', np.int32, 'timestep'),
        # a full uint32, returned as int32 so that it can take part in arithmetic
        'mult_sec': Field(
            (4, 5), (f'w5 if {_NT} == 1 else 0',), np.int32, ('mult_sec',), wide=True
        ),
        'pid': Field(
            (4, 5),
            (
                f'(w4 >> 16) if {_NT} == 0 else 0',
                f'(w5 & 0xFFFF) if {_NT} == 0 else 0',
                f'(w5 >> 16) if {_NT} == 0 else 0',
            ),
            np.uint16,
            ('pid_i', 'pid_j', 'pid_k'),
        ),
        'density': _scalar(
            (4,),
            f'UF44[(w4 >> 16) & 0xFF] if {_NT} != 0 else np.float32(0.0)',
            FLOAT,
            'density',
        ),
        'vel_disp': _scalar(
            (4,),
            f'UF35[(w4 >> 24) & 0xFF] if {_NT} != 0 else np.float32(0.0)',
            FLOAT,
            'vel_disp',
        ),
        'length': _scalar(
            (4, 5), f'(w5 & 0xFFFF) if {_NT} >= 2 else 0', np.int32, 'length'
        ),
        'rel_vel': _scalar(
            (4, 5),
            f'UF35[(w5 >> 16) & 0xFF] if {_NT} >= 2 else np.float32(0.0)',
            FLOAT,
            'rel_vel',
        ),
        'rel_vel_healpix': _scalar(
            (3, 4), f'(w3 >> 24) if {_NT} >= 2 else 0', np.uint8, 'rel_vel_healpix'
        ),
        'lc_label': _scalar(
            (4, 5), f'((w5 >> 24) & 0xFF) if {_NT} == 2 else 0', np.uint8, 'lc_label'
        ),
        'redshift': Field(
            (4,),
            ('STEP_TO_Z[(w4 & 0xFFFF) >> 2]',),
            FLOAT,
            ('redshift',),
            extra=('STEP_TO_Z',),
        ),
    },
    layout_keys={'maplogs': 'MapLogLayout'},
    extras={'STEP_TO_Z': _step_to_z},
)

# --------------------------------------------------------------------------------------
# output_particle (timeslice subsamples, light cone particles). A record is a MAP iff the
# upper byte of pid_k (word 5, low 16 bits) is 0xFF; its low byte is then rel_vel_healpix
# and word 4 holds mult << 8 | rel_vel.
# --------------------------------------------------------------------------------------

_MAP = '((w5 & 0xFF00) == 0xFF00)'
# int32 positions in units of 2^-17 Mpc/h: 1/64 Mpc/h quanta shifted up by 11 bits
_OPPOS = 'np.float32(np.int32({})) * np.float32(7.62939453125e-06)'

# Revision "b" widened the MAP flag from pid_k == 0xFFFF to 0xFF00-0xFFFF, freeing the
# low byte for rel_vel_healpix; an older reader takes most MAPs for particles.
OUTPUT_PARTICLE = Layout(
    name='output_particle_24b',
    nwords=6,
    fields={
        'pos': Field(
            (0, 1, 2),
            tuple(_OPPOS.format(f'w{k}') for k in range(3)),
            FLOAT,
            ('x', 'y', 'z'),
        ),
        'vel': Field(
            (3,), tuple(_vect32('w3', c) for c in range(3)), FLOAT, ('vx', 'vy', 'vz')
        ),
        # undefined for MAPs, but decoded the same way for every record
        'pid': Field(
            (4, 5),
            ('w4 & 0xFFFF', 'w4 >> 16', 'w5 & 0xFFFF'),
            np.uint16,
            ('pid_i', 'pid_j', 'pid_k'),
        ),
        'density': _scalar((5,), 'UF44[(w5 >> 16) & 0xFF]', FLOAT, 'density'),
        'vel_disp': _scalar((5,), 'UF35[(w5 >> 24) & 0xFF]', FLOAT, 'vel_disp'),
        'is_map': _scalar((5,), _MAP, np.bool_, 'is_map'),
        'mult': _scalar((4, 5), f'(w4 >> 8) if {_MAP} else 0', np.int32, 'mult'),
        'rel_vel': _scalar(
            (4, 5), f'UF35[w4 & 0xFF] if {_MAP} else np.float32(0.0)', FLOAT, 'rel_vel'
        ),
        'rel_vel_healpix': _scalar(
            (5,), f'(w5 & 0xFF) if {_MAP} else 0', np.uint8, 'rel_vel_healpix'
        ),
    },
    layout_keys={
        'lightcone_particle': 'LightconeParticleLayout',
        'timeslice_subsample': 'TimesliceSubsampleLayout',
    },
)

# --------------------------------------------------------------------------------------
# HealStruct (light cone HEALPix voxels): one little-endian uint64 = w1 << 32 | w0,
# laid out as pixel (36 bits) | dist_bin (9) | count (19), high to low.
# --------------------------------------------------------------------------------------

HEALSTRUCT = Layout(
    name='pixel36_dist9_count19',
    nwords=2,
    fields={
        'pixel': _scalar((0, 1), '(w1 << 4) | (w0 >> 28)', np.uint64, 'pixel'),
        'dist_bin': _scalar((0,), '(w0 >> 19) & 0x1FF', np.int32, 'dist_bin'),
        'count': _scalar((0,), 'w0 & 0x7FFFF', np.int32, 'count'),
        # the raw packed value; int64 in a kernel (negative for pixel >= 2^35), so it is
        # left out of `where`, which has pixel, dist_bin, count and voxel_id instead
        'healstruct': Field((0, 1), ('(w1 << 32) | w0',), np.uint64, ()),
        'voxel_id': _scalar((0, 1), '(w1 << 13) | (w0 >> 19)', np.uint64, 'voxel_id'),
    },
    layout_keys={'lightcone_healpix': 'HealStructLayout'},
)

LAYOUTS = (MAPNODE, OUTPUT_PARTICLE, HEALSTRUCT)
# ASDF data column name -> layout
BY_COLNAME = {col: lay for lay in LAYOUTS for col in lay.layout_keys}

# Fields read when `load` is not given. rel_vel and rel_vel_healpix are left out: they
# only mean anything for MAPs, so callers who want them ask (or pass load='all').
DEFAULT_LOAD = {
    'maplogs': ('pos', 'vel', 'mult', 'control'),
    'timeslice_subsample': ('pos', 'vel', 'is_map', 'mult'),
    'lightcone_particle': ('pos', 'vel', 'is_map', 'mult'),
    'lightcone_healpix': ('pixel', 'count'),
}
