"""
NumPy reference decoders for the Aurora formats, kept as an independent oracle for the
generated Numba kernels. The decoding logic is the NumPy implementation that the
kernels replaced, with the argument handling stripped; every field is returned.
"""

import numpy as np

from abacusnbody.data.aurora._encodings import _unpack_ufloat8_35, _unpack_ufloat8_44


def _unpack_vect32(packed):
    packed = np.ascontiguousarray(packed)
    N = packed.shape[0]
    b = packed.view(np.uint8).reshape(N, 4)
    signs = b[:, 0:1] >> np.array([7, 6, 5], dtype=np.uint8)
    signs = (signs & 1).astype(np.float32) * np.float32(-2.0) + np.float32(1.0)
    exponent = b[:, 0] & 0x1F
    overflow = exponent == 31
    mantissas = b[:, 1:4].astype(np.float32)
    shift = np.minimum(exponent, 23)[:, np.newaxis]
    vel = (signs * mantissas * (2.0**shift)).astype(np.float32)
    vel[overflow] = np.nan
    return vel


def maplog(data, step_to_z=None):
    data = np.ascontiguousarray(data).view(np.uint32).reshape(-1, 6)
    r = {}
    control = data[:, 4] & 0xFFFF
    node_type = control & 0x3
    flex1 = (data[:, 4] >> 16) & 0xFFFF
    flex2 = data[:, 5]

    packed_pos = data[:, 0].astype(np.uint64) | (data[:, 1].astype(np.uint64) << 32)
    z_raw = (packed_pos & 0x1FFFFF).astype(np.int64)
    y_raw = ((packed_pos >> 21) & 0x1FFFFF).astype(np.int64)
    x_raw = ((packed_pos >> 42) & 0x1FFFFF).astype(np.int64)
    pos = np.empty((len(data), 3), np.float32)
    pos[:, 0] = (x_raw - (1 << 20)) / 128.0
    pos[:, 1] = (y_raw - (1 << 20)) / 128.0
    pos[:, 2] = (z_raw - (1 << 20)) / 128.0
    r['pos'] = pos
    r['vel'] = _unpack_vect32(data[:, 2])
    r['mult'] = (data[:, 3] & 0x00FFFFFF).astype(np.int32)
    r['control'] = control.astype(np.uint16)
    r['node_type'] = node_type.astype(np.uint8)
    r['timestep'] = (control >> 2).astype(np.int32)
    r['mult_sec'] = (flex2 * (node_type == 1)).astype(np.int32)
    is_formation = node_type == 0
    pid = np.empty((len(data), 3), np.uint16)
    pid[:, 0] = (flex1 & 0xFFFF) * is_formation
    pid[:, 1] = (flex2 & 0xFFFF) * is_formation
    pid[:, 2] = ((flex2 >> 16) & 0xFFFF) * is_formation
    r['pid'] = pid
    non_formation = node_type != 0
    r['density'] = _unpack_ufloat8_44((flex1 & 0xFF).astype(np.uint8)) * non_formation
    r['vel_disp'] = (
        _unpack_ufloat8_35(((flex1 >> 8) & 0xFF).astype(np.uint8)) * non_formation
    )
    is_epoch = (node_type == 2) | (node_type == 3)
    r['length'] = ((flex2 & 0xFFFF) * is_epoch).astype(np.int32)
    r['rel_vel'] = (
        _unpack_ufloat8_35(((flex2 >> 16) & 0xFF).astype(np.uint8)) * is_epoch
    )
    r['rel_vel_healpix'] = ((data[:, 3] >> 24) * is_epoch).astype(np.uint8)
    r['lc_label'] = (((flex2 >> 24) & 0xFF) * (node_type == 2)).astype(np.uint8)
    if step_to_z is not None:
        r['redshift'] = np.asarray(step_to_z)[control >> 2].astype(np.float32)
    return r


def output_particle(data):
    data = np.ascontiguousarray(data).view(np.uint32).reshape(-1, 6)
    r = {}
    pid_k = data[:, 5] & np.uint32(0xFFFF)
    is_map = (pid_k & np.uint32(0xFF00)) == np.uint32(0xFF00)
    packed = np.ascontiguousarray(data[:, 0:3]).view(np.int32)
    r['pos'] = packed.astype(np.float32) * np.float32(1.0 / 131072.0)
    r['vel'] = _unpack_vect32(data[:, 3])
    pid = np.empty((len(data), 3), np.uint16)
    pid[:, 0] = data[:, 4] & 0xFFFF
    pid[:, 1] = (data[:, 4] >> 16) & 0xFFFF
    pid[:, 2] = pid_k
    r['pid'] = pid
    r['density'] = _unpack_ufloat8_44(((data[:, 5] >> 16) & 0xFF).astype(np.uint8))
    r['vel_disp'] = _unpack_ufloat8_35(((data[:, 5] >> 24) & 0xFF).astype(np.uint8))
    r['is_map'] = is_map
    mult = np.zeros(len(data), np.int32)
    mult[is_map] = data[is_map, 4] >> 8
    r['mult'] = mult
    rel_vel = np.zeros(len(data), np.float32)
    rel_vel[is_map] = _unpack_ufloat8_35((data[is_map, 4] & 0xFF).astype(np.uint8))
    r['rel_vel'] = rel_vel
    hp = np.zeros(len(data), np.uint8)
    hp[is_map] = (pid_k[is_map] & 0xFF).astype(np.uint8)
    r['rel_vel_healpix'] = hp
    return r


def healstruct(data):
    packed = np.ascontiguousarray(data).view(np.uint64).reshape(-1)
    return {
        'pixel': packed >> 28,
        'dist_bin': ((packed >> 19) & 0x1FF).astype(np.int32),
        'count': (packed & 0x7FFFF).astype(np.int32),
        'healstruct': packed.copy(),
        'voxel_id': packed >> 19,
    }


BY_COLNAME = {
    'maplogs': maplog,
    'timeslice_subsample': output_particle,
    'lightcone_particle': output_particle,
    'lightcone_healpix': healstruct,
}
