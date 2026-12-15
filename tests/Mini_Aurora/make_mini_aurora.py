#!/usr/bin/env python3
"""
Write small Aurora test files, cut from a real simulation, laid out as the Abacus C++
writer lays them out.

Usage: python make_mini_aurora.py SIMDIR [OUTDIR]

SIMDIR is an Aurora simulation (e.g. AbacusAurora_emulatormax_c000_ph310); OUTDIR
defaults to the directory holding this script. Each output keeps its source's path relative to SIMDIR.

What matches the C++ writer:

- The ASDF tree is the source file's own YAML text: directives, tags, key order, number
  formatting, and the padding line before ``...``. Only values that depend on the number
  of records are rewritten: the data column's shape, and for maplogs
  ``MapLogTotalNodes`` and ``MapLogSegmentStarts``.
- One ``bsc2`` block follows the tree directly, with allocated size equal to used size
  and an all-zero checksum; a block index ends the file.
- The block holds one blosc2 frame. Its header matches the C++ writer's apart from
  sizes: frame-level codec BLOSCLZ at level 5 while the chunks are zstd, byte shuffle in
  the last filter slot, forward-compatible split mode, one thread. Maplog and subsample
  frames have uniform chunks and a short last chunk; light cone frames are built from
  independently finalized segments, so short chunks occur throughout and the frame's
  chunk size is 0.
- The records are the first records of the source file.

Deviations, so that small files still exercise multi-chunk and multi-block reads:

- chunks hold 2,500 records (the C++ writer: 16 MiB, i.e. 699,040 24-byte records) and
  blosc blocks hold 600 records (C++: 1 MiB);
- chunks are compressed with zstd level 1; the files do not record the C++ level.
"""

import argparse
import itertools
import re
import struct
from pathlib import Path

import asdf
import blosc2
import numpy as np

from abacusnbody.data.aurora._reader import read_file_info

# (path relative to SIMDIR, records to keep, light cone-style variable chunks)
SOURCES = [
    ('maplogs/col000/maplog_z0.00_000_000.asdf', 10000, False),
    ('maplogs/col000/maplog_z0.00_000_001.asdf', 10000, False),
    ('subsamples/z0.500/col000/particles_subP8_z0.500_000_000.asdf', 10000, False),
    ('subsamples/z0.500/col000/particles_subP8_z0.500_000_001.asdf', 10000, False),
    ('lightcone/Step0657/LC00_0657_00_rv.asdf', 10000, True),
    ('lightcone/Step0657/LC00_0657_00_heal.asdf', 20000, True),
    ('lightcone/Step0658/LC00_0658_00_rv.asdf', 10000, True),
    ('lightcone/Step0658/LC00_0658_00_heal.asdf', 20000, True),
]
CHUNK_RECORDS = 2500
BLOCK_RECORDS = 600
# light cone frames: fractions of the records in each independently finalized segment
SEGMENTS = (0.45, 0.35, 0.20)

BLOCK_MAGIC = b'\xd3BLK'
_SHUFFLE_LAST = [blosc2.Filter.NOFILTER] * 5 + [blosc2.Filter.SHUFFLE]


def first_records(info, n):
    """The first n records of a file, from its first chunk."""
    with open(info.path, 'rb') as f:
        f.seek(info.first_chunk)
        head = f.read(16)
        cbytes = struct.unpack('<i', head[12:16])[0]
        chunk = head + f.read(cbytes - 16)
    raw = np.frombuffer(blosc2.decompress2(chunk), np.uint8)
    recbytes = 4 * info.layout.nwords
    if len(raw) < n * recbytes:
        raise ValueError(f'{info.path}: first chunk holds fewer than {n} records')
    return raw[: n * recbytes]


def frame(raw, recbytes, variable):
    """A blosc2 frame of raw records, built the way the Abacus writer builds it."""
    n = len(raw) // recbytes
    if variable:
        bounds = np.rint(np.cumsum((0,) + SEGMENTS) * n).astype(int)
        segments = [
            raw[a * recbytes : b * recbytes] for a, b in itertools.pairwise(bounds)
        ]
    else:
        segments = [raw]
    chunk_bytes = CHUNK_RECORDS * recbytes
    cparams = blosc2.CParams(
        codec=blosc2.Codec.BLOSCLZ,
        clevel=5,
        typesize=recbytes,
        nthreads=1,
        filters=_SHUFFLE_LAST,
        splitmode=blosc2.SplitMode.FORWARD_COMPAT_SPLIT,
    )
    schunk = blosc2.SChunk(
        chunksize=0 if variable else chunk_bytes,
        cparams=cparams,
        dparams=blosc2.DParams(nthreads=1),
        contiguous=True,
    )
    for seg in segments:
        for i in range(0, len(seg), chunk_bytes):
            schunk.append_chunk(
                blosc2.compress2(
                    seg[i : i + chunk_bytes],
                    codec=blosc2.Codec.ZSTD,
                    clevel=1,
                    filters=_SHUFFLE_LAST,
                    typesize=recbytes,
                    blocksize=BLOCK_RECORDS * recbytes,
                    splitmode=blosc2.SplitMode.FORWARD_COMPAT_SPLIT,
                    # with more threads, blocks land in completion order
                    nthreads=1,
                )
            )
    return schunk.to_cframe()


def substitute_once(pattern, repl, text):
    new, count = re.subn(pattern, repl, text)
    if count != 1:
        raise ValueError(f'expected exactly one match for {pattern!r}, found {count}')
    return new


def tree_text(src, info, n):
    """The source's YAML tree with the record-count-dependent values rewritten."""
    with open(src, 'rb') as f:
        buf = f.read(1 << 20)
    text = buf[: buf.index(b'\n...\n') + 5].decode()
    recbytes = 4 * info.layout.nwords
    text = substitute_once(
        rf'shape: \[{info.nrows}, {recbytes}\]', f'shape: [{n}, {recbytes}]', text
    )
    if info.colname == 'maplogs':
        text = substitute_once(
            rf'MapLogTotalNodes: {info.nrows}\n', f'MapLogTotalNodes: {n}\n', text
        )
        starts = np.asarray(info.header['MapLogSegmentStarts'])
        starts = starts[starts < n]
        text = substitute_once(
            r'(  MapLogSegmentStarts: !core/ndarray-1\.1\.0\n    data: \[)[^\]]*'
            r'(\]\n    datatype: int64\n    shape: \[)\d+(\])',
            rf'\g<1>{", ".join(map(str, starts))}\g<2>{len(starts)}\g<3>',
            text,
        )
    return text.encode()


def write(src, dst, n, variable):
    info = read_file_info(src)
    recbytes = 4 * info.layout.nwords
    raw = first_records(info, n)
    tree = tree_text(src, info, n)
    cframe = frame(raw, recbytes, variable)
    block_header = struct.pack(
        '>I4sQQQ16s', 0, b'bsc2', len(cframe), len(cframe), len(raw), bytes(16)
    )
    index = f'#ASDF BLOCK INDEX\n%YAML 1.1\n---\n- {len(tree)}\n...\n'.encode()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'wb') as f:
        f.write(tree)
        f.write(BLOCK_MAGIC + struct.pack('>H', len(block_header)) + block_header)
        f.write(cframe)
        f.write(index)

    # The result must read back through asdf, records intact.
    with asdf.open(dst, lazy_load=False, memmap=False) as af:
        back = np.asarray(af.tree['data'][info.colname])
    assert back.shape == (n, recbytes) and np.array_equal(back.reshape(-1), raw)
    print(f'{dst}: {n} records, {dst.stat().st_size / 1e3:.0f} kB')


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('simdir', type=Path)
    p.add_argument(
        'outdir',
        type=Path,
        nargs='?',
        default=Path(__file__).resolve().parent,
    )
    args = p.parse_args()
    for rel, n, variable in SOURCES:
        write(args.simdir / rel, args.outdir / rel, n, variable)


if __name__ == '__main__':
    main()
