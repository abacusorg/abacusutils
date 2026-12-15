"""
Internal: streaming reader for Aurora ASDF files.

An Aurora file is an ASDF tree followed by one binary block holding one blosc2 frame
(compression label ``bsc2``). Rather than going through asdf's block reader, which
needs the whole compressed block in memory and fills the whole output array, this module
parses the tree with libyaml, finds the block, and reads the frame's chunks itself:

- a thread per file reads compressed chunks sequentially (each chunk's own header gives
  its compressed size, so chunks of uneven size need no special handling);
- a task on a shared thread pool decompresses each chunk, on one blosc2 thread, into the
  worker's own buffer, then either filters it (copying passing records) or decodes it
  straight into the output;
- with a filter, the surviving records are decoded once their total is known, so the
  output arrays are allocated once, at their final size.

It depends on the ASDF block header and the blosc2 frame format (frame header, chunk
headers, offsets index), which are documented. Files that are not a single ``bsc2``
block, or whose frame keeps chunks out of line (blosc2 stores "special" chunks, such as
all zeros, only in the offsets index), raise :class:`NotStreamable`, and the caller falls
back to asdf.
"""

import fnmatch
import glob
import os
import queue
import struct
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass

import blosc2
import numpy as np
import yaml

from ..asdf import ncpu_in_mask
from . import _codegen as codegen
from ._layouts import BY_COLNAME, FLOAT

__all__ = [
    'NotStreamable',
    'read',
    'read_file_info',
    'read_file_infos',
    'resolve_paths',
    'stack_headers',
]

# Process-wide. blosc2 holds the GIL while it decompresses unless told otherwise, which
# would serialize the workers' decompression.
blosc2.set_releasegil(True)

BLOCK_MAGIC = b'\xd3BLK'
# flags, compression, allocated size, used size, data size, checksum
_BLOCK_HEADER = struct.Struct('>I4sQQQ16s')
_STREAMED = 0x1
_TREE_END = b'\n...\n'
# Compressed chunks read ahead of the workers, summed over the files being read at once.
# Network file systems give several concurrent files more aggregate bandwidth than one.
READ_AHEAD = 8
# The Abacus writer's chunks hold 16 MiB of records; larger ones get their own buffer.
_CHUNK_BYTES = 1 << 24
# Abacus trees are under 100 kB; stop looking for the end of one well past that.
_FIRST_READ = 1 << 17
_MAX_TREE_BYTES = 1 << 24


class NotStreamable(Exception):
    """Not a single-block ``bsc2`` Aurora file; read it with asdf instead."""


class _Loader(getattr(yaml, 'CSafeLoader', yaml.SafeLoader)):
    pass


def _ndarray_dtype(datatype, byteorder):
    if isinstance(datatype, list):  # ['ascii', n] or ['ucs4', n]
        return np.dtype({'ascii': 'S', 'ucs4': 'U'}[datatype[0]] + str(datatype[1]))
    if datatype == 'bool8':  # asdf's name; numpy 2 removed the alias
        datatype = 'bool'
    return np.dtype(datatype).newbyteorder('<' if byteorder == 'little' else '>')


def _construct_tagged(loader, suffix, node):
    """asdf tags become plain values; inline ndarrays become numpy arrays."""
    if isinstance(node, yaml.MappingNode):
        d = loader.construct_mapping(node, deep=True)
        if suffix.startswith('core/ndarray') and 'data' in d:
            dt = _ndarray_dtype(
                d.get('datatype', 'float64'), d.get('byteorder', 'little')
            )
            a = np.array(d['data'], dtype=dt)
            return a.reshape(d['shape']) if 'shape' in d else a
        return d
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor('tag:stsci.edu:asdf/', _construct_tagged)
_Loader.add_multi_constructor('asdf://', _construct_tagged)


@dataclass
class FileInfo:
    path: str
    # top-level header* sections of the tree, by name
    sections: dict
    colname: str
    layout: object
    nrows: int
    # file offset of the frame's first chunk
    first_chunk: int
    data_size: int
    used_size: int

    @property
    def header(self):
        """All sections merged; the first section wins where they disagree."""
        merged = {}
        for sec in self.sections.values():
            for k, v in sec.items():
                merged.setdefault(k, v)
        return merged

    @property
    def meta(self):
        """``table.meta`` for this file: the section itself if there is only one."""
        if len(self.sections) == 1:
            return next(iter(self.sections.values()))
        return self.sections


def read_file_info(path):
    """Parse an Aurora file's tree and locate its blosc2 frame.

    Anything that keeps the file from being streamed raises :class:`NotStreamable`, so
    that the caller can hand it to asdf; only errors opening the file propagate as is.
    """
    try:
        return _read_file_info(path)
    except (NotStreamable, OSError):
        raise
    except Exception as e:
        raise NotStreamable(f'{path}: {type(e).__name__}: {e}') from e


def _read_file_info(path):
    with open(path, 'rb') as f:
        buf = f.read(_FIRST_READ)
        while (end := buf.find(_TREE_END)) < 0:
            more = f.read(len(buf)) if len(buf) < _MAX_TREE_BYTES else b''
            if not more:
                raise NotStreamable(f'{path}: no end of an ASDF tree')
            buf += more
        tree_end = end + len(_TREE_END)
        tree = yaml.load(buf[:tree_end], Loader=_Loader)

        data = tree.get('data') if isinstance(tree, dict) else None
        if not isinstance(data, dict) or len(data) != 1:
            raise NotStreamable(f'{path}: expected a single data column')
        ((colname, arr),) = data.items()
        layout = BY_COLNAME.get(colname)
        if layout is None or not isinstance(arr, dict) or arr.get('source') != 0:
            raise NotStreamable(
                f'{path}: {colname!r} is not an Aurora block-backed column'
            )
        nrows, recbytes = arr['shape']
        if recbytes != 4 * layout.nwords:
            raise ValueError(
                f'{colname!r} records are {recbytes} bytes, not {4 * layout.nwords}'
            )

        # The block (usually) starts right after the tree, inside what was already read.
        head = buf[tree_end:]
        if len(head) < 1 << 12:
            f.seek(tree_end)
            head = f.read(1 << 16)
        off = head.find(BLOCK_MAGIC)
        if off < 0:
            raise NotStreamable(f'{path}: no binary block after the tree')
        (hsize,) = struct.unpack('>H', head[off + 4 : off + 6])
        flags, comp, _alloc, used, dsize, _ = _BLOCK_HEADER.unpack(
            head[off + 6 : off + 6 + _BLOCK_HEADER.size]
        )
        if comp != b'bsc2' or flags & _STREAMED:
            raise NotStreamable(f'{path}: block compression {comp!r}, flags {flags}')
        data_off = tree_end + off + 6 + hsize
        fh = head[data_off - tree_end : data_off - tree_end + 48]
        if len(fh) < 48:
            f.seek(data_off)
            fh = f.read(48)
        if fh[2:9] != b'b2frame' or fh[10] != 0xD2 or fh[29] != 0xD3 or fh[38] != 0xD3:
            raise NotStreamable(f'{path}: bsc2 block does not hold a blosc2 frame')
        (frame_hsize,) = struct.unpack('>i', fh[11:15])
        (frame_nbytes,) = struct.unpack('>q', fh[30:38])
        (chunk_bytes,) = struct.unpack('>q', fh[39:47])
        if not dsize == frame_nbytes == nrows * recbytes:
            raise ValueError(
                f'the tree says {nrows} records, the block {dsize} bytes, the frame '
                f'{frame_nbytes} bytes'
            )
        # Streaming walks the chunks in file order, so every chunk must be stored there.
        if dsize:
            offsets = _chunk_offsets(f, data_off + frame_hsize + chunk_bytes)
            if offsets[0] != 0 or (offsets < 0).any() or (np.diff(offsets) <= 0).any():
                raise NotStreamable(f'{path}: frame has chunks out of line')

    sections = {k: v for k, v in tree.items() if k.startswith('header')}
    return FileInfo(
        path, sections, colname, layout, nrows, data_off + frame_hsize, dsize, used
    )


def _chunk_offsets(f, pos):
    """The frame's offsets index: one int64 per chunk, negative for special chunks."""
    f.seek(pos)
    head = f.read(16)
    (cbytes,) = struct.unpack('<i', head[12:16])
    return np.frombuffer(blosc2.decompress2(head + f.read(cbytes - 16)), np.int64)


def read_file_infos(paths, nthreads=None):
    """read_file_info for each path, concurrently: on network file systems each costs a
    round trip or two of latency."""
    if len(paths) == 1:
        return [read_file_info(paths[0])]
    with ThreadPoolExecutor(min(len(paths), nthreads or default_nthreads())) as pool:
        return list(pool.map(read_file_info, paths))


def _iter_chunks(info, free, cancel):
    """Yield ``(buffer, compressed size, uncompressed size)`` for each chunk, in file order.

    Each chunk is read into a buffer taken from the queue ``free``, so the number of
    buffers bounds the chunks in flight; the consumer puts a buffer back when it is done
    with it. Stops early once ``cancel`` is set.
    """
    recbytes = 4 * info.layout.nwords
    with open(info.path, 'rb', buffering=0) as f:
        f.seek(info.first_chunk)
        done = 0
        while done < info.data_size:
            buf = _get(free, cancel)
            if buf is None:
                return
            head = f.read(16)
            if len(head) != 16:
                raise EOFError(f'{info.path}: truncated blosc2 frame')
            nbytes, _, cbytes = struct.unpack('<iii', head[4:16])
            if nbytes <= 0 or nbytes % recbytes or cbytes < 16:
                raise ValueError(
                    f'{info.path}: chunk of {nbytes} bytes does not hold whole '
                    f'{recbytes}-byte records'
                )
            if done + nbytes > info.data_size:
                raise ValueError(
                    f'{info.path}: blosc2 frame holds more than the '
                    f'{info.nrows} records the tree describes'
                )
            if cbytes > len(buf):
                buf = np.empty(cbytes, np.uint8)
            mv = memoryview(buf)
            mv[:16] = head
            got = 16
            while got < cbytes:
                r = f.readinto(mv[got:cbytes])
                if not r:
                    raise EOFError(f'{info.path}: truncated blosc2 frame')
                got += r
            yield buf, cbytes, nbytes
            done += nbytes


def _get(q, cancel):
    """The next item of ``q``, or None once ``cancel`` is set."""
    # Check before every attempt: the workers return buffers as fast as they finish, so
    # the queue is seldom empty.
    while not cancel.is_set():
        try:
            return q.get(timeout=0.1)
        except queue.Empty:
            pass
    return None


class _Scratch(threading.local):
    """Each worker thread's decompression buffer."""

    def __init__(self):
        self.buf = np.empty(0, np.uint8)

    def get(self, nbytes):
        if len(self.buf) < nbytes:
            self.buf = np.empty(nbytes, np.uint8)
        return self.buf[:nbytes]


def _scan(info, pool, task, nbufs, scratch, cancel):
    """Run ``task(records, first_row)`` on the pool for each chunk; return the results in order.

    ``nbufs`` compressed chunks are in flight at most, counting those waiting for a
    worker. Stops early, returning what it has, once ``cancel`` is set by a failure
    elsewhere.
    """
    if cancel.is_set():
        return []
    nw = info.layout.nwords
    free = queue.Queue()
    for _ in range(nbufs):
        free.put(np.empty(min(info.used_size, _CHUNK_BYTES + (1 << 16)), np.uint8))

    def run(cbuf, cbytes, nbytes, row):
        if cancel.is_set():
            return None
        try:
            buf = scratch.get(nbytes)
            try:
                # single-threaded: the pool supplies the parallelism
                blosc2.decompress2(cbuf[:cbytes], dst=buf, nthreads=1)
            finally:
                free.put(cbuf)
            return task(buf.view(np.uint32).reshape(-1, nw), row)
        except BaseException:
            cancel.set()
            raise

    futures, row = [], 0
    try:
        for cbuf, cbytes, nbytes in _iter_chunks(info, free, cancel):
            futures.append(pool.submit(run, cbuf, cbytes, nbytes, row))
            row += nbytes // (4 * nw)
    except BaseException:
        cancel.set()
        raise
    finally:
        wait(futures)
    return [f.result() for f in futures]


def _run_all(executor, fn, n, cancel):
    """``fn(k)`` for each k < n; at the first failure, stop the rest and raise it."""
    futures = [executor.submit(fn, k) for k in range(n)]
    try:
        _, pending = wait(futures, return_when=FIRST_EXCEPTION)
        if pending:
            cancel.set()
            wait(pending)
    except BaseException:  # e.g. KeyboardInterrupt while waiting
        cancel.set()
        raise
    for f in futures:
        if f.exception() is not None:
            raise f.exception()
    return [f.result() for f in futures]


def _header_arrays(layout, names, info, float_dtype):
    try:
        return {name: layout.extras[name](info.header, float_dtype) for name in names}
    except KeyError as e:
        raise ValueError(
            f'{info.path}: the header lacks {e}, which the requested fields need'
        ) from None


# Past 32 workers, throughput grew little on a 48-core Genoa socket (1.2x at 48, none
# beyond), and each worker holds ~30 MiB of chunk buffers.
_MAX_DEFAULT_THREADS = 32


def default_nthreads():
    return max(1, min(ncpu_in_mask(), _MAX_DEFAULT_THREADS))


def read(
    infos, fields, where=None, float_dtype=np.float32, nthreads=None, nthreads_io=None
):
    """Decode ``fields`` of the records passing ``where`` from every file, on ``nthreads``
    workers, with ``nthreads_io`` files read at once (default: ``nthreads``).

    Returns ``(columns, rows_per_file)``; rows are in file order.
    """
    if not fields:
        # a table without columns has no rows, so there is nothing to read
        return {}, [0] * len(infos)
    layout = infos[0].layout
    nthreads = nthreads or default_nthreads()
    kernel_float = float_dtype if _writable(float_dtype) else np.float32
    decode = codegen.decoder(layout, [f for f in layout.fields if f in fields])
    filt = None if where is None else codegen.compile_where(layout, where, kernel_float)
    needed = set(decode.extras) | set(filt.extras if filt is not None else ())
    extras = [_header_arrays(layout, needed, info, kernel_float) for info in infos]

    nfiles = min(nthreads_io or nthreads, len(infos))
    # per file: the read-ahead, plus the chunks this file's share of the workers holds
    nbufs = max(2, READ_AHEAD // nfiles) + -(-nthreads // nfiles)
    scratch = _Scratch()
    cancel = threading.Event()

    def alloc(n):
        return {
            f: np.empty(layout.field_shape(f, n), layout.field_dtype(f, kernel_float))
            for f in fields
        }

    with ThreadPoolExecutor(nthreads) as pool, ThreadPoolExecutor(nfiles) as files:
        if filt is None:
            rows = [i.nrows for i in infos]
            offsets = np.concatenate([[0], np.cumsum(rows)])
            outs = alloc(int(offsets[-1]))

            def scan_decode(k):
                def task(words, row):
                    decode(words, outs, int(offsets[k]) + row, extras[k])

                _scan(infos[k], pool, task, nbufs, scratch, cancel)

            _run_all(files, scan_decode, len(infos), cancel)
        else:

            def scan_filter(k):
                def task(words, row):
                    dst = np.empty_like(words)
                    n = filt(words, dst, 0, extras[k])
                    # keep a mostly-empty buffer alive only if the copy would cost more
                    return dst[:n].copy() if n < len(words) // 2 else dst[:n]

                return _scan(infos[k], pool, task, nbufs, scratch, cancel)

            pieces = _run_all(files, scan_filter, len(infos), cancel)
            rows = [sum(len(p) for p in ps) for ps in pieces]
            outs = alloc(sum(rows))
            futures, off = [], 0
            for k, ps in enumerate(pieces):
                for i in range(len(ps)):
                    n = len(ps[i])
                    if n:
                        futures.append(pool.submit(decode, ps[i], outs, off, extras[k]))
                        off += n
                    # the task now holds the only reference, so each piece is freed once
                    # decoded rather than when the read returns
                    ps[i] = None
            for f in futures:
                f.result()
    if kernel_float is not float_dtype:
        for f in outs:
            if layout.fields[f].dtype is FLOAT:
                outs[f] = outs[f].astype(float_dtype)
    return outs, rows


def resolve_paths(fn, name=None):
    """Expand ``fn`` to a list of files; also return whether it named several.

    A string with glob characters is a (non-recursive) glob unless it names an existing
    file. A directory means the ``*.asdf`` files directly inside it or, if it has none,
    those in its subdirectories (a simulation's ``maplogs/`` holds them in ``col*/``).
    Glob matches and list items are expanded the same way. Anything else (e.g. a file
    object) passes through as is. With ``name``, a pattern such as ``'*_rv.asdf'``, the
    files that directories and globs contribute must match it; files named outright
    need not.
    """
    if isinstance(fn, (str, os.PathLike)):
        s = os.fspath(fn)
        if glob.has_magic(s) and not os.path.exists(s):
            matches = [
                m
                for m in sorted(glob.glob(s))
                if name is None
                or os.path.isdir(m)
                or fnmatch.fnmatch(os.path.basename(m), name)
            ]
            if not matches:
                also = f' and {name!r}' if name else ''
                raise FileNotFoundError(f'no files match {s!r}{also}')
            return [p for m in matches for p in resolve_paths(m, name)[0]], True
        if os.path.isdir(s):
            return _asdf_files(s, name or '*.asdf'), True
        return [s], False
    if isinstance(fn, (list, tuple)):
        paths = [p for item in fn for p in resolve_paths(item, name)[0]]
        if not paths:
            raise FileNotFoundError('empty list of files')
        return paths, True
    return [fn], False


def _asdf_files(d, name):
    # One level only: deeper, a simulation's subsamples/ would mix redshifts, which hold
    # the same product, so nothing downstream would object.
    for pattern in (name, os.path.join('*', name)):
        paths = sorted(glob.glob(os.path.join(glob.escape(d), pattern)))
        if paths:
            return paths
    raise FileNotFoundError(f'no {name} files in directory {d!r} or its subdirectories')


_MISSING = object()


def _numeric(v):
    if v is None or isinstance(v, (str, bytes, dict)):
        return None
    try:
        a = np.asarray(v)
    except (ValueError, TypeError):
        return None
    return a if a.dtype.kind in 'biuf' else None


def stack_headers(headers):
    """Stack per-file header dicts key by key.

    Numeric values become arrays with one entry per file (masked where a file lacks the
    key), nested dicts are stacked recursively, and anything else becomes a list with
    ``None`` where missing.
    """
    out = {}
    for key in dict.fromkeys(k for h in headers for k in h):
        vals = [h.get(key, _MISSING) for h in headers]
        present = [v for v in vals if v is not _MISSING]
        if all(isinstance(v, dict) for v in present):
            out[key] = stack_headers([v if isinstance(v, dict) else {} for v in vals])
            continue
        arrs = [_numeric(v) for v in present]
        if all(a is not None for a in arrs) and len({a.shape for a in arrs}) == 1:
            if len(present) == len(vals):
                out[key] = np.stack(arrs)
            else:
                fill = np.zeros_like(np.stack(arrs[:1])[0])
                data = np.stack(
                    [fill if v is _MISSING else np.asarray(v) for v in vals]
                )
                mask = np.zeros(data.shape, bool)
                mask[[v is _MISSING for v in vals]] = True
                out[key] = np.ma.masked_array(data, mask=mask)
        else:
            out[key] = [None if v is _MISSING else v for v in vals]
    return out


_KERNEL_DTYPES = {np.dtype(t) for t in (np.bool_, np.float32, np.float64)} | {
    np.dtype(f'{k}int{b}') for k in ('', 'u') for b in (8, 16, 32, 64)
}


def _writable(dtype):
    """Whether the generated kernels can store into this dtype."""
    return np.dtype(dtype) in _KERNEL_DTYPES
