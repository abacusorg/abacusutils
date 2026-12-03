"""
Internal: dynamic Numba kernel generation. Fills in a string template to filter or
decode Aurora data types, then compiles it as Numba. Uses the field tables in
:mod:`._aurora_layouts`.

Two kinds of kernel are generated:

- A **decoder** per (layout, requested fields): one pass over the records, writing every
  requested field. Its source is written to a cache directory and imported from there,
  so that Numba's on-disk cache works across sessions; if the directory is not writable,
  it is compiled from a string instead (and recompiled each session).
- A **filter** per ``where`` function: the function's parameter names select fields;
  the kernel decodes only those fields for each record, calls the function, and copies
  the passing records. If Numba cannot compile the function, :func:`compile_where`
  returns a filter that evaluates it on decoded NumPy arrays instead.

All kernels are serial and release the GIL; callers parallelize over chunks.
"""

import contextlib
import hashlib
import importlib.util
import inspect
import os
import re
import sys
import tempfile
import threading
import warnings

import numba
import numpy as np

from ._aurora_layouts import LUTS

__all__ = ['decoder', 'compile_where', 'compact_by_mask']

_lock = threading.Lock()
_decoders = {}
# Numba's cache records the module a kernel was loaded as. Bump this whenever the naming
# or loading of generated modules changes, so that old cache entries are not reused.
_KERNEL_FORMAT = '1'


def _cache_dir():
    root = os.environ.get('ABACUSUTILS_CACHE_DIR')
    if not root:
        xdg = os.environ.get('XDG_CACHE_HOME') or os.path.join(
            os.path.expanduser('~'), '.cache'
        )
        root = os.path.join(xdg, 'abacusutils')
    return os.path.join(root, 'kernels')


def _names_in(names, exprs):
    return sorted(n for n in names if any(re.search(rf'\b{n}\b', e) for e in exprs))


def _file_holds(path, text):
    try:
        with open(path) as f:
            return f.read() == text
    except OSError:
        return False


def _load_kernel(source, stem, funcname):
    """Import ``funcname`` from ``source``, cached on disk under a content-addressed name."""
    digest = hashlib.sha1((_KERNEL_FORMAT + source).encode()).hexdigest()[:16]
    name = f'{stem}_{digest}'
    text = source.replace('{cache}', 'True')
    try:
        d = _cache_dir()
        path = os.path.join(d, name + '.py')
        # rewrite a truncated or foreign file rather than trust it
        if not _file_holds(path, text):
            os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=d, prefix=name, suffix='.tmp')
            try:
                with os.fdopen(fd, 'w') as f:
                    f.write(text)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        modname = f'_abacusnbody_kernel_{name}'
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, funcname)
    except Exception:
        # an unusable cache costs a compile per session, not a failure
        mod = type(sys)(name)
        exec(
            compile(source.replace('{cache}', 'False'), f'<{name}>', 'exec'),
            mod.__dict__,
        )
        return getattr(mod, funcname)


class Decoder:
    """Decode records ``w`` (shape ``(n, nwords)``, ``uint32``) into ``outs[name][off:off+n]``."""

    def __init__(self, layout, fields):
        self.layout = layout
        self.fields = tuple(fields)
        flds = [layout.fields[f] for f in self.fields]
        exprs = [e for f in flds for e in f.exprs]
        self.luts = _names_in(LUTS, exprs)
        self.extras = sorted({x for f in flds for x in f.extra})
        self.checked = [f for f in self.fields if layout.fields[f].wide]
        words = sorted({k for f in flds for k in f.words})

        args = ['w', 'off'] + [f'o_{f}' for f in self.fields] + self.luts + self.extras
        body = [f'    max_{f} = 0' for f in self.checked]
        body += ['    for i in range(w.shape[0]):']
        body += [f'        w{k} = np.int64(w[i, {k}])' for k in words]
        body += ['        j = off + i']
        for f, fld in zip(self.fields, flds):
            if f in self.checked:
                body += [
                    f'        v_{f} = {fld.exprs[0]}',
                    f'        max_{f} = max(max_{f}, v_{f})',
                    f'        o_{f}[j] = v_{f}',
                ]
            elif len(fld.exprs) == 1:
                body += [f'        o_{f}[j] = {fld.exprs[0]}']
            else:
                body += [
                    f'        o_{f}[j, {c}] = {e}' for c, e in enumerate(fld.exprs)
                ]
        ret = ''.join(f'max_{f}, ' for f in self.checked) or '0, '
        body += [f'    return ({ret})']
        source = (
            f'# Generated by abacusnbody.data._aurora_codegen for {layout.name}: '
            f'{", ".join(self.fields)}\n'
            'import numba\nimport numpy as np\n\n\n'
            '@numba.njit(nogil=True, cache={cache})\n'
            f'def decode({", ".join(args)}):\n' + '\n'.join(body) + '\n'
        )
        self.source = source
        self.kernel = _load_kernel(source, f'decode_{layout.name}', 'decode')

    def __call__(self, w, outs, off=0, extras=None):
        args = [outs[f] for f in self.fields] + [LUTS[n] for n in self.luts]
        args += [extras[n] for n in self.extras]
        maxes = self.kernel(w, off, *args)
        for f, m in zip(self.checked, maxes):
            info = np.iinfo(outs[f].dtype)
            if m > info.max:
                raise OverflowError(
                    f'{f}: value {m} does not fit {outs[f].dtype.name} range [{info.min}, {info.max}]'
                )


def decoder(layout, fields):
    """The (cached) fused decoder for these fields of this layout."""
    key = (layout.name, tuple(fields))
    with _lock:
        if key not in _decoders:
            _decoders[key] = Decoder(layout, fields)
        return _decoders[key]


@numba.njit(nogil=True, cache=True)
def compact_by_mask(w, mask, dst, n):
    """Append the records of ``w`` where ``mask`` is true to ``dst[n:]``; return the new n."""
    for i in range(w.shape[0]):
        if mask[i]:
            for k in range(w.shape[1]):
                dst[n, k] = w[i, k]
            n += 1
    return n


_FILTER = """
def kernel(w, dst, n, {extra_args}):
    for i in range(w.shape[0]):
{loads}
{decodes}
        if pred({args}):
            for k in range({nwords}):
                dst[n, k] = w[i, k]
            n += 1
    return n
"""


def _parameters(layout, pred):
    try:
        params = inspect.signature(pred).parameters
    except (TypeError, ValueError) as e:
        raise TypeError('`where` must be a function of field names') from e
    names = list(params)
    bad = [
        p
        for p in params.values()
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if bad or not names:
        raise TypeError(
            '`where` must take one or more field names as plain positional parameters'
        )
    comps = layout.components
    unknown = [n for n in names if n not in comps]
    if unknown:
        raise ValueError(f'unknown fields {unknown} in `where`; valid: {sorted(comps)}')
    return names, comps


class CompiledFilter:
    """Copy the records of ``w`` that pass the predicate to ``dst[n:]``; return the new n."""

    def __init__(self, layout, pred, names, comps):
        self.layout = layout
        exprs = {n: layout.fields[comps[n][0]].exprs[comps[n][1]] for n in names}
        flds = {comps[n][0] for n in names}
        self.luts = _names_in(LUTS, list(exprs.values()))
        self.extras = sorted({x for f in flds for x in layout.fields[f].extra})
        words = sorted({k for f in flds for k in layout.fields[f].words})
        src = _FILTER.format(
            extra_args=', '.join(self.luts + self.extras),
            loads='\n'.join(f'        w{k} = np.int64(w[i, {k}])' for k in words),
            decodes='\n'.join(f'        {n} = {e}' for n, e in exprs.items()),
            args=', '.join(names),
            nwords=layout.nwords,
        )
        # error_model='numpy': x / 0 gives inf or nan, as in NumPy, rather than raising
        ns = {'np': np, 'pred': numba.njit(inline='always', error_model='numpy')(pred)}
        exec(compile(src, '<where>', 'exec'), ns)
        self.kernel = numba.njit(nogil=True, error_model='numpy')(ns['kernel'])
        # Compile now, so that a function Numba cannot handle is detected up front.
        empty = np.zeros((0, layout.nwords), np.uint32)
        self.kernel(
            empty, empty.copy(), 0, *self._args({x: np.zeros(1) for x in self.extras})
        )

    def _args(self, extras):
        return [LUTS[n] for n in self.luts] + [extras[n] for n in self.extras]

    def __call__(self, w, dst, n, extras=None):
        return self.kernel(w, dst, n, *self._args(extras))


class NumpyFilter:
    """The fallback: decode the predicate's fields as arrays and call it on them."""

    def __init__(self, layout, pred, names, comps):
        self.pred = pred
        self.names = names
        self.comps = comps
        used = {comps[n][0] for n in names}
        self.fields = [f for f in layout.fields if f in used]
        self.decode = decoder(layout, self.fields)
        self.extras = self.decode.extras
        self.layout = layout

    def __call__(self, w, dst, n, extras=None):
        cols = {
            f: np.empty(
                self.layout.field_shape(f, len(w)),
                self.layout.field_dtype(f, np.float32),
            )
            for f in self.fields
        }
        self.decode(w, cols, 0, extras)
        args = []
        for name in self.names:
            f, c = self.comps[name]
            args.append(cols[f] if cols[f].ndim == 1 else cols[f][:, c])
        mask = np.asarray(self.pred(*args))
        if mask.shape != (len(w),):
            raise ValueError(
                f'`where` returned shape {mask.shape} for {len(w)} records; it must return '
                'one boolean per record'
            )
        return compact_by_mask(w, mask.astype(np.bool_, copy=False), dst, n)


def compile_where(layout, pred):
    """A filter for ``pred``: compiled by Numba if possible, NumPy otherwise."""
    pred = getattr(
        pred, 'py_func', pred
    )  # a function already decorated with numba.njit
    names, comps = _parameters(layout, pred)
    try:
        return CompiledFilter(layout, pred, names, comps)
    except (numba.core.errors.NumbaError, TypeError) as e:
        first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        warnings.warn(
            f'Numba could not compile `where` ({first}); evaluating it on NumPy arrays '
            'instead, which is slower. Use only arithmetic, comparisons, and & | ~ on the '
            'field arguments to get the compiled version.',
            stacklevel=3,
        )
        return NumpyFilter(layout, pred, names, comps)
