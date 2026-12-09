#!/usr/bin/env python3
"""
Time read_asdf on Aurora files.

Usage: bench_read.py CASE FILE [FILE ...]

CASE is one of:
  default    the format's default columns, every row
  all        load='all', every row
  timeslice  maplogs: default columns of the z=0 timeslice (the final step's TIMESLICE nodes)
  maps       output_particle: default columns of MAPs with mult >= 100

All files are read in one call. Each case runs twice in the same process; the first call
also pays for loading (or compiling) the Numba kernels.
"""

import os
import sys
import time

import numpy as np

from abacusnbody.data import read_asdf
from abacusnbody.data.aurora.maplog import NODE_TIMESLICE


def peak_gb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) / 1e6
    return float('nan')


def main():
    case, files = sys.argv[1], sys.argv[2:]
    kwargs = {}
    if case == 'all':
        kwargs['load'] = 'all'
    elif case == 'timeslice':
        step = int(read_asdf(files[0], load=()).meta['FullStepNumber'])
        kwargs['where'] = lambda node_type, timestep: (
            (node_type == NODE_TIMESLICE) & (timestep == step)
        )
    elif case == 'maps':
        kwargs['where'] = lambda is_map, mult: is_map & (mult >= 100)
    elif case != 'default':
        raise SystemExit(f'unknown case {case!r}')

    size = sum(os.path.getsize(f) for f in files)
    for attempt in ('first', 'second'):
        t0 = time.perf_counter()
        t = read_asdf(files if len(files) > 1 else files[0], **kwargs)
        dt = time.perf_counter() - t0
        nbytes = sum(np.asarray(t[c]).nbytes for c in t.colnames)
        print(
            f'{case:9s} {attempt:6s} {len(files):3d} files {dt:7.2f} s  '
            f'{size / dt / 1e9:5.2f} GB/s compressed  {len(t):11d} rows  '
            f'output {nbytes / 1e9:6.2f} GB  peak RSS {peak_gb():6.1f} GB',
            flush=True,
        )
        del t


if __name__ == '__main__':
    main()
