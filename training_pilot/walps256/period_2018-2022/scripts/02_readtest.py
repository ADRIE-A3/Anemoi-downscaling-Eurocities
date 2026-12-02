#!/usr/bin/env python3
"""
02_readtest.py -- read throughput of zarr chunk files inside a squashfs mount (diagnostic, step 6).
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/02_readtest.py
Run  : inside the container, with a squashfs mounted at /walps256_sqsh (see slurm/02_readtest.sbatch).
       python 02_readtest.py <label>
Reads disjoint sets of y-zarr chunk files (1 hour each, ~1.15 MB) with 1, 8 and 32 threads, unbuffered, and prints MB/s.
Different file sets per test so the page cache does not flatter later tests.
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
D = "/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr/data"
lab = sys.argv[1] if len(sys.argv) > 1 else ""
def rd(f):
    with open(os.path.join(D, f), "rb", buffering=0) as h:
        return len(h.read())
def run(names, par):
    t = time.time()
    with ThreadPoolExecutor(par) as ex:
        b = sum(ex.map(rd, names))
    dt = time.time() - t
    print(f"[{lab}] threads={par:2d} files={len(names):4d} {b/1e6:7.0f} MB in {dt:6.1f} s -> {b/1e6/dt:7.1f} MB/s, {len(names)/dt:6.1f} files/s", flush=True)
off = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names = [f"{i}.0.0.0" for i in range(off, 43822, 11)]
run(names[:60], 1); run(names[60:460], 8); run(names[460:1460], 32)
