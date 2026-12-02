#!/usr/bin/env python3
"""
00_check_inputs.py -- 4c full-domain memory test: check that every input exists and fits together, BEFORE any GPU job.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/scripts/00_check_inputs.py
Run  : (login node, ~1 min; only metadata + the interpolation matrix are read)
       ANEMOI_EXTRA_BINDS=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/full1420_zarr_201907.sqsh:/full1420_sqsh:image-src=/ \
       bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 00_check_inputs.py
Also run automatically as the first step of slurm/memtest.sbatch (the job stops if a check fails).
CHECKS (each prints PASS or FAIL; exit code 1 on any FAIL)
  C1 the squashfs is mounted at /full1420_sqsh and holds the 4 zarrs named in configs/memtest_full.yaml
  C2 each zarr opens with anemoi-datasets; 744 hourly dates 2019-07-01T01..08-01T00, identical in all 4
  C3 y and f have 1420x1420 = 2,016,400 points (field_shape 1420x1420), x_perfect/x_parent the same coarse size
  C4 variables: x == y == [huss pr psl tas uas vas]; f == the 14 forcing names used in the walps256 config
  C5 interpolation matrix (side/interp_x_to_y.npz) has shape (n_y, n_x), rows sum to 1, 4 weights per row
  C6 residual statistics file (walps256 one, see DECISIONS) exists and has the 6 variables
Prints sizes useful for the memory estimate (points, chunk layout).
"""
import sys, os, json
import numpy as np, scipy.sparse as sp
from anemoi.datasets import open_dataset

MNT = "/full1420_sqsh"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/data/side"
NAMES = {"y": "eurocities-y-201907.zarr", "x_perfect": "eurocities-x-perfect-201907.zarr",
         "x_parent": "eurocities-x-parent-201907.zarr", "f": "eurocities-f-201907.zarr"}
RES = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/residual_stats_x_perfect_train201907.npy"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
FV = ['cos_julian_day', 'cos_latitude', 'cos_local_time', 'cos_longitude', 'insolation', 'land_fraction_nolakes', 'orog', 'orog_diff', 'sea_fraction', 'sfturf', 'sin_julian_day', 'sin_latitude', 'sin_local_time', 'sin_longitude']
fails = []
def check(name, ok, msg=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + msg if msg else ""), flush=True)
    if not ok: fails.append(name)

present = sorted(os.listdir(MNT)) if os.path.isdir(MNT) else []
check("C1 squashfs mounted with the 4 zarrs", all(n in present for n in NAMES.values()), "found: %s" % present)
if fails:
    sys.exit(1)
ds = {k: open_dataset(os.path.join(MNT, n)) for k, n in NAMES.items()}
d0 = ds["y"].dates
check("C2 744 hourly dates 2019-07-01T01..08-01T00, same in all",
      len(d0) == 744 and str(d0[0]).startswith("2019-07-01T01") and str(d0[-1]).startswith("2019-08-01T00")
      and all(np.array_equal(d.dates, d0) for d in ds.values()), "%s .. %s (%d)" % (d0[0], d0[-1], len(d0)))
ny, nf = ds["y"].shape[-1], ds["f"].shape[-1]
nxp, nxa = ds["x_perfect"].shape[-1], ds["x_parent"].shape[-1]
check("C3 y/f 1420x1420 points, x_perfect == x_parent coarse size",
      ny == nf == 1420 * 1420 and tuple(ds["y"].field_shape) == (1420, 1420) and nxp == nxa,
      "y %s f %s x %s/%s field_shape y %s x %s" % (ny, nf, nxp, nxa, ds["y"].field_shape, ds["x_perfect"].field_shape))
check("C4 variables x == y == 6 vars, f == 14 forcings",
      list(ds["y"].variables) == VARS and list(ds["x_perfect"].variables) == VARS and list(ds["x_parent"].variables) == VARS
      and list(ds["f"].variables) == FV, "f: %s" % list(ds["f"].variables))
ip = os.path.join(SIDE, "interp_x_to_y.npz")
if os.path.exists(ip):
    A = sp.load_npz(ip).tocsr(); rs = np.asarray(A.sum(1)).ravel(); nnz = np.diff(A.indptr)
    check("C5 interp matrix shape (n_y, n_x), rows sum 1, 4 weights/row",
          A.shape == (ny, nxp) and np.abs(rs - 1).max() < 1e-6 and (nnz == 4).all(),
          "shape %s, rowsum %.6f..%.6f, nnz/row %d..%d, file %s" % (A.shape, rs.min(), rs.max(), nnz.min(), nnz.max(), ip))
else:
    check("C5 interp matrix exists", False, "%s missing; side files present: %s" % (ip, sorted(os.listdir(SIDE)) if os.path.isdir(SIDE) else "no side dir"))
st = np.load(RES, allow_pickle=True).item() if os.path.exists(RES) else {}
check("C6 residual statistics file", bool(st) and all(v in st.get("stdev", {}) for v in VARS), RES)
for k, d in ds.items():
    z = d.zarr if hasattr(d, "zarr") else None
    print("  %-10s shape %s  dtype %s" % (k, d.shape, d.dtype))
print("ALL PASS" if not fails else "FAILED: %s" % fails)
sys.exit(1 if fails else 0)
