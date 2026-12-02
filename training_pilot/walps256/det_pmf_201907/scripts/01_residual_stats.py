#!/usr/bin/env python3
"""
01_residual_stats.py -- residual statistics of y - M.x for the walps256 debug run.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/01_residual_stats.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh \
           python 01_residual_stats.py            (login node, CPU, ~1 min)

WHAT IT DOES
  For each coarse input variant (x_perfect, x_parent):
    1. opens y (2.5 km target, 65,536 pts) and x (12.5 km input, 3,249 pts) zarrs,
    2. interpolates x to the fine grid with the SAME sparse matrix the model uses
       (interp_x_to_y.npz = hardware.files.truncation -> model A_down),
    3. computes the residual r = y - M.x per variable, over TRAINING HOURS ONLY
       (2019-07-01T01 -> 2019-07-25T23, 599 hours; validation hours are excluded),
    4. stores mean / stdev / minimum / maximum per variable in the dict format that
       anemoi-core ds-collab expects (downscalingdatamodule.py:37-93):
           {"mean": {var: float}, "stdev": {...}, "maximum": {...}, "minimum": {...}}
       saved with np.save(..., allow_pickle) -> loaded with np.load(...).item().
  It also
    - re-computes M.x for 3 hours with an independent loop over the 4 stored weights
      per row (not the sparse matmul) and checks both agree (CHECK 1),
    - reports the bilinear-baseline RMSE (M.x vs y) on the VALIDATION hours
      (2019-07-26T00 -> 2019-08-01T00) -> the bar the emulator must beat (CHECK 2 later),
    - writes a JSON summary next to the .npy files.

WHERE THE OUTPUT IS USED
  hardware.paths.residual_statistics + hardware.files.residual_statistics in the
  training config. Only variables listed in data.residual_fields use these numbers;
  the normaliser (multi_dataset_normalizer.FieldNormalizer) turns them into
  _norm_mul/_norm_add buffers that are saved inside every checkpoint.

OUTPUT (in datasets/walps256/data/side/sub_walps256/)
  residual_stats_x_perfect_train201907.npy, residual_stats_x_parent_train201907.npy,
  residual_stats_train201907_summary.json
"""
import json
import numpy as np
import scipy.sparse as sp
from anemoi.datasets import open_dataset

BASE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data"
SIDE = f"{BASE}/side/sub_walps256"
TRAIN = ("2019-07-01T01:00:00", "2019-07-25T23:00:00")
VALID = ("2019-07-26T00:00:00", "2019-08-01T00:00:00")

A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()          # (65536, 3249)
y_all = open_dataset(f"{BASE}/zarr/eurocities-y-walps256-201907.zarr")
VARS = list(y_all.variables)
dates = y_all.dates.astype("datetime64[s]")
itr = np.where((dates >= np.datetime64(TRAIN[0])) & (dates <= np.datetime64(TRAIN[1])))[0]
iva = np.where((dates >= np.datetime64(VALID[0])) & (dates <= np.datetime64(VALID[1])))[0]
print(f"variables {VARS}; train hours {len(itr)} ({dates[itr[0]]}..{dates[itr[-1]]}); "
      f"valid hours {len(iva)} ({dates[iva[0]]}..{dates[iva[-1]]})")
Y = y_all[:, :, 0, :].astype(np.float64)                     # (744, 6, 65536)

summary = {"train_period": TRAIN, "valid_period": VALID, "n_train": int(len(itr)),
           "n_valid": int(len(iva)), "variables": VARS}
for variant in ["x-perfect", "x-parent"]:
    xd = open_dataset(f"{BASE}/zarr/eurocities-{variant}-walps256-201907.zarr")
    assert list(xd.variables) == VARS, (xd.variables, VARS)
    assert (xd.dates.astype("datetime64[s]") == dates).all()
    X = xd[:, :, 0, :].astype(np.float64)                     # (744, 6, 3249)
    # M.x for all hours and variables: (65536,3249) @ (3249, 744*6)
    MX = (A @ X.reshape(-1, X.shape[-1]).T).T.reshape(Y.shape)
    # CHECK 1: independent recomputation using the 4 stored weights per row
    for t in [0, 300, 743]:
        man = np.zeros((len(VARS), A.shape[0]))
        for row in range(A.shape[0]):
            s, e = A.indptr[row], A.indptr[row + 1]
            man[:, row] = X[t][:, A.indices[s:e]] @ A.data[s:e]
        err = np.abs(man - MX[t]).max()
        assert err < 1e-6 * max(1.0, np.abs(MX[t]).max()), err
    print(f"[{variant}] CHECK 1 pass: sparse matmul == explicit 4-weight loop (3 hours)")
    R = Y - MX
    Rt = R[itr]
    st = {"mean": {}, "stdev": {}, "maximum": {}, "minimum": {}}
    for k, v in enumerate(VARS):
        r = Rt[:, k, :]
        st["mean"][v] = float(r.mean()); st["stdev"][v] = float(r.std())
        st["maximum"][v] = float(r.max()); st["minimum"][v] = float(r.min())
    key = variant.replace("-", "_")
    out = f"{SIDE}/residual_stats_{key}_train201907.npy"
    np.save(out, st, allow_pickle=True)
    back = np.load(out, allow_pickle=True).item()
    assert back["stdev"]["tas"] == st["stdev"]["tas"]
    rmse_bil = {v: float(np.sqrt(((R[iva][:, k, :]) ** 2).mean())) for k, v in enumerate(VARS)}
    std_y = {v: float(Y[itr][:, k, :].std()) for k, v in enumerate(VARS)}
    summary[key] = {"file": out, "stats": st, "valid_rmse_bilinear": rmse_bil,
                    "train_std_y_full_field": std_y}
    print(f"[{variant}] saved {out}")
    print(f"  {'var':5s} {'res_mean':>12s} {'res_std':>12s} {'res_min':>12s} {'res_max':>12s} "
          f"{'std(y)':>12s} {'RMSE_bilin_valid':>16s}")
    for v in VARS:
        print(f"  {v:5s} {st['mean'][v]:12.4e} {st['stdev'][v]:12.4e} {st['minimum'][v]:12.4e} "
              f"{st['maximum'][v]:12.4e} {std_y[v]:12.4e} {rmse_bil[v]:16.4e}")
with open(f"{SIDE}/residual_stats_train201907_summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print("wrote", f"{SIDE}/residual_stats_train201907_summary.json")
