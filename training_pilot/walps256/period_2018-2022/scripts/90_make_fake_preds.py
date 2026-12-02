#!/usr/bin/env python3
"""
90_make_fake_preds.py -- TEST ONLY: write synthetic 2022 "predictions" with a known score, to test 07_evaluate_6a.py.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/90_make_fake_preds.py
Run  : inside slurm/91_test_eval.sbatch (CPU debug job; data staged in RAM)
Fake prediction E = (y + M.x) / 2  ->  E - y = (M.x - y) / 2, so the evaluation must report, for every variable, season,
region and edge band: RMSE ratio emulator/bilinear = 0.500 exactly and bias_emu = bias_bil / 2.
Writes inference/det6a_evaltest/fake/pred_2022-MM.npy + .json (same format as scripts/05_predict_2022.py).
The test folders inference/det6a_evaltest and eval/det6a_evaltest can be deleted after the test.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256"
OUTD = f"{RD}/inference/det6a_evaltest/fake"; os.makedirs(OUTD, exist_ok=True)
def work(m):
    from anemoi.datasets import open_dataset
    y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr"); x = open_dataset("/walps256_sqsh/eurocities-x-perfect-walps256-2018-2022.zarr")
    A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr(); d = y.dates.astype("datetime64[s]")
    idx = np.where(d.astype("datetime64[M]") == np.datetime64(f"2022-{m:02d}"))[0]; i0, i1 = int(idx[0]), int(idx[-1]) + 1
    Y = np.asarray(y[i0:i1], dtype=np.float64)[:, :, 0, :]; X = np.asarray(x[i0:i1], dtype=np.float64)[:, :, 0, :]; T = i1 - i0
    MX = (A @ X.reshape(T * 6, -1).T).T.reshape(T, 6, -1)
    np.save(f"{OUTD}/pred_2022-{m:02d}.npy", (0.5 * (Y + MX)).astype(np.float32))
    json.dump(dict(tag="det6a_evaltest", checkpoint="FAKE (y+M.x)/2", checkpoint_md5="none", month=f"2022-{m:02d}", n_hours=T),
              open(f"{OUTD}/pred_2022-{m:02d}.json", "w"))
    return m
if __name__ == "__main__":
    # open once in the main process BEFORE the Pool: anemoi-datasets starts a ProcessPoolExecutor for its usage
    # analytics at the first open_dataset of a process (usage/analytics.py:25,121); inside a daemonic Pool worker that
    # fails ("daemonic processes are not allowed to have children", first run job 24075761). Forked workers inherit
    # the already started executor and do not try to start it again (same pattern as 01_residual_stats.py).
    from anemoi.datasets import open_dataset
    open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr")
    t = time.time()
    with Pool(12) as p: print(sorted(p.map(work, range(1, 13))), f"{time.time() - t:.0f} s")
