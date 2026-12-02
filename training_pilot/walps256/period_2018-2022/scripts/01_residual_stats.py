#!/usr/bin/env python3
"""
01_residual_stats.py -- residual statistics of y - M.x over the 2018-2021 TRAINING years (step 6, decision D8).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/01_residual_stats.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022 && sbatch slurm/01_residual_stats.sbatch
       (CPU 'debug' partition, 1 node, 32 cores, 30 min limit). Runs inside the anemoi container with the
       walps256 2018-2022 squashfs mounted at /walps256_sqsh.
Template: det_201907/scripts/01_residual_stats.py (July 2019 only). Same maths and output format. Changes:
  - period: train 2018-01-01T01 .. 2021-12-31T23 (35,063 h); validation 2022-01-01T00 .. 2022-12-31T22 (8,759 h).
    2022-12-31T23 is not in the zarrs and is never used (D8).
  - streamed per calendar month by parallel worker processes (NWORK, default 16, ~4 GB each) instead of loading
    everything at once (y alone is 43,822 x 6 x 65,536 values = 69 GB in float32).
  - mean/stdev are merged from per-month (n, mean, M2) with the Chan et al. pairwise formula: numerically safe in
    float64 (no E[r^2] - E[r]^2 cancellation).
  - extra diagnostics: monthly residual std (seasonality, x_perfect vs x_parent), and the bilinear-baseline RMSE/bias
    on 2022 per season (DJF = Jan, Feb, Dec 2022; MAM; JJA; SON) and for the whole year.

WHAT IT DOES
  For each coarse input variant (x_perfect, x_parent):
    1. reads y (2.5 km target, 65,536 pts) and x (12.5 km input, 3,249 pts) month by month,
    2. interpolates x to the fine grid with the SAME sparse matrix the model uses
       (interp_x_to_y.npz = hardware.files.truncation -> model A_down),
    3. accumulates the residual r = y - M.x per variable; the statistics use TRAINING HOURS ONLY,
    4. stores mean / stdev / minimum / maximum per variable in the dict format anemoi-core ds-collab expects
       (downscalingdatamodule.py:37-93): {"mean": {var: float}, "stdev": {...}, "maximum": {...}, "minimum": {...}},
       saved with np.save(..., allow_pickle) and loaded with np.load(...).item().
  CHECK 1  first hour of the first month, both variants: the sparse matmul equals an explicit loop over the 4 stored
           weights per row.
  CHECK 2  dates: 43,822 hourly dates, step exactly 1 h, 35,063 training + 8,759 validation hours, no 2022-12-31T23.
  CHECK 3  zarr statistics period (root attrs statistics_start_date / statistics_end_date written by
           anemoi-datasets) is 2018-01-01T01 .. 2021-12-31T23 for y, x_perfect, x_parent and f; same dates in all 4.
  Any failed check stops the script (assert) before anything is written.
  It prints the new residual std next to the July-2019-only values used in step 4.

OUTPUT (in /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/)
  residual_stats_x_perfect_train2018-2021.npy, residual_stats_x_parent_train2018-2021.npy,
  residual_stats_train2018-2021_summary.json (stats, monthly residual std, 2022 bilinear scores, check results)
  The July-only files (*_train201907.npy) are left untouched.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp

SQ = os.environ.get("WALPS_SQSH_MOUNT", "/walps256_sqsh")
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256"
ZY = f"{SQ}/eurocities-y-walps256-2018-2022.zarr"
ZX = {"x_perfect": f"{SQ}/eurocities-x-perfect-walps256-2018-2022.zarr",
      "x_parent": f"{SQ}/eurocities-x-parent-walps256-2018-2022.zarr"}
ZF = f"{SQ}/eurocities-f-walps256-2018-2022.zarr"
TRAIN = ("2018-01-01T01:00:00", "2021-12-31T23:00:00")
VALID = ("2022-01-01T00:00:00", "2022-12-31T22:00:00")
N_TRAIN_EXP, N_VALID_EXP = 35063, 8759
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
NWORK = int(os.environ.get("NWORK", "16"))

_G = {}
def _init():
    """Per worker: open the datasets once; 1 blosc thread per worker (OMP/BLAS threads are set in the sbatch)."""
    from anemoi.datasets import open_dataset
    try:
        import numcodecs.blosc as nb
        nb.set_nthreads(1)
    except Exception:
        pass
    _G["y"] = open_dataset(ZY)
    _G["x"] = {k: open_dataset(v) for k, v in ZX.items()}
    _G["A"] = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()


def _moments(r):
    """r: float64 array -> n, mean, M2 (sum of squared deviations from the mean), min, max."""
    m = r.mean()
    return dict(n=int(r.size), mean=float(m), M2=float(((r - m) ** 2).sum()), min=float(r.min()), max=float(r.max()))


def work(task):
    """One calendar month: residual moments per variant and variable; for 2022 months also the bilinear errors."""
    i0, i1, ym, is_valid, check1 = task
    t0 = time.time()
    A = _G["A"]
    Y = np.asarray(_G["y"][i0:i1], dtype=np.float32)[:, :, 0, :]          # (T, 6, 65536)
    out = dict(ym=ym, i0=i0, i1=i1, valid=is_valid, T=i1 - i0, var={}, ymom={})
    for k in range(Y.shape[1]):
        out["ymom"][k] = _moments(Y[:, k].astype(np.float64))
    for key, xd in _G["x"].items():
        X = np.asarray(xd[i0:i1], dtype=np.float64)[:, :, 0, :]           # (T, 6, 3249)
        T, V, Nx = X.shape
        MX = (A @ X.reshape(T * V, Nx).T).T.reshape(T, V, -1)              # (T, 6, 65536) float64
        if check1:
            man = np.zeros((V, A.shape[0]))
            for row in range(A.shape[0]):
                s, e = A.indptr[row], A.indptr[row + 1]
                man[:, row] = X[0][:, A.indices[s:e]] @ A.data[s:e]
            out.setdefault("check1", {})[key] = float(np.abs(man - MX[0]).max())
        res = {}
        for k in range(V):
            r = Y[:, k].astype(np.float64) - MX[:, k]
            d = _moments(r)
            if is_valid:   # bilinear baseline on validation hours: the error of M.x is -r
                d["sse"] = float((r ** 2).sum()); d["sum"] = float(r.sum())
            res[k] = d
        out["var"][key] = res
        del MX, X
    out["sec"] = time.time() - t0
    return out


def merge(parts):
    """Chan et al. pairwise merge of a list of (n, mean, M2, min, max) -> n, mean, std (population), min, max."""
    n, mean, M2, mn, mx = 0, 0.0, 0.0, np.inf, -np.inf
    for p in parts:
        nb, mb, M2b = p["n"], p["mean"], p["M2"]
        if n == 0:
            n, mean, M2 = nb, mb, M2b
        else:
            d = mb - mean; nt = n + nb
            mean += d * nb / nt
            M2 += M2b + d * d * n * nb / nt
            n = nt
        mn, mx = min(mn, p["min"]), max(mx, p["max"])
    return dict(n=n, mean=mean, std=float(np.sqrt(M2 / n)), min=mn, max=mx)


def main():
    import zarr
    from anemoi.datasets import open_dataset
    y = open_dataset(ZY)
    VARS = list(y.variables)
    dates = y.dates.astype("datetime64[s]")
    checks = {}
    # ---- CHECK 2: dates and hour counts
    dt = np.diff(dates).astype(int)
    itr = np.where((dates >= np.datetime64(TRAIN[0])) & (dates <= np.datetime64(TRAIN[1])))[0]
    iva = np.where((dates >= np.datetime64(VALID[0])) & (dates <= np.datetime64(VALID[1])))[0]
    c2 = dict(n_dates=int(len(dates)), first=str(dates[0]), last=str(dates[-1]), all_step_3600s=bool((dt == 3600).all()),
              n_train=int(len(itr)), n_valid=int(len(iva)),
              has_2022_12_31T23=bool((dates == np.datetime64("2022-12-31T23:00:00")).any()))
    c2["pass"] = bool(c2["all_step_3600s"] and c2["n_train"] == N_TRAIN_EXP and c2["n_valid"] == N_VALID_EXP
                      and not c2["has_2022_12_31T23"] and itr[-1] + 1 == iva[0])
    print("CHECK 2 dates:", c2, flush=True); checks["check2_dates"] = c2
    assert c2["pass"], "CHECK 2 FAIL"
    # ---- CHECK 3: zarr statistics period for y, x, f (+ identical dates and variable order)
    c3 = {}
    for name, path in [("y", ZY), ("x_perfect", ZX["x_perfect"]), ("x_parent", ZX["x_parent"]), ("f", ZF)]:
        d = open_dataset(path)
        assert (d.dates.astype("datetime64[s]") == dates).all(), f"dates differ for {name}"
        if name.startswith("x"):
            assert list(d.variables) == VARS, (name, d.variables, VARS)
        at = zarr.open(path, mode="r").attrs.asdict()
        c3[name] = dict(statistics_start_date=str(at.get("statistics_start_date")),
                        statistics_end_date=str(at.get("statistics_end_date")))
    ok3 = all(v["statistics_start_date"].startswith("2018-01-01T01") and v["statistics_end_date"].startswith("2021-12-31T23")
              for v in c3.values())
    c3["pass"] = bool(ok3)
    print("CHECK 3 zarr statistics period:", c3, flush=True); checks["check3_zarr_stats_period"] = c3
    assert ok3, "CHECK 3 FAIL"

    # ---- one task per calendar month (no month crosses the train/valid border: 2022-01-01T00 starts a month)
    ym = dates.astype("datetime64[M]")
    tasks = []
    for j, m in enumerate(np.unique(ym)):
        idx = np.where(ym == m)[0]
        is_valid = bool(dates[idx[0]] >= np.datetime64(VALID[0]))
        assert is_valid == bool(dates[idx[-1]] >= np.datetime64(VALID[0])), "month crosses train/valid border"
        tasks.append((int(idx[0]), int(idx[-1]) + 1, str(m), is_valid, j == 0))
    print(f"{len(tasks)} month tasks, {NWORK} workers", flush=True)
    t0 = time.time()
    parts = []
    with Pool(NWORK, initializer=_init) as pool:
        for p in pool.imap_unordered(work, tasks):
            parts.append(p)
            print(f"  done {p['ym']} ({p['T']} h, valid={p['valid']}) in {p['sec']:.0f} s", flush=True)
    parts.sort(key=lambda p: p["i0"])
    print(f"all months in {time.time() - t0:.0f} s", flush=True)
    assert sum(p["T"] for p in parts if not p["valid"]) == N_TRAIN_EXP
    assert sum(p["T"] for p in parts if p["valid"]) == N_VALID_EXP

    # ---- CHECK 1
    c1 = parts[0]["check1"]
    print("CHECK 1 max |sparse - explicit loop| (first hour; psl in Pa dominates):", c1)
    assert all(v < 1e-6 for v in c1.values()), "CHECK 1 FAIL"
    checks["check1_maxabs"] = c1

    tr = [p for p in parts if not p["valid"]]
    va = [p for p in parts if p["valid"]]
    summary = dict(script=os.path.abspath(__file__), created=time.strftime("%Y-%m-%dT%H:%M:%S"), train_period=TRAIN,
                   valid_period=VALID, n_train=N_TRAIN_EXP, n_valid=N_VALID_EXP, variables=VARS, checks=checks,
                   zarrs=dict(y=ZY, f=ZF, **ZX), seconds_per_month=[p["sec"] for p in parts])
    summary["train_y_full_field"] = {v: merge([p["ymom"][k] for p in tr]) for k, v in enumerate(VARS)}
    for key in ZX:
        f_old = f"{SIDE}/residual_stats_{key}_train201907.npy"
        old = np.load(f_old, allow_pickle=True).item() if os.path.exists(f_old) else None
        st = {"mean": {}, "stdev": {}, "maximum": {}, "minimum": {}}
        for k, v in enumerate(VARS):
            m = merge([p["var"][key][k] for p in tr])
            st["mean"][v], st["stdev"][v], st["maximum"][v], st["minimum"][v] = m["mean"], m["std"], m["max"], m["min"]
        out = f"{SIDE}/residual_stats_{key}_train2018-2021.npy"
        np.save(out, st, allow_pickle=True)
        back = np.load(out, allow_pickle=True).item()
        assert back["stdev"]["tas"] == st["stdev"]["tas"] and set(back) == {"mean", "stdev", "maximum", "minimum"}
        monthly = {v: {p["ym"]: float(np.sqrt(p["var"][key][k]["M2"] / p["var"][key][k]["n"])) for p in parts}
                   for k, v in enumerate(VARS)}
        bil = {}
        for k, v in enumerate(VARS):
            d = {}
            for sname in ["DJF", "MAM", "JJA", "SON", "year"]:
                sel = [p for p in va if sname == "year" or SEASON[int(p["ym"][5:7])] == sname]
                n = sum(p["var"][key][k]["n"] for p in sel)
                d[sname] = dict(rmse=float(np.sqrt(sum(p["var"][key][k]["sse"] for p in sel) / n)),
                                bias=float(-sum(p["var"][key][k]["sum"] for p in sel) / n), n_hours=int(n // 65536))
            bil[v] = d
        summary[key] = dict(file=out, stats=st, monthly_residual_std=monthly, valid2022_bilinear=bil,
                            stats_train201907=old)
        print(f"\n[{key}] saved {out}")
        print(f"  {'var':5s} {'res_mean':>11s} {'res_std':>11s} {'std_Jul19':>11s} {'ratio':>6s} {'res_min':>11s} "
              f"{'res_max':>11s} {'RMSEbil22':>11s} {'DJF22':>10s} {'JJA22':>10s}")
        for v in VARS:
            so = old["stdev"][v] if old else np.nan
            print(f"  {v:5s} {st['mean'][v]:11.4e} {st['stdev'][v]:11.4e} {so:11.4e} {st['stdev'][v] / so:6.2f} "
                  f"{st['minimum'][v]:11.4e} {st['maximum'][v]:11.4e} {bil[v]['year']['rmse']:11.4e} "
                  f"{bil[v]['DJF']['rmse']:10.3e} {bil[v]['JJA']['rmse']:10.3e}")
    js = f"{SIDE}/residual_stats_train2018-2021_summary.json"
    with open(js, "w") as f:
        json.dump(summary, f, indent=1)
    print("\nwrote", js)
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
