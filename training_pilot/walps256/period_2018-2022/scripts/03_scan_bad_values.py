#!/usr/bin/env python3
"""
03_scan_bad_values.py -- scan the walps256 2018-2022 TARGET y (and x_perfect / x_parent) for physically impossible values.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/03_scan_bad_values.py
Run  : sbatch slurm/03_scan_bad_values.sbatch     (CPU debug partition; data staged into RAM; ~5 min)
Why  : 01_residual_stats.py found a y - M.x huss residual of -0.23 kg/kg, and the zarr's own statistics give
       y huss minimum -0.2326 kg/kg (x_perfect -0.0046, x_parent +6.5e-5). Negative specific humidity is impossible;
       at a residual std of 3e-4 kg/kg such a value is ~760 std away and would dominate the MSE loss where it occurs.
LIMITS (flag if outside):  huss [0, 0.05] kg/kg; pr >= 0 kg m-2 s-1; psl [85000, 110000] Pa; tas [200, 330] K;
                           |uas|, |vas| <= 60 m/s
OUTPUT  logs/03_scan_bad_values_<jobid>.out (printed tables) and
        docs/bad_values_scan_2018-2022.json: per dataset/variable total count, number of affected hours and points,
        counts per month, the 30 worst values (date, point index, row/col in the 256x256 grid, lat/lon, value, median
        of the 8 neighbours at that hour, y only), and the full list of affected (date, point) pairs if fewer than 20,000.
"""
import json, os, time
from multiprocessing import Pool
import numpy as np

SQ = "/walps256_sqsh"
Z = {"y": f"{SQ}/eurocities-y-walps256-2018-2022.zarr", "x_perfect": f"{SQ}/eurocities-x-perfect-walps256-2018-2022.zarr",
     "x_parent": f"{SQ}/eurocities-x-parent-walps256-2018-2022.zarr"}
LIM = {"huss": (0.0, 0.05), "pr": (0.0, np.inf), "psl": (85000.0, 110000.0), "tas": (200.0, 330.0),
       "uas": (-60.0, 60.0), "vas": (-60.0, 60.0)}
OUT = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/docs/bad_values_scan_2018-2022.json"
_G = {}
def _init():
    from anemoi.datasets import open_dataset
    _G.update({k: open_dataset(p) for k, p in Z.items()})

def work(t):
    i0, i1 = t
    out = {}
    for k in Z:
        d = _G[k]; V = list(d.variables)
        a = np.asarray(d[i0:i1])[:, :, 0, :]          # (T, 6, N)
        for j, v in enumerate(V):
            lo, hi = LIM[v]
            bad = (a[:, j] < lo) | (a[:, j] > hi) | ~np.isfinite(a[:, j])
            if bad.any():
                tt, pp = np.nonzero(bad)
                vals = a[:, j][tt, pp]
                nb = []
                if k == "y":                           # neighbour median on the 256x256 grid
                    for t_, p_, in zip(tt, pp):
                        r, c = divmod(int(p_), 256)
                        f = a[t_, j].reshape(256, 256)
                        w = f[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].ravel()
                        w = np.delete(w, np.argmin(np.abs(w - f[r, c])))
                        nb.append(float(np.median(w)))
                out[(k, v)] = dict(t=(tt + i0).tolist(), p=pp.tolist(), val=vals.astype(float).tolist(), nb=nb)
    return out

def main():
    from anemoi.datasets import open_dataset
    y = open_dataset(Z["y"]); dates = y.dates.astype("datetime64[s]")
    # grid of each dataset: y is 256 x 256 (fine), x_perfect / x_parent are 57 x 57 (coarse)
    # (fixed 2026-11-27 after the first run, job 24073751, labelled x points with the fine-grid lat/lon and width 256)
    GRID = {k: (open_dataset(p).latitudes, open_dataset(p).longitudes, 256 if k == "y" else 57) for k, p in Z.items()}
    ym = dates.astype("datetime64[M]")
    tasks = [(int(np.where(ym == m)[0][0]), int(np.where(ym == m)[0][-1]) + 1) for m in np.unique(ym)]
    t0 = time.time()
    acc = {}
    with Pool(16, initializer=_init) as pool:
        for o in pool.imap_unordered(work, tasks):
            for key, d in o.items():
                a = acc.setdefault(key, dict(t=[], p=[], val=[], nb=[]))
                for f in a: a[f] += d[f]
    print(f"scanned {len(dates)} hours x 3 datasets in {time.time() - t0:.0f} s")
    rep = dict(limits={k: [float(x) for x in v] for k, v in LIM.items()}, n_hours=int(len(dates)), results={})
    if not acc:
        print("NO VALUES OUTSIDE THE LIMITS")
    for (k, v), a in sorted(acc.items()):
        t = np.array(a["t"]); p = np.array(a["p"]); val = np.array(a["val"])
        lo, hi = LIM[v]
        sev = np.where(val < lo, lo - val, val - hi)
        order = np.argsort(-sev)[:30]
        months = {}
        for m in dates[t].astype("datetime64[M]").astype(str):
            months[m] = months.get(m, 0) + 1
        lat, lon, W = GRID[k]
        worst = [dict(date=str(dates[t[i]]), point=int(p[i]), row=int(p[i] // W), col=int(p[i] % W),
                      lat=float(lat[p[i]]), lon=float(lon[p[i]]), value=float(val[i]),
                      nb_median=(a["nb"][i] if a["nb"] else None)) for i in order]
        r = dict(count=int(len(t)), n_hours=int(len(np.unique(t))), n_points=int(len(np.unique(p))),
                 in_train=int((dates[t] <= np.datetime64("2021-12-31T23:00:00")).sum()), per_month=months, worst=worst)
        if len(t) < 20000:
            r["all"] = [[str(dates[ti]), int(pi), float(vi)] for ti, pi, vi in zip(t, p, val)]
        rep["results"][f"{k}:{v}"] = r
        print(f"\n{k}:{v} outside [{lo}, {hi}]: {r['count']} values, {r['n_hours']} hours, {r['n_points']} points, "
              f"{r['in_train']} in the training years")
        print("  per month:", months)
        for w in worst[:10]:
            print(f"  {w['date']} pt {w['point']} (row {w['row']}, col {w['col']}, {w['lat']:.3f}N {w['lon']:.3f}E) "
                  f"value {w['value']:.5g}  neighbours median {w['nb_median']}")
    json.dump(rep, open(OUT, "w"), indent=1)
    print("\nwrote", OUT)

if __name__ == "__main__":
    main()
