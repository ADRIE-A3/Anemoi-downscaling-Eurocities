#!/usr/bin/env python3
"""
35_pr_sqrt_scale.py -- scale c of the square-root rain transform s = sqrt(pr / c): c = var(sqrt(max(pr, 0))) over the training years,
so that std(s) = 1 (pyshims/pr_transform.py)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/35_pr_sqrt_scale.py
Run  : login node, container, TEB-fixed image at /walps256_sqsh and v3 image at /dfv3_sqsh (~5 min):
       ANEMOI_EXTRA_BINDS=<tebfix sqsh>:/walps256_sqsh:image-src=/,<dfv3 sqsh>:/dfv3_sqsh:image-src=/ bash env/containers/run.sh python scripts/35_pr_sqrt_scale.py
WHAT every 7th hour of 2018-01-01T01 .. 2021-12-31T23 (5,009 h x 65,536 points): pr of y (TEB-fixed EUROCITIES) -> c; the same
     statistics are reported for the drift-free v3 target (pr should be bit-identical), x_parent and x_perfect (std(s) of the inputs
     with the same c), plus the fraction of negative pr, the maximum pr and the maximum s.
OUT  datasets/walps256/side/pr_sqrt_scale_train2018-2021.json   v1 2026-12-03
"""
import json, numpy as np
from anemoi.datasets import open_dataset
SQ = "/walps256_sqsh"
Z = {"y_tebfix": f"{SQ}/eurocities-y-walps256-2018-2022-tebfix.zarr", "y_dfv3": "/dfv3_sqsh/eurocities-y-dfv3-walps256-2018-2022-tebfix.zarr",
     "x_parent": f"{SQ}/eurocities-x-parent-walps256-2018-2022-tebfix.zarr", "x_perfect": f"{SQ}/eurocities-x-perfect-walps256-2018-2022-tebfix.zarr"}
OUT = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/side/pr_sqrt_scale_train2018-2021.json"
res = {}
for k, p in Z.items():
    d = open_dataset(p); ip = list(d.variables).index("pr"); dates = d.dates.astype("datetime64[s]")
    idx = np.where((dates >= np.datetime64("2018-01-01T01:00:00")) & (dates <= np.datetime64("2021-12-31T23:00:00")))[0][::7]
    n = 0; s1 = 0.0; s2 = 0.0; neg = 0; mx = 0.0; wet = 0
    for t in idx:
        pr = np.asarray(d[int(t)][ip], dtype=np.float64).ravel()
        neg += int((pr < 0).sum()); wet += int((pr >= 0.1 / 3600).sum()); mx = max(mx, float(pr.max()))
        s = np.sqrt(np.clip(pr, 0, None)); n += s.size; s1 += s.sum(); s2 += (s * s).sum()
    m = s1 / n; v = s2 / n - m * m
    res[k] = dict(n_hours=int(len(idx)), n_values=int(n), mean_sqrt_pr=m, var_sqrt_pr=v, frac_negative=neg / n, frac_wet_0p1mmh=wet / n, max_pr=mx)
    print(k, res[k], flush=True)
c = res["y_tebfix"]["var_sqrt_pr"]
for k in res:
    res[k]["std_s_with_c"] = float(np.sqrt(res[k]["var_sqrt_pr"] / c)); res[k]["mean_s_with_c"] = float(res[k]["mean_sqrt_pr"] / np.sqrt(c))
    res[k]["max_s_with_c"] = float(np.sqrt(res[k]["max_pr"] / c))
res["c"] = c; res["definition"] = "c = var(sqrt(max(pr,0))) of y_tebfix, every 7th hour 2018-01-01T01..2021-12-31T23; s = sqrt(pr/c) has std 1"
res["pr_identical_y_dfv3"] = bool(abs(res["y_dfv3"]["var_sqrt_pr"] - c) < 1e-12 * max(c, 1e-30) + 1e-18)
json.dump(res, open(OUT, "w"), indent=1); print("c =", c, "->", OUT)
