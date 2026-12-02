#!/usr/bin/env python3
"""
15_choose_blocks_6b.py -- choose the four continuous 14-day evaluation blocks of 2022 objectively from the TARGET (EUROCITIES y).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/15_choose_blocks_6b.py
Run  : login node, ~3-5 min (reads 4 hours per day of y through the Lustre-backed squashfs mount):
       ANEMOI_EXTRA_BINDS=<sqsh>:/walps256_sqsh:image-src=/ bash containers/run.sh python scripts/15_choose_blocks_6b.py
RULE (D6b-12, fixed before looking at any block score): domain-mean tas and pr from the 00/06/12/18 UTC hours of each day
  (all 65,536 points), 14-day running means; each window must lie inside one season's months of 2022
  (DJF = Jan-Feb 2022 or Dec 2022, MAM, JJA, SON):
    DJF: lowest mean tas (cold spell, valley cold pools / inversions)   MAM: highest mean pr
    JJA: highest mean tas (heatwave)                                    SON: highest mean pr (heavy-rain episodes)
  Blocks run from 00 UTC of the first day to 23 UTC of the 14th day (2022-12-31 ends at 22 UTC in the data).
OUTPUT docs/blocks_6b.json: {season: {start, end, mean_tas_K, mean_pr_mm_day, rule}} + the --blocks string for 11_sample_2022.py
"""
import json
import numpy as np
from anemoi.datasets import open_dataset
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr")
d = y.dates.astype("datetime64[s]")
hh = d.astype("datetime64[h]").astype(int) % 24
idx = np.where((d >= np.datetime64("2022-01-01T00")) & np.isin(hh, [0, 6, 12, 18]))[0]
V = list(y.variables); it, ip = V.index("tas"), V.index("pr")
tas, pr = [], []
for i in idx:
    a = np.asarray(y[int(i)])[:, 0, :]
    tas.append(float(a[it].mean())); pr.append(float(a[ip].mean()) * 3600 * 24)   # pr -> mm/day equivalent
days = d[idx].astype("datetime64[D]")
ud = np.unique(days)
T = np.array([np.mean([t for t, dd in zip(tas, days) if dd == u]) for u in ud])
P = np.array([np.mean([p for p, dd in zip(pr, days) if dd == u]) for u in ud])
mon = ud.astype("datetime64[M]").astype(int) % 12 + 1
SEAS = {"DJF": [1, 2, 12], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
out = {}
for s, (field, sign) in {"DJF": ("tas", -1), "MAM": ("pr", 1), "JJA": ("tas", 1), "SON": ("pr", 1)}.items():
    best = None
    for k in range(len(ud) - 13):
        win = slice(k, k + 14)
        mm = set(mon[win].tolist())
        if not mm <= set(SEAS[s]) or (s == "DJF" and (12 in mm) and (mm & {1, 2})):
            continue
        if (ud[k + 13] - ud[k]).astype(int) != 13:
            continue
        val = (T if field == "tas" else P)[win].mean()
        if best is None or sign * val > sign * best[0]:
            best = (val, k)
    k = best[1]
    out[s] = dict(start=f"{ud[k]}T00", end=f"{ud[k + 13]}T23", mean_tas_K=float(T[k:k + 14].mean()), mean_pr_mm_day=float(P[k:k + 14].mean()),
                  season_mean_tas_K=float(T[np.isin(mon, SEAS[s])].mean()), season_mean_pr_mm_day=float(P[np.isin(mon, SEAS[s])].mean()),
                  rule=f"{'lowest' if sign < 0 else 'highest'} 14-day mean domain {field}")
out["blocks_arg"] = ",".join(f"{v['start']}:{v['end']}" for k_, v in out.items() if k_ in SEAS)
json.dump(out, open(f"{RD}/docs/blocks_6b.json", "w"), indent=1)
print(json.dumps(out, indent=1))
