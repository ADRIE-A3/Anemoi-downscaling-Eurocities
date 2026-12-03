#!/usr/bin/env python3
"""
37_check_sqrt_smoke.py -- go/no-go check of the sqrt-rain SMOKE run before the two full sqrt-rain trainings are started
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/37_check_sqrt_smoke.py
Run  : called by slurm/run_dry_and_sqrt.sh (login node, container, TEB-fixed image at /walps256_sqsh):
       python scripts/37_check_sqrt_smoke.py <smoke tag> <label> <reference tag> <reference label>
WHAT The smoke run = configs/dif_imf_dfv3_sqrtpr_smoke_x_parent.yaml (1 epoch from scratch, sqrt rain). Its members for 48 hours of the
     summer block (2022-07-25 and 2022-08-02, 2 members, AR(1) tau 6 h) are compared with the TEB-fixed EUROCITIES target and with the
     members of the existing drift-free v3 fine-tune (dif_imf_driftfree_v3_x_parent/jja20_ar6, same hours, first 2 members).
     PASS only if ALL hold (deliberately loose: a 1-epoch model is not expected to be good, only sane):
       C1 all values finite;                      C2 pr >= 0 everywhere and some pr > 0;
       C3 mean pr member / target in [0.5, 2];    C4 wet fraction (pr >= 0.1 mm/h) member / target in [0.5, 2];
       C5 member RMSE vs target <= 2 x the reference's member RMSE for huss, psl, tas, uas, vas, and <= 2.5 x for pr.
OUT  eval/sqrt_smoke_check.json and RESULT PASS|FAIL on stdout (exit 0 / 1).
v1 2026-12-03
"""
import sys, json, glob
import numpy as np
from anemoi.datasets import open_dataset
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
tag, lab, rtag, rlab = sys.argv[1:5]
def load(t, l):
    xs, ds = [], []
    for f in sorted(glob.glob(f"{RD}/inference/{t}/{l}/samples_r*.npy")):
        j = json.load(open(f[:-4] + ".json")); a = np.load(f, mmap_mode="r")
        xs.append(a); ds += [(d, k) for k, d in enumerate(j["dates"])]
    return xs, ds
S, sd = load(tag, lab); R, rd = load(rtag, rlab)
Y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr"); yd = [str(d) for d in Y.dates.astype("datetime64[s]")]
def stack(xs, ds, want, M):
    flat = [x for a in xs for x in range(a.shape[0])]
    out = []; ai = [(i, h) for i, a in enumerate(xs) for h in range(a.shape[0])]
    lut = {d: ai[n] for n, (d, k) in enumerate(ds)}
    for d in want:
        i, h = lut[d]; out.append(np.asarray(xs[i][h, :M], dtype=np.float64))
    return np.stack(out)      # (hours, M, 6, 65536)
want = [d for d, _ in sd]
s = stack(S, sd, want, 2); r = stack(R, rd, want, 2)
y = np.stack([np.asarray(Y[yd.index(d)], dtype=np.float64)[:, 0, :] for d in want])      # (hours, 6, 65536)
V = ["huss", "pr", "psl", "tas", "uas", "vas"]; ip = 1
res = {"hours": len(want), "members": 2}
res["C1_finite"] = bool(np.isfinite(s).all())
res["C2_pr_nonneg"] = bool((s[:, :, ip] >= 0).all() and (s[:, :, ip] > 0).any())
mp = float(s[:, :, ip].mean() / max(y[:, ip].mean(), 1e-12)); res["C3_mean_pr_ratio"] = mp
wet = float((s[:, :, ip] >= 0.1 / 3600).mean() / max((y[:, ip] >= 0.1 / 3600).mean(), 1e-12)); res["C4_wet_frac_ratio"] = wet
rm = {}
for k, v in enumerate(V):
    e_s = float(np.sqrt(((s[:, :, k] - y[:, None, k]) ** 2).mean())); e_r = float(np.sqrt(((r[:, :, k] - y[:, None, k]) ** 2).mean()))
    rm[v] = dict(rmse_smoke=e_s, rmse_reference=e_r, ratio=e_s / e_r)
res["C5_rmse"] = rm
ok5 = all(rm[v]["ratio"] <= (2.5 if v == "pr" else 2.0) for v in V)
ok = res["C1_finite"] and res["C2_pr_nonneg"] and 0.5 <= mp <= 2 and 0.5 <= wet <= 2 and ok5
res["RESULT"] = "PASS" if ok else "FAIL"
json.dump(res, open(f"{RD}/eval/sqrt_smoke_check.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("RESULT", res["RESULT"]); sys.exit(0 if ok else 1)
