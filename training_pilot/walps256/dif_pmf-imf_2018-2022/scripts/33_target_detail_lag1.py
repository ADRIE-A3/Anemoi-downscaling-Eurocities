#!/usr/bin/env python3
"""
33_target_detail_lag1.py -- hour-to-hour autocorrelation of the TARGET detail per variable, to choose a decorrelation time tau per variable
for the AR(1) starting noise (user request 2026-12-03: rain and wind come out too smooth with one tau = 6 h for all variables)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/33_target_detail_lag1.py
Run  : login node, ~1 min: ANEMOI_EXTRA_BINDS=<TEB-fixed image>:/walps256_sqsh:image-src=/ bash ../../../env/containers/run.sh python scripts/33_target_detail_lag1.py
WHAT  detail d = y - M.x (TEB-fixed EUROCITIES minus bilinear EUR-12 x_parent; the same detail definition as the lag-1 of 14_evaluate_6b.py),
      on the summer block 2022-07-23T00..08-05T23 (336 h) and on all of July 2022; per variable: lag-1, lag-3 and lag-6 correlation
      (per pixel over time, then mean over pixels; pr: pixels with >= 24 wet hours only), and the matching AR(1) tau = -1 / ln(lag-1) in hours.
      Same also for the small-scale part of the detail (below 25 km, DCT high-pass as in 14), which is what the noise mostly controls.
OUT   eval/summary/target_detail_lag1.json and a table on stdout. v1 2026-12-03
"""
import json
import numpy as np, scipy.sparse as sp
from anemoi.datasets import open_dataset
from scipy.fft import dctn, idctn
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/side"
y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr"); x = open_dataset("/walps256_sqsh/eurocities-x-parent-walps256-2018-2022-tebfix.zarr")
V = list(y.variables); A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
dates = y.dates.astype("datetime64[s]")
KD = np.hypot(*np.indices((256, 256))).astype(np.float64)
def highpass(f, L_km=25.0):
    k0 = 2 * 256 * 2.5 / (0.8 * L_km); k1 = 2 * 256 * 2.5 / (1.25 * L_km)
    T = np.sin(0.5 * np.pi * np.clip((k0 - KD) / (k0 - k1), 0, 1)) ** 2
    g = f.reshape(-1, 256, 256)
    return (g - idctn(dctn(g, type=2, axes=(1, 2), norm="ortho") * T, type=2, axes=(1, 2), norm="ortho")).reshape(f.shape)
def lagcorr(D, k, mask=None):
    a, b = D[:-k] - D[:-k].mean(0), D[k:] - D[k:].mean(0)
    r = (a * b).mean(0) / np.sqrt((a ** 2).mean(0) * (b ** 2).mean(0) + 1e-30)
    return float(np.nanmean(r if mask is None else r[mask]))
out = {}
for name, (t0, t1) in {"jja20_block": ("2022-07-23T00:00:00", "2022-08-05T23:00:00"), "july_2022": ("2022-07-01T00:00:00", "2022-07-31T23:00:00")}.items():
    i0 = int(np.where(dates == np.datetime64(t0))[0][0]); i1 = int(np.where(dates == np.datetime64(t1))[0][0]) + 1
    Y = np.stack([np.asarray(y[i])[:, 0, :] for i in range(i0, i1)]).astype(np.float32)       # (n, 6, 65536)
    X = np.stack([np.asarray(x[i])[:, 0, :] for i in range(i0, i1)]).astype(np.float64)
    o = {}
    for iv, v in enumerate(V):
        D = Y[:, iv].astype(np.float64) - (A @ X[:, iv].T).T; Dh = highpass(D)      # detail = y - bilinear M.x
        mask = ((Y[:, iv] * 3600 >= 0.1).sum(0) >= 24) if v == "pr" else None
        r = {f"lag{k}": lagcorr(D, k, mask) for k in (1, 3, 6)}; rh = {f"lag{k}": lagcorr(Dh, k, mask) for k in (1, 3, 6)}
        r["tau_h"] = float(-1 / np.log(r["lag1"])) if 0 < r["lag1"] < 1 else None; rh["tau_h"] = float(-1 / np.log(rh["lag1"])) if 0 < rh["lag1"] < 1 else None
        o[v] = dict(detail=r, detail_below_25km=rh)
        print(f"{name:12s} {v:5s} detail lag1/3/6 {r['lag1']:.2f}/{r['lag3']:.2f}/{r['lag6']:.2f} tau {r['tau_h']:.1f} h | <25 km lag1/3/6 {rh['lag1']:.2f}/{rh['lag3']:.2f}/{rh['lag6']:.2f} tau {rh['tau_h']:.1f} h", flush=True)
    out[name] = o
json.dump(out, open(f"{RD}/eval/summary/target_detail_lag1.json", "w"), indent=1)
