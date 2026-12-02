#!/usr/bin/env python3
"""
27_check_ydf_consistency.py -- physical consistency of the drift-free target y_df vs EUROCITIES y (user request 2 Dec 2026)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/27_check_ydf_consistency.py
Run  : sbatch slurm/check_ydf.sbatch (CPU debug; TEB-fixed image at /walps256_sqsh, drift-free target image at /dfy_sqsh)
WHY   y_df shifts huss, psl, tas, uas, vas independently by their >100 km residual (scripts/22_make_ydf_zarr.py); rain is unchanged.
      This can break the balance between variables. Checks on every 23rd hour 2018-2022 (about 1,900 hours, all seasons/hours):
  1 supersaturation: RH = huss / q_sat(tas, p_s), p_s = psl * exp(-g orog / (Rd tas)), q_sat from Bolton (1980) over water;
    fraction of pixel-hours with RH > 1.02 and > 1.10, mean RH; and huss < 0
  2 rain-humidity coupling: in pixel-hours with pr >= 1 mm/h (same rain in both), mean RH and fraction with RH < 0.7 (dry rain)
  3 the size of the shift: RMS of y_df - y per variable, split by season (DJF, MAM, JJA, SON)
  everything for y and y_df on the same pixel-hours -> eval/ydf_consistency.json. v1 2026-12-02.
"""
import json
import numpy as np
from anemoi.datasets import open_dataset
Y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr")
D = open_dataset("/dfy_sqsh/eurocities-y-df-walps256-2018-2022-tebfix.zarr")
F = open_dataset("/walps256_sqsh/eurocities-f-walps256-2018-2022-tebfix.zarr")
V = list(Y.variables); iv = {v: V.index(v) for v in V}
dates = Y.dates.astype("datetime64[s]"); assert (D.dates.astype("datetime64[s]") == dates).all()
orog = np.asarray(F[0])[list(F.variables).index("orog"), 0, :].astype(np.float64)
idx = np.arange(0, len(dates), 23)
def rh(a):
    T, q, psl = a[iv["tas"]], a[iv["huss"]], a[iv["psl"]]
    ps = psl * np.exp(-9.80665 * orog / (287.04 * T)); es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    return q / (0.622 * es / (ps - 0.378 * es))
acc = {k: dict(n=0, sup2=0, sup10=0, rh_sum=0.0, qneg=0, rn=0, rh_rain=0.0, dry_rain=0) for k in ("y", "y_df")}
shift = {s: {v: [0.0, 0] for v in V} for s in ("DJF", "MAM", "JJA", "SON")}
SEAS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
for i in idx:
    a = np.asarray(Y[int(i)])[:, 0, :].astype(np.float64); b = np.asarray(D[int(i)])[:, 0, :].astype(np.float64)
    rain = a[iv["pr"]] * 3600 >= 1.0
    for k, f in (("y", a), ("y_df", b)):
        r = rh(f); c = acc[k]
        c["n"] += r.size; c["sup2"] += int((r > 1.02).sum()); c["sup10"] += int((r > 1.10).sum()); c["rh_sum"] += float(r.sum())
        c["qneg"] += int((f[iv["huss"]] < 0).sum()); c["rn"] += int(rain.sum()); c["rh_rain"] += float(r[rain].sum()); c["dry_rain"] += int((r[rain] < 0.7).sum())
    s = SEAS[int(str(dates[i])[5:7])]
    for v in V:
        shift[s][v][0] += float(((b[iv[v]] - a[iv[v]]) ** 2).sum()); shift[s][v][1] += a.shape[1]
out = {"n_hours": int(len(idx)), "every_nth_hour": 23}
for k, c in acc.items():
    out[k] = dict(frac_RH_gt_1p02=c["sup2"] / c["n"], frac_RH_gt_1p10=c["sup10"] / c["n"], mean_RH=c["rh_sum"] / c["n"], frac_huss_neg=c["qneg"] / c["n"],
                  rain_pixel_hours=c["rn"], mean_RH_in_rain=c["rh_rain"] / max(c["rn"], 1), frac_dry_rain_RH_lt_0p7=c["dry_rain"] / max(c["rn"], 1))
out["rms_shift_by_season"] = {s: {v: float(np.sqrt(x[0] / max(x[1], 1))) for v, x in d.items()} for s, d in shift.items()}
json.dump(out, open("/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/eval/ydf_consistency.json", "w"), indent=1)
print(json.dumps(out, indent=1))
