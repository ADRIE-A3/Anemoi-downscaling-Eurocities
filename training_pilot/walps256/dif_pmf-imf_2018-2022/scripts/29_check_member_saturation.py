#!/usr/bin/env python3
"""
29_check_member_saturation.py -- humidity consistency of SAMPLED members (supersaturation, negative huss, dry rain), next to the targets
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/29_check_member_saturation.py
Run  : sbatch slurm/check_saturation.sbatch "<tag>/<label> <tag>/<label> ..."   (CPU debug; TEB-fixed image at /walps256_sqsh,
       drift-free target image at /dfy_sqsh)
WHY   Decision on the drift-free target v2 (humidity shifted in RH space, capped at saturation). The v1 drift-free target y_df has
      2.2 % pixel-hours with RH > 1.02 (scripts/27_check_ydf_consistency.py). Question: do the members of the model TRAINED on it
      (dif_imf_driftfree) inherit this, compared with dif_imf and the pmf models (trained on the TEB-fixed y, 0 % supersaturation)?
WHAT  Same definitions as script 27: RH = huss / q_sat(tas, p_s), p_s = psl * exp(-g orog / (Rd tas)), q_sat Bolton (1980) over water;
      fractions RH > 1.02, RH > 1.10, mean RH, huss < 0; in pixel-hours with member rain >= 1 mm/h: mean RH and fraction RH < 0.7
      ("dry rain"). For each inference set: all members of all stored hours, and the TEB-fixed target y and the drift-free target
      y_df on the SAME hours (rain mask of the target itself). Variable order of the samples: huss pr psl tas uas vas (kg/kg, kg m-2 s-1, Pa, K).
OUT   eval/summary/member_saturation.json (merged: sets of earlier calls are kept) and a table on stdout.
v1 2026-12-02; v1.1: member count stored as n_members (v1 overwrote the members results with the count -> crash)
"""
import glob, json, os, sys
import numpy as np
from anemoi.datasets import open_dataset
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
OJ = f"{RD}/eval/summary/member_saturation.json"
Y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr")
D = open_dataset("/dfy_sqsh/eurocities-y-df-walps256-2018-2022-tebfix.zarr")
F = open_dataset("/walps256_sqsh/eurocities-f-walps256-2018-2022-tebfix.zarr")
V = list(Y.variables); iv = {v: V.index(v) for v in V}
SV = ["huss", "pr", "psl", "tas", "uas", "vas"]; isv = {v: SV.index(v) for v in SV}
orog = np.asarray(F[0])[list(F.variables).index("orog"), 0, :].astype(np.float64)
def rh(T, q, psl):
    ps = psl * np.exp(-9.80665 * orog / (287.04 * T)); es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    return q / (0.622 * es / (ps - 0.378 * es))
def new_acc():
    return dict(n=0, sup2=0, sup10=0, rh_sum=0.0, qneg=0, rn=0, rh_rain=0.0, dry_rain=0)
def add(c, r, q, rain):
    c["n"] += r.size; c["sup2"] += int((r > 1.02).sum()); c["sup10"] += int((r > 1.10).sum()); c["rh_sum"] += float(r.sum())
    c["qneg"] += int((q < 0).sum()); c["rn"] += int(rain.sum()); c["rh_rain"] += float(r[rain].sum()); c["dry_rain"] += int((r[rain] < 0.7).sum())
def fin(c):
    return dict(frac_RH_gt_1p02=c["sup2"] / c["n"], frac_RH_gt_1p10=c["sup10"] / c["n"], mean_RH=c["rh_sum"] / c["n"],
                frac_huss_neg=c["qneg"] / c["n"], rain_pixel_hours=c["rn"], mean_RH_in_rain=c["rh_rain"] / max(c["rn"], 1),
                frac_dry_rain_RH_lt_0p7=c["dry_rain"] / max(c["rn"], 1))
out = json.load(open(OJ)) if os.path.exists(OJ) else {}
sets = " ".join(sys.argv[1:]).split()
for st in sets:
    js = sorted(glob.glob(f"{RD}/inference/{st}/samples_r*.json"), key=lambda p: int(p.split("_r")[-1][:-5]))
    if not js:
        print(f"skip {st}: no samples"); continue
    acc = {k: new_acc() for k in ("members", "y", "y_df")}; nh = 0
    for p in js:
        j = json.load(open(p)); S = np.load(p.replace(".json", ".npy"), mmap_mode="r")
        for k, zi in enumerate(j["zarr_index"]):
            e = np.asarray(S[k]).astype(np.float64)                   # (members, vars, grid)
            for m in range(e.shape[0]):
                r = rh(e[m, isv["tas"]], e[m, isv["huss"]], e[m, isv["psl"]])
                add(acc["members"], r, e[m, isv["huss"]], e[m, isv["pr"]] * 3600 >= 1.0)
            for key, ds in (("y", Y), ("y_df", D)):
                a = np.asarray(ds[int(zi)])[:, 0, :].astype(np.float64)
                add(acc[key], rh(a[iv["tas"]], a[iv["huss"]], a[iv["psl"]]), a[iv["huss"]], a[iv["pr"]] * 3600 >= 1.0)
            nh += 1
    out[st] = {k: fin(c) for k, c in acc.items()} | {"n_hours": nh, "n_members": int(e.shape[0])}
    print(f"{st}  ({nh} h, {e.shape[0]} members)")
    for k in ("members", "y", "y_df"):
        o = out[st][k]
        print(f"   {k:8s} RH>1.02 {100*o['frac_RH_gt_1p02']:6.2f} %  RH>1.10 {100*o['frac_RH_gt_1p10']:6.3f} %  mean RH {o['mean_RH']:.3f}  "
              f"huss<0 {100*o['frac_huss_neg']:.3f} %  dry rain {100*o['frac_dry_rain_RH_lt_0p7']:5.2f} % of {o['rain_pixel_hours']} rain px-h")
json.dump(out, open(OJ, "w"), indent=1)
