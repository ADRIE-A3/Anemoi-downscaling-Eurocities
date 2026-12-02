#!/usr/bin/env python3
"""
12_smoke_check_6b.py -- quick scores and maps for sampled 6b members vs target, bilinear and the 6a deterministic twin,
on EXACTLY the same hours (user rule: the deterministic baseline is always scored on the same period as the diffusion run).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/12_smoke_check_6b.py
Run  : automatically at the end of slurm/sample_6b.sbatch (CPU, in the container, data mounted at /walps256_sqsh), or
       bash containers/run.sh python scripts/12_smoke_check_6b.py <run_tag> <label> [<label2> ...] [--name N] [--no-maps]
       (needs the mount; slurm/score_6b.sbatch does this on a CPU node)
       --name N    output names eval/<run_tag>/<N>_check.md, <N>_metrics.csv, <N>_maps_<label>.png (default N = smoke)
       --no-maps   skip the map figures (epoch-selection scoring, D6b-10)
       --maps L1,L2  draw maps only for these labels
v2 (2026-11-29): --name / --no-maps / --maps; target, bilinear and 6a fields are read once and reused for labels with the
  same hours (all epochs of a selection set); unchanged scores and formulas.
INPUTS  inference/<run_tag>/<label>/samples_r*.npy + .json (11_sample_2022.py); y and x zarrs; interp_x_to_y.npz;
        6a deterministic predictions period_2018-2022/inference/det6a_<x_perfect|x_parent>/inference-last/pred_2022-MM.npy
MASK    the corrupt y huss pixel-hours of 2022 (period_2018-2022/docs/bad_values_scan_2018-2022.json, D6a-8) are dropped
        for all variables, as in 07_evaluate_6a.py. pr is clipped at 0 before scoring (O13 decision for 6b, D6b-2);
        the fraction of raw negative pr values is reported first.
SCORES (per variable, over all selected hours and pixels, physical units; M = members)
  mae_det / rmse_det     6a deterministic model;  mae_bil / rmse_bil  bilinear M.x
  crps                   fair ensemble CRPS: mean_m |x_m - y| - sum_{m,m'} |x_m - x_m'| / (2 M (M-1))
                         (equals MAE for one deterministic value, so crps < mae_det means the ensemble is better)
  mae_member1            CRPS of a single member (one draw used as a deterministic forecast)
  rmse_ensmean           RMSE of the member mean (compare with rmse_det)
  spread_skill           sqrt((M+1)/M) * spread / rmse_ensmean, spread = sqrt(mean unbiased member variance); ~1 = well dispersed
  fine_std_ratio         std over pixels of (field - bilinear), per hour, averaged: member / target (det in brackets);
                         < 1 = too smooth, the 6a weakness; ~1 = right amount of fine-scale detail
  grad_ratio             mean |gradient| member / target (2.5 km centred differences), det in brackets
  pr extras              raw negative fraction, wet-hour frequency (>= 0.1 mm/h), mean wet intensity, p99.9
OUTPUT  eval/<run_tag>/<N>_check.md (one table per label + timing), <N>_metrics.csv, <N>_maps_<label>.png  (N = --name)
"""
import glob, json, os, sys
import numpy as np
import scipy.sparse as sp

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
RD6A = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_pmf-imf_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/side"
SQ = "/walps256_sqsh"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
SCALE = dict(huss=1000.0, pr=3600.0, psl=1.0, tas=1.0, uas=1.0, vas=1.0)
DUNIT = dict(huss="g/kg", pr="mm/h", psl="Pa", tas="K", uas="m/s", vas="m/s")
WET = 0.1 / 3600
argv = sys.argv[1:]
NAME, MAPS = "smoke", None          # MAPS None = all labels; [] = none
if "--name" in argv:
    i = argv.index("--name"); NAME = argv[i + 1]; del argv[i:i + 2]
if "--no-maps" in argv:
    argv.remove("--no-maps"); MAPS = []
if "--maps" in argv:
    i = argv.index("--maps"); MAPS = argv[i + 1].split(","); del argv[i:i + 2]
tag, labels = argv[0], argv[1:]
XZ = "x-parent" if "parent" in tag else "x-perfect"
DET = f"{RD6A}/inference/det6a_{XZ.replace('-', '_')}/inference-last"
EV = f"{RD}/eval/{tag}"; os.makedirs(EV, exist_ok=True)

from anemoi.datasets import open_dataset
y = open_dataset(f"{SQ}/eurocities-y-walps256-2018-2022.zarr")
x = open_dataset(f"{SQ}/eurocities-{XZ}-walps256-2018-2022.zarr")
A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
zd = y.dates.astype("datetime64[s]")
bj = json.load(open(f"{RD6A}/docs/bad_values_scan_2018-2022.json"))["results"]
bad = {}
for d, p, _ in bj.get("y:huss", {}).get("all", []):
    bad.setdefault(d, []).append(int(p))

def grad(a):   # a (..., 256, 256) -> mean |grad| per leading index, in units per km
    gy = (a[..., 2:, 1:-1] - a[..., :-2, 1:-1]) / 5.0; gx = (a[..., 1:-1, 2:] - a[..., 1:-1, :-2]) / 5.0
    return np.hypot(gx, gy).mean(axis=(-1, -2))

rows, md, timing = [], [], []
CACHE = {}
for lab in labels:
    js = sorted(glob.glob(f"{RD}/inference/{tag}/{lab}/samples_r*.json"), key=lambda p: int(p.split("_r")[-1][:-5]))
    J = [json.load(open(p)) for p in js]
    S = np.concatenate([np.load(p.replace(".json", ".npy")) for p in js])            # (H, M, 6, N)
    zi = np.concatenate([j["zarr_index"] for j in J]); H, M = S.shape[:2]
    ds = zd[zi].astype(str)
    key = tuple(int(i) for i in zi)
    if CACHE.get("key") != key:     # read target, input and 6a once per set of hours (v2)
        Y = np.stack([np.asarray(y[int(i)])[:, 0, :] for i in zi]).astype(np.float64)      # (H, 6, N)
        X = np.stack([np.asarray(x[int(i)])[:, 0, :] for i in zi]).astype(np.float64)
        B = (A @ X.transpose(2, 0, 1).reshape(X.shape[2], -1)).reshape(-1, H, 6).transpose(1, 2, 0)     # bilinear M.x (H, 6, N)
        Dt = np.empty_like(Y)
        for k, d in enumerate(ds):
            m = int(d[5:7]); jj = json.load(open(f"{DET}/pred_2022-{m:02d}.json"))
            off = int((np.datetime64(d) - np.datetime64(jj["first"])) / np.timedelta64(1, "h"))
            Dt[k] = np.load(f"{DET}/pred_2022-{m:02d}.npy", mmap_mode="r")[off]
        CACHE.update(key=key, Y=Y, B=B, Dt=Dt)
    Y, B, Dt = CACHE["Y"], CACHE["B"], CACHE["Dt"]
    W = np.ones((H, Y.shape[2]), bool)
    for k, d in enumerate(ds):
        for p in bad.get(d, []):
            W[k, p] = False
    nmask = int((~W).sum())
    tim = dict(label=lab, hours=H, members=M, steps=J[0]["steps"] or "ckpt default (40)",
               s_per_call=float(np.mean([j["s_per_call"] for j in J])), s_per_member_hour=float(np.mean([j["s_per_member_hour"] for j in J])),
               gpu_h_per_member_hour=float(np.mean([j["gpu_h_per_member_hour"] for j in J])),
               peak_gpu_mem_gb=float(max(j["peak_gpu_mem_gb"] for j in J)), s_first_call=float(max(j["s_first_call"] for j in J)))
    timing.append(tim)
    md.append(f"\n## {lab}: {H} hours ({ds[0]} .. {ds[-1]}), {M} members, steps {tim['steps']}; masked pixel-hours {nmask}\n")
    md.append("| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for v_i, v in enumerate(VARS):
        sc = SCALE[v]
        e = S[:, :, v_i].astype(np.float64) * sc; t = Y[:, v_i] * sc; b = B[:, v_i] * sc; dt_ = Dt[:, v_i] * sc
        r = dict(label=lab, var=v, unit=DUNIT[v])
        if v == "pr":
            r["neg_frac_member_raw"] = float((e[:, :, :][np.broadcast_to(W[:, None], e.shape)] < 0).mean())
            r["neg_frac_det_raw"] = float((dt_[W] < 0).mean())
            e, dt_ = np.maximum(e, 0), np.maximum(dt_, 0)
        w = W.astype(np.float64); n = w.sum()
        mae = lambda f: float((np.abs(f - t) * w).sum() / n)
        rmse = lambda f: float(np.sqrt((((f - t) ** 2) * w).sum() / n))
        t1 = (np.abs(e - t[:, None]) * w[:, None]).sum() / (n * M)
        es = np.sort(e, axis=1); cw = (2 * np.arange(1, M + 1) - M - 1)[None, :, None]           # sum_{m,m'}|xm-xm'| = 2 sum_i (2i-M-1) x_(i)
        t2 = ((2 * (es * cw).sum(1)) * w).sum() / n / (2 * M * (M - 1))
        em = e.mean(1); var_u = e.var(1, ddof=1)
        r.update(mae_det=mae(dt_), mae_bil=mae(b), crps=float(t1 - t2), mae_member1=mae(e[:, 0]), rmse_det=rmse(dt_), rmse_bil=rmse(b),
                 rmse_ensmean=rmse(em), spread=float(np.sqrt((var_u * w).sum() / n)))
        r["spread_skill"] = float(np.sqrt((M + 1) / M) * r["spread"] / r["rmse_ensmean"])
        fs = lambda f: (f - b).std(axis=-1)
        r["fine_std_ratio_member"] = float(fs(e[:, 0]).mean() / fs(t).mean()); r["fine_std_ratio_det"] = float(fs(dt_).mean() / fs(t).mean())
        g = lambda f: grad(f.reshape(-1, 256, 256)).mean()
        r["grad_ratio_member"] = float(g(e[:, 0]) / g(t)); r["grad_ratio_det"] = float(g(dt_) / g(t))
        if v == "pr":
            for nm, f in (("target", t), ("det", dt_), ("member", e[:, 0])):
                wet = (f >= WET * sc) & W
                r[f"wet_freq_{nm}"] = float(wet.sum() / W.sum()); r[f"wet_mean_{nm}"] = float(f[wet].mean()) if wet.any() else 0.0
                r[f"p999_{nm}"] = float(np.quantile(f[W], 0.999))
        rows.append(r)
        md.append(f"| {v} [{DUNIT[v]}] | {r['mae_det']:.4g} | {r['mae_bil']:.4g} | {r['crps']:.4g} | {r['mae_member1']:.4g} | {r['rmse_det']:.4g} | "
                  f"{r['rmse_ensmean']:.4g} | {r['spread_skill']:.2f} | {r['fine_std_ratio_member']:.2f} ({r['fine_std_ratio_det']:.2f}) | "
                  f"{r['grad_ratio_member']:.2f} ({r['grad_ratio_det']:.2f}) |")
    pr_ = [r for r in rows if r["label"] == lab and r["var"] == "pr"][0]
    md.append(f"\npr: raw negative values member {pr_['neg_frac_member_raw']:.1%}, 6a det {pr_['neg_frac_det_raw']:.1%} (clipped at 0 for all scores). "
              f"Wet-hour frequency (>= 0.1 mm/h) target {pr_['wet_freq_target']:.1%}, 6a det {pr_['wet_freq_det']:.1%}, member {pr_['wet_freq_member']:.1%}; "
              f"mean wet intensity {pr_['wet_mean_target']:.2f} / {pr_['wet_mean_det']:.2f} / {pr_['wet_mean_member']:.2f} mm/h; "
              f"p99.9 {pr_['p999_target']:.2f} / {pr_['p999_det']:.2f} / {pr_['p999_member']:.2f} mm/h.")
    # ---- maps: hottest hour (tas) and wettest hour (pr) of the selection; north up, km from the SW corner
    if MAPS is not None and lab not in MAPS:
        continue
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    kt = int(np.argmax(Y[:, 3].mean(1))); kp = int(np.argmax(Y[:, 1].mean(1)))
    fig, ax = plt.subplots(2, 6, figsize=(21, 7.6), constrained_layout=True)
    ext = [0, 640, 0, 640]
    for rI, (v, k, cm) in enumerate((("tas", kt, "RdYlBu_r"), ("pr", kp, "Blues"))):
        vi = VARS.index(v); sc = SCALE[v]
        P_ = [Y[k, vi] * sc, B[k, vi] * sc, Dt[k, vi] * sc, S[k, 0, vi] * sc, S[k, 1, vi] * sc]
        if v == "pr":
            P_ = [np.maximum(p, 0) for p in P_]; lo, hi = 0.0, max(float(np.quantile(P_[0], 0.995)), 0.5)
        else:
            lo, hi = np.quantile(P_[0], [0.005, 0.995])
        tt = ["target (EUROCITIES 2.5 km)", "bilinear (12.5 km input)", "6a deterministic", "6b member 1", "6b member 2"]
        for c, (p, ti) in enumerate(zip(P_, tt)):
            im = ax[rI, c].imshow(p.reshape(256, 256), origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi)
            ax[rI, c].set_title(f"{ti}\n{v} {ds[k][:13]} UTC", fontsize=10)
        fig.colorbar(im, ax=ax[rI, :5], shrink=0.85, label=f"{v} [{DUNIT[v]}]")
        spd = (S[k, :, vi].astype(np.float64) * sc).std(0, ddof=1)
        im2 = ax[rI, 5].imshow(spd.reshape(256, 256), origin="lower", extent=ext, cmap="viridis", vmin=0)
        ax[rI, 5].set_title(f"member spread (std of {M})\n{v} {ds[k][:13]} UTC", fontsize=10)
        fig.colorbar(im2, ax=ax[rI, 5], shrink=0.85, label=f"spread [{DUNIT[v]}]")
        for c in range(6):
            ax[rI, c].set_xlabel("x [km from SW corner]", fontsize=9); ax[rI, c].set_ylabel("y [km, north up]", fontsize=9)
            ax[rI, c].tick_params(labelsize=8)
    fig.suptitle(f"{tag} / {lab}: smoke-test samples (walps256, 640 x 640 km)", fontsize=12)
    fig.savefig(f"{EV}/{NAME}_maps_{lab}.png", dpi=70); plt.close(fig)

md.insert(0, f"# 6b {NAME} check: {tag}\n\nScores on exactly the same hours for the 6a deterministic twin ({os.path.basename(os.path.dirname(DET))}), "
             "bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.\n")
md.append("\n## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)\n")
md.append("| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |")
md.append("|---|---|---|---|---|---|---|")
for t_ in timing:
    md.append(f"| {t_['label']} | {t_['steps']} | {t_['s_per_call']:.2f} | {t_['s_per_member_hour']:.2f} | {t_['gpu_h_per_member_hour']:.2e} | {t_['peak_gpu_mem_gb']:.1f} | {t_['s_first_call']:.1f} |")
g = timing[0]["gpu_h_per_member_hour"]
md.append(f"\nExtrapolated with {timing[0]['label']}: selection subset (240 h x 4 members) {240 * 4 * g:.1f} GPU-h per checkpoint; "
          f"final blocks (4 x 14 d x 24 h x 5 members) {1344 * 5 * g:.1f} GPU-h per model; one member for all of 2022 {8759 * g:.1f} GPU-h.")
open(f"{EV}/{NAME}_check.md", "w").write("\n".join(md) + "\n")
import csv
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("label", "var", "unit"), k))
with open(f"{EV}/{NAME}_metrics.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
print("\n".join(md))
