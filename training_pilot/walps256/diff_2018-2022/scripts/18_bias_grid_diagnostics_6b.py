#!/usr/bin/env python3
"""
18_bias_grid_diagnostics_6b.py (v2) -- read-only diagnostics behind three questions on the 6b baseline report (30 Nov 2026).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022/scripts/18_bias_grid_diagnostics_6b.py
Run  : login node, ~3-8 min, in the container with the walps256 squashfs bound:
       ANEMOI_EXTRA_BINDS=<sqsh>:/walps256_sqsh:image-src=/ bash ../../../containers/run.sh python scripts/18_bias_grid_diagnostics_6b.py
INPUTS /walps256_sqsh/eurocities-{y,x-parent}-walps256-2018-2022.zarr; datasets/.../side/sub_walps256/{interp_x_to_y.npz, grids.npz}
       eval/baseline_6b/<run>/even/results.npz (14_evaluate_6b.py)
OUTPUT eval/baseline_6b/diagnostics_bias_grid.json (+ printed summary)
Parts
 A  Is the x_parent large-scale offset learnable? Domain-mean residual r = y - M.x_parent (M = the bilinear operator used in
    training, interp_x_to_y.npz) per year 2018-2022 and per month, on every 13th hour (13 is prime to 24, so all hours of the
    day are sampled). If the yearly means differ, the 2022 offset is not a fixed property of the training pair.
 B  Domain-mean bias (model - target) in the even months of 2022 for bilinear, 6a and the 6b member mean, from results.npz.
 C  The fine 'hatched' pattern in the F07 ratio maps: mean of each per-pixel map by grid phase (row mod k, col mod k), k = 4, 5,
    for CRPS 6b, MAE 6a, MAE bilinear and their ratio; the strongest short-wave peaks of the ratio map's 2-D spectrum; and how
    the 57x57 coarse (EUR-12) nodes sit on the 256x256 fine grid (distance of each node to the nearest fine pixel centre).
"""
import json
import numpy as np
from anemoi.datasets import open_dataset

A_ = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
RD = f"{A_}/training_pilot/walps256/diff_2018-2022"; SIDE = f"{A_}/datasets/walps256/data/side/sub_walps256"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]; SC = dict(huss=1000.0, pr=3600.0, psl=1.0, tas=1.0, uas=1.0, vas=1.0)
out = {}

# ---------------- A: yearly / monthly mean residual y - M.x_parent
import scipy.sparse as sp
m = np.load(f"{SIDE}/interp_x_to_y.npz", allow_pickle=True)
Mop = sp.csr_matrix((m["data"], m["indices"], m["indptr"]), shape=tuple(m["shape"]))
y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr"); x = open_dataset("/walps256_sqsh/eurocities-x-parent-walps256-2018-2022.zarr")
iy = [list(y.variables).index(v) for v in VARS]; ix = [list(x.variables).index(v) for v in VARS]
assert np.array_equal(y.dates, x.dates)
dates = y.dates; idx = np.arange(0, len(dates), 13)
acc = {}
for i in idx:
    Y = np.asarray(y[int(i)])[iy, 0, :]; X = np.asarray(x[int(i)])[ix, 0, :]
    r = Y - (Mop @ X.T).T
    d = str(dates[i])[:7]
    s = acc.setdefault(d, np.zeros(len(VARS) + 1)); s[:-1] += r.mean(1); s[-1] += 1
mon = {k: (v[:-1] / v[-1]) for k, v in acc.items()}
yrs = sorted({k[:4] for k in mon})
yearly = {}
for yr in yrs:
    ks = [k for k in mon if k.startswith(yr)]; w = np.array([acc[k][-1] for k in ks])
    yearly[yr] = {v: float(np.average([mon[k][j] for k in ks], weights=w) * SC[v]) for j, v in enumerate(VARS)}
ev = [k for k in mon if k.startswith("2022") and int(k[5:]) % 2 == 0]; w = np.array([acc[k][-1] for k in ev])
yearly["2022_even_months"] = {v: float(np.average([mon[k][j] for k in ev], weights=w) * SC[v]) for j, v in enumerate(VARS)}
monthly = {k: {v: float(mon[k][j] * SC[v]) for j, v in enumerate(VARS)} for k in sorted(mon)}
mstd = {v: float(np.std([monthly[k][v] for k in monthly])) for v in VARS}
out["A_mean_residual_y_minus_Mx_parent"] = dict(note="domain mean, every 13th hour; units huss g/kg, pr mm/h, psl Pa, tas K, wind m/s",
                                                 yearly=yearly, monthly=monthly, std_of_monthly_means=mstd, hours_used=int(len(idx)))
print("A yearly mean residual (y - M.x_parent):")
for k, v in yearly.items(): print("  ", k, {a: round(b, 3) for a, b in v.items()})
print("   std of monthly means:", {a: round(b, 3) for a, b in mstd.items()})

# ---------------- B + C from results.npz
for tag in ("diff6b_x_perfect", "diff6b_x_parent"):
    z = np.load(f"{RD}/eval/baseline_6b/{tag}/even/results.npz", allow_pickle=True)
    regs = list(map(str, z["regions"])); ia = regs.index("all"); o = {}
    nreg = float(z["region_counts"][ia])   # v2: regmean_* in results.npz are region SUMS over pixels -> divide by the pixel count
    for v in VARS:
        t = z[f"{v}__regmean_target"][:, ia] / nreg
        bil = z[f"{v}__regmean_bil"][:, ia] / nreg; det = z[f"{v}__regmean_det"][:, ia] / nreg
        mem = z[f"{v}__regmean_mem"][:, :, ia].mean(1) / nreg
        o[v] = dict(bias_bil=float(np.mean(bil - t)), bias_det=float(np.mean(det - t)), bias_mem=float(np.mean(mem - t)),
                    bias_mem_std_over_hours=float(np.std(mem - t)))
    out.setdefault("B_bias_even_2022", {})[tag] = o
    print("B", tag, {v: {k: round(b, 3) for k, b in o[v].items()} for v in VARS})
    # C: phase means
    oc = {}
    ii, jj = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    for v in VARS:
        maps = dict(crps=z[f"{v}__px_crps"], mae_det=z[f"{v}__px_mae_det"], mae_bil=z[f"{v}__px_mae_bil"])
        maps["ratio"] = maps["crps"] / np.maximum(maps["mae_det"], 1e-12)
        ov = {}
        for nm, mp in maps.items():
            g = mp.reshape(256, 256)
            for k in (4, 5):
                P = np.array([[g[(ii % k == a) & (jj % k == b)].mean() for b in range(k)] for a in range(k)])
                ov[f"{nm}_phase{k}_amp"] = float((P.max() - P.min()) / P.mean())
            if nm == "ratio":
                G = g - g.mean(); F = np.abs(np.fft.fft2(G)) ** 2
                ky = np.fft.fftfreq(256); kx = np.fft.fftfreq(256); KY, KX = np.meshgrid(ky, kx, indexing="ij"); K = np.hypot(KY, KX)
                F[K < 1 / 20] = 0
                top = np.argsort(F.ravel())[::-1][:6]
                ov["ratio_spectral_peaks"] = [dict(ky=float(KY.ravel()[p]), kx=float(KX.ravel()[p]),
                                                   wavelength_px=float(1 / K.ravel()[p]), share=float(F.ravel()[p] / F.sum())) for p in top]
        oc[v] = ov
    out.setdefault("C_grid_pattern", {})[tag] = oc
    print("C", tag, {v: {k: (round(b, 3) if isinstance(b, float) else [(round(p['wavelength_px'], 2), round(p['ky'], 3), round(p['kx'], 3), round(p['share'], 4)) for p in b[:3]]) for k, b in oc[v].items()} for v in ("tas", "huss", "uas")})

g = np.load(f"{SIDE}/grids.npz")
fl, fo, cl, co = g["fine_lat"], g["fine_lon"], g["coarse_lat"], g["coarse_lon"]
R = 6371.0; c0 = np.cos(np.deg2rad(fl.mean()))
fxy = np.c_[(fo.ravel() * c0), fl.ravel()] * np.pi / 180 * R
cxy = np.c_[(co.ravel() * c0), cl.ravel()] * np.pi / 180 * R
from scipy.spatial import cKDTree
d, k = cKDTree(fxy).query(cxy)
inside = (cl.ravel() > fl.min()) & (cl.ravel() < fl.max()) & (co.ravel() > fo.min()) & (co.ravel() < fo.max())
dk = d[inside]
out["C_coarse_nodes_on_fine_grid"] = dict(n_inside=int(inside.sum()), dist_km_quantiles=np.quantile(dk, [0, 0.1, 0.5, 0.9, 1]).round(3).tolist(),
                                          share_within_0p25km=float((dk < 0.25).mean()),
                                          fine_spacing_km=float(np.median(np.hypot(*np.diff(fxy.reshape(256, 256, 2), axis=1).reshape(-1, 2).T))),
                                          coarse_spacing_km=float(np.median(np.hypot(*np.diff(cxy.reshape(57, 57, 2), axis=1).reshape(-1, 2).T))))
print("C coarse nodes:", out["C_coarse_nodes_on_fine_grid"])
json.dump(out, open(f"{RD}/eval/baseline_6b/diagnostics_bias_grid.json", "w"), indent=1)
print("wrote eval/baseline_6b/diagnostics_bias_grid.json")
