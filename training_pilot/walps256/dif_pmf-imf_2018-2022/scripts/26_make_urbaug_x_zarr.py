#!/usr/bin/env python3
"""
26_make_urbaug_x_zarr.py -- build the URBAN-AUGMENTED pmf input (6c, user decision 2 Dec 2026)
==============================================================================================
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/26_make_urbaug_x_zarr.py
Run  : sbatch slurm/make_urbaug_zarr.sbatch  (CPU, debug partition; TEB-fixed image at /walps256_sqsh, city-free image at /cityfree_sqsh)
WHY   The city-free pmf model learned the full urban effect but double counts on a parent that already carries some city warming
      (EUR-12; other EURO-CORDEX RCMs have weak, strong or no urban schemes). Here the model is trained on inputs whose city signal
      varies between none and somewhat more than EUROCITIES' own, so it must read how much city warming the input already has and
      add only what is missing -> one pmf model for any parent, with nothing to remove from the parent.
WHAT  for tas and huss:  x_aug(t, cell) = x_cf + a(t, cell) * (x_std - x_cf)
        x_std = eurocities-x-perfect-walps256-2018-2022-tebfix.zarr (standard coarsening of TEB-fixed EUROCITIES)
        x_cf  = eurocities-x-perfect-cityfree-walps256-2018-2022-tebfix.zarr (town tile -> nature tile before coarsening)
        x_std - x_cf is non-zero only in the 2,098 of 3,249 coarse cells that contain town pixels.
      a(t, cell), drawn independently per hour with numpy default_rng(SEED * 1_000_003 + zarr index) (reproducible):
        20 % of hours a = 0 everywhere (pure city-free), 20 % a = 1 everywhere (pure standard), 60 % a smooth random field:
        white noise on the 57 x 57 coarse grid, Gaussian filter sigma 3 cells (about 37 km, so neighbouring cities can differ),
        standardised, mapped through the normal CDF to U(0, 1) and scaled to [0, 1.25] (up to 25 % more city warming than
        EUROCITIES, e.g. EUR-12 Milan 1.59 K vs 1.48 K in coarsened EUROCITIES).
      pr, psl, uas, vas are copied from x_std (identical in both inputs, checked).
OUTPUT datasets/walps256/build_urbaug/eurocities-x-perfect-urbaug-walps256-2018-2022-tebfix.zarr (layout of the city-free zarr:
      same dates, grid, chunks, compressor, attributes; statistics mean/stdev/minimum/maximum recomputed over 2018-01-01T01 ..
      2021-12-31T23 as anemoi; attrs 'urbaug' document the construction) + 26_make_urbaug_report.json (a statistics, checks).
CHECKS pr/psl/uas/vas bit-identical to x_std; tas/huss between x_cf and x_cf + 1.25 (x_std - x_cf) at every cell and hour (up to float32
      rounding); hours with a = 0 equal x_cf and with a = 1 equal x_std exactly (float32). v1 2026-12-02.
"""
import json, os, sys, time, uuid
from multiprocessing import Pool
import numpy as np, zarr
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

OUTD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/build_urbaug"
XS = "/walps256_sqsh/eurocities-x-perfect-walps256-2018-2022-tebfix.zarr"
XC = "/cityfree_sqsh/eurocities-x-perfect-cityfree-walps256-2018-2022-tebfix.zarr"
ZN = "eurocities-x-perfect-urbaug-walps256-2018-2022-tebfix.zarr"
SEED, AMAX, P0, P1, SIG = 2026, 1.25, 0.2, 0.2, 3.0
G = {}

def afield(zi, n=57):
    rng = np.random.default_rng(SEED * 1_000_003 + int(zi)); u = rng.random()
    if u < P0: return np.zeros(n * n), "zero"
    if u < P0 + P1: return np.ones(n * n), "one"
    w = gaussian_filter(rng.standard_normal((n, n)), SIG, mode="reflect"); w = (w - w.mean()) / w.std()
    return (AMAX * ndtr(w)).ravel(), "field"

def work(blk):
    t0, t1 = blk
    s = zarr.open_group(XS, mode="r"); c = zarr.open_group(XC, mode="r"); out = zarr.open_group(f"{OUTD}/{ZN}", mode="r+")
    V = list(s.attrs["variables"]); S = np.asarray(s["data"][t0:t1, :, 0, :]); C = np.asarray(c["data"][t0:t1, :, 0, :])
    O = S.copy(); kinds = []; ok = True; amean = []
    for iv, v in enumerate(V):
        if v not in ("tas", "huss"):
            ok &= bool(np.array_equal(S[:, iv], C[:, iv]))
    for k in range(t1 - t0):
        a, kind = afield(t0 + k); kinds.append(kind); amean.append(a.mean())
        for v in ("tas", "huss"):
            iv = V.index(v); d = S[k, iv].astype(np.float64) - C[k, iv]
            O[k, iv] = (C[k, iv] + a * d).astype(np.float32)
            lo, hi = np.minimum(C[k, iv], C[k, iv] + AMAX * d), np.maximum(C[k, iv], C[k, iv] + AMAX * d)
            tol = 1e-4 if v == "tas" else 1e-8
            ok &= bool(((O[k, iv] >= lo - tol) & (O[k, iv] <= hi + tol)).all())
            if kind == "zero": ok &= bool(np.array_equal(O[k, iv], C[k, iv]))
            if kind == "one": ok &= bool(np.abs(O[k, iv] - S[k, iv]).max() <= tol)
    assert np.isfinite(O).all()
    out["data"][t0:t1, :, 0, :] = O
    st = G["stat_mask"][t0:t1]; Os = O[st].astype(np.float64)
    return dict(s=Os.sum((0, 2)), q=(Os ** 2).sum((0, 2)), mn=Os.min((0, 2)) if len(Os) else np.full(len(V), np.inf),
                mx=Os.max((0, 2)) if len(Os) else np.full(len(V), -np.inf), n=int(Os.shape[0] * Os.shape[2]), ok=ok,
                kinds=kinds, amean=amean)

def main():
    t_start = time.time(); os.makedirs(OUTD, exist_ok=True)
    s = zarr.open_group(XS, mode="r"); c = zarr.open_group(XC, mode="r")
    assert np.array_equal(s["dates"][:], c["dates"][:]) and list(s.attrs["variables"]) == list(c.attrs["variables"])
    dst = f"{OUTD}/{ZN}"
    if os.path.exists(dst): sys.exit(f"{dst} exists; move it away first")
    out = zarr.open_group(dst, mode="w"); out.attrs.update(c.attrs.asdict())
    for k in c.array_keys():
        if k != "data": zarr.copy(c[k], out, name=k)
    d = c["data"]
    out.create_dataset("data", shape=d.shape, chunks=d.chunks, dtype=d.dtype, compressor=d.compressor, fill_value=d.fill_value, order=d.order)
    out["data"].attrs.update(d.attrs.asdict())
    dates = c["dates"][:].astype("datetime64[s]")
    s0, s1 = np.datetime64(c.attrs["statistics_start_date"]), np.datetime64(c.attrs["statistics_end_date"])
    G["stat_mask"] = (dates >= s0) & (dates <= s1)
    V = list(c.attrs["variables"]); blocks = [(t, min(len(dates), t + 480)) for t in range(0, len(dates), 480)]
    S_ = np.zeros(len(V)); Q = np.zeros(len(V)); MN = np.full(len(V), np.inf); MX = np.full(len(V), -np.inf); N = 0; ok = True
    kinds, amean = [], []
    with Pool(24) as pool:
        for p in pool.imap(work, blocks):
            S_ += p["s"]; Q += p["q"]; MN = np.minimum(MN, p["mn"]); MX = np.maximum(MX, p["mx"]); N += p["n"]; ok &= p["ok"]
            kinds += p["kinds"]; amean += p["amean"]
    mean = S_ / N; std = np.sqrt(np.maximum(Q / N - mean ** 2, 0))
    old = {k: np.asarray(c[k][:]) for k in ("mean", "stdev")}
    out["mean"][:] = mean; out["stdev"][:] = std; out["minimum"][:] = MN; out["maximum"][:] = MX
    out.attrs["uuid"] = str(uuid.uuid4())
    out.attrs["urbaug"] = dict(script="diff_2018-2022/scripts/26_make_urbaug_x_zarr.py v1", formula="x_cf + a (x_std - x_cf) for tas, huss",
                               x_std=XS, x_cf=XC, seed=SEED, a_max=AMAX, p_zero=P0, p_one=P1, field_sigma_cells=SIG)
    out.attrs["description"] = "URBAN-AUGMENTED x_perfect (city signal scaled by a random factor 0..1.25 per hour/cell), walps256, TEB-fixed; " + str(c.attrs.get("description", ""))
    kinds = np.array(kinds); amean = np.array(amean)
    rep = dict(ok=bool(ok), n_hours=len(kinds), frac_zero=float((kinds == "zero").mean()), frac_one=float((kinds == "one").mean()),
               frac_field=float((kinds == "field").mean()), mean_a_all=float(amean.mean()), mean_a_field=float(amean[kinds == "field"].mean()),
               statistics={v: dict(mean_cf_aug=[float(old["mean"][i]), float(mean[i])], stdev_cf_aug=[float(old["stdev"][i]), float(std[i])]) for i, v in enumerate(V)},
               wall_s=round(time.time() - t_start, 1))
    json.dump(rep, open(f"{OUTD}/26_make_urbaug_report.json", "w"), indent=1); print(json.dumps(rep, indent=1), flush=True)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
