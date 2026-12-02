#!/usr/bin/env python3
"""
14_evaluate_6b.py -- thorough ensemble evaluation of a set of sampled 6b members (the baseline analysis of 6b-1 / 6b-2).
COMPUTES ONLY; figures come from 16_baseline_figures_6b.py (cheap to redo on a login node).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/14_evaluate_6b.py
Run  : sbatch slurm/eval_6b.sbatch <run_tag> <sample label> [--set NAME] [--target raw|df]   (CPU node, data in RAM)
       e.g. ... diff6b_x_parent fin_ep20 --set even      ... diff6b_x_parent blk40 --set blocks
            ... diff6b_x_parent fin_ep20 --set even_df --target df     (scores against the drift-free target, v2)
INPUTS inference/<run_tag>/<label>/samples_r*.npy (+ .json)   [11_sample_2022.py: (hours, M, 6, 65536), physical units]
       y, x zarrs (/walps256_sqsh), interp_x_to_y.npz (bilinear M.x), the 6a deterministic twin's 2022 predictions
       period_2018-2022/inference/det6a_<x_perfect|x_parent>/inference-last/pred_2022-MM.npy (picked from 'parent' in the tag),
       region masks of the 6a evaluation (period_2018-2022/eval/det6a_x_perfect/inference-last/region_masks.npz: all, sea, coast,
       city, suburban, mountain, rural_lowland, 5 edge bands) + 4 city/rural pairs defined here (D6b-13), f statics (sfturf, orog).
CONVENTIONS (as 07_evaluate_6a.py / 12_smoke_check_6b.py): the corrupt y huss pixel-hours (D6a-8) are masked for all variables;
       pr of members and of 6a is clipped at 0 before every score (O13 decision for 6b); display units huss g/kg, pr mm/h, psl Pa,
       tas K, wind m/s; spectra = Hann-windowed radial PSD (unit^2 km), effective resolution = shortest wavelength down to which the
       ratio field/target stays >= 0.5; grid row 0 = south.
WHAT IS COMPUTED (per variable; 'det' = 6a twin, 'bil' = bilinear M.x, 'mem' = 6b members)
  skill     fair CRPS, MAE of 6a / bilinear / one member, RMSE of ensemble mean / 6a / bilinear, ensemble spread (unbiased);
            per pixel (maps) and per hour x region (-> region, season, block, hour-of-day tables)
  calib.    rank histograms (target among M members, ties broken at random) per region; spread-error reliability
            (10 spread bins, quantiles of the spread)
  realism   per-hour fine-scale std of (field - bilinear); mean |gradient|; radial spectra (every 3rd hour); value histograms
  pr        wet hours (>= 0.1 mm/h) and wet amount per region; FSS for 0.1/1/5 mm/h over 2.5-162.5 km windows (every 2nd hour;
            6a, bilinear, members 1 and 2); rain cells >= 1 mm/h (8-connected): count, area, size classes
  points    hourly series at 6 points (4 city centres, highest mountain pixel, a sea pixel) for all fields
  cities    (D6b-13) city = sfturf >= 30 % within 12 km of the centre; rural = sfturf < 5 %, land > 50 %, 15-40 km away and within
            150 m of the city's median orography (relaxed to 50 km / 250 m, then 60 km / 400 m only if fewer than 50 pixels)
  time      (only for contiguous hours, e.g. the 14-day blocks) lag-1 h autocorrelation of the fine-scale part per pixel,
  (blocks)  v3: lag-3, lag-6 and lag-24 h autocorrelation of the fine-scale part per pixel ('lag3_*', 'lag6_*', 'lag24_*');
            member IMPRINT (v3): d_m = member m - ensemble mean; 'imprint_rms' = RMS over pixels of the time mean of d_m over all
            block hours (mean over members), 'dev_rms' = RMS of d_m over pixels and hours, 'imprint_ratio' = imprint/dev, and
            'imprint_map_m0' (time-mean d_0 per pixel). A member with a fixed fingerprint (e.g. frozen noise) has a large ratio;
            independent draws give about 1/sqrt(number of independent hours). Compare variants on the same hours.
            RMS hour-to-hour change; daily (UTC) Tmax/Tmin and pr totals per pixel and field; Tmax/Tmin errors; tropical
            nights (Tmin > 20 C), frost nights (Tmin < 0 C), wet days (>= 1 mm/day), wet-spell counts and lengths (hourly, >= 0.1 mm/h)
  selfcons (v2, kind-4 scores of report 10.3) per hour and member: RMS over the domain of the large-scale part of
            (field - bilinear M.x), with the DCT low-pass LP_L below, at L = 100 km ('sc100_*') and L = 25 km ('sc25_*', about
            two 12.5 km cells, i.e. the scales the input resolves). Members/6a near 0 = they keep the input's large scale
            (option A). 'sc*_target' with --target raw = the size of the drift between target and input (for pmf on its own
            input it is ~0, for EUR-12 input it is the drift); with --target df it is ~0 by construction (check 1).
DATA (v3) --zarr-suffix -tebfix: y, x, f from eurocities-*-walps256-2018-2022-tebfix.zarr (needs DATA_SQSH = the tebfix image in
       eval_6b.sbatch v3); --x-zarr overrides the input zarr (e.g. ../cityfree_sqsh/<zarr>). The 6a twin stays the v1 one.
TARGET (v2, report 10.3 kind 2) --target raw (default): y = EUROCITIES, as in v1 (all v1 keys unchanged).
       --target df: every score is computed against the DRIFT-FREE target y_df = y - LP_L(y - M.x), i.e. the input's large
       scale plus EUROCITIES' detail below L. LP_L = 2-D DCT-II low-pass on the 256 x 256 domain (even extension, so no
       wrap-around jump at the edges); DCT index k = (kx, ky) has wavelength 1280 km / |k|; transfer 1 for wavelengths
       >= 1.25 L, 0 for <= 0.8 L, cos^2 taper in |k| in between. L = 100 km for huss, psl, tas, uas, vas (the scale below
       which the phase-locking analysis shows EUROCITIES drifting from its parent); L = 250 km for pr (pr df scores are
       INDICATIVE ONLY: y_df for rain mixes a smooth large-scale correction into intermittent rain; it is clipped at 0).
       Masked pixel-hours (D6a-8) are set to residual 0 before filtering, so corrupt values do not spread.
       CHECK 1 (printed, in summary.json 'check1_df'): low-passed at L with the fully-passed modes only, y_df - M.x must be 0
       (ratio to the same quantity for y, before the pr clip; expected ~1e-7). CHECK 2 is done by comparing runs: for pmf on
       its own input (x = coarsened y) y - M.x has almost no large-scale part, so df scores must be close to raw scores.
       All other metrics (spectra, histograms, daily stats ...) are also recomputed against y_df; read only the hour-by-hour
       scores (crps, mae, rmse, spread, rank, reliability, region tables) from a df set; statistics come from raw sets.
OUTPUT eval/baseline_6b/<run_tag>/<set>/results.npz (all arrays, documented key by key in the 'README' entry inside it),
       summary.json (the main numbers), log in the sbatch log.
v1 2026-11-30. v3 2026-12-01: lag-3/6/24 h autocorrelations and the member imprint (time coherence tests). v2 2026-12-01: --target df (drift-free target) and the selfcons keys (sc100_*, sc25_*); v1 keys unchanged.
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
RD6A = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_pmf-imf_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/side"
SQ = "/walps256_sqsh"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
SCALE = dict(huss=1000.0, pr=3600.0, psl=1.0, tas=1.0, uas=1.0, vas=1.0)
DUNIT = dict(huss="g/kg", pr="mm/h", psl="Pa", tas="K", uas="m/s", vas="m/s")
HB = dict(huss=(0.0, 30.0, 3000), pr=(0.0, 120.0, 12000), psl=(95000.0, 106000.0, 2200), tas=(230.0, 330.0, 2000),
          uas=(-40.0, 40.0, 1600), vas=(-40.0, 40.0, 1600))       # display units
WET = 0.1                       # mm/h
FSS_THR = [0.1, 1.0, 5.0]       # mm/h
FSS_WIN = [1, 3, 9, 17, 33, 65] # pixels -> 2.5 ... 162.5 km
OBJ_THR = 1.0
OBJ_BINS = [1, 2, 5, 17, 65, 257, 65537]
L_KM, DX_KM = 640.0, 2.5
_W2 = np.outer(np.hanning(256), np.hanning(256))
_KR = (np.hypot(*(np.indices((256, 256)) - 128))).astype(int).ravel()
CITIES = {"milan": (45.464, 9.190), "turin": (45.070, 7.687), "lyon": (45.764, 4.836), "marseille": (43.296, 5.370)}

def radial_psd(a2d):          # identical to 07_evaluate_6a.py
    a2d = a2d - a2d.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a2d * _W2))) ** 2 / (a2d.size * (_W2 ** 2).sum())
    return np.bincount(_KR, P.ravel(), minlength=182)[:128] * L_KM

_KD = np.hypot(*np.indices((256, 256))).astype(np.float64)       # DCT index |k|; wavelength = 2 * 256 * 2.5 km / |k|
L_DF = dict(huss=100.0, pr=250.0, psl=100.0, tas=100.0, uas=100.0, vas=100.0)   # km, drift-free cut-off per variable

def lp_transfer(L_km, full_only=False):
    """DCT transfer function of the low-pass LP_L: 1 for wavelength >= 1.25 L, 0 for <= 0.8 L, cos^2 taper in |k| between.
    full_only=True returns the indicator of the fully passed modes (used by check 1)."""
    k1, k0 = 2 * 256 * DX_KM / (1.25 * L_km), 2 * 256 * DX_KM / (0.8 * L_km)
    if full_only:
        return (_KD <= k1).astype(np.float64)
    T = np.clip((k0 - _KD) / (k0 - k1), 0.0, 1.0)
    return np.sin(0.5 * np.pi * T) ** 2

def lowpass(f, T):
    """Apply a DCT transfer function T (256, 256) to f (..., 65536); returns float64 (..., 65536). Row 0 = south (irrelevant)."""
    from scipy.fft import dctn, idctn
    g = np.asarray(f, dtype=np.float64).reshape(-1, 256, 256)
    out = idctn(dctn(g, type=2, axes=(1, 2), norm="ortho") * T, type=2, axes=(1, 2), norm="ortho")
    return out.reshape(np.shape(f))

def mean_grad(f2d):           # mean |grad| in unit/km, centred differences (np.gradient)
    return float(np.hypot(*np.gradient(f2d, DX_KM)).mean())

G = {}
def work(vi):
    """All metrics for one variable. Reads the shared arrays written by main() (memmaps in TMP)."""
    t0 = time.time()
    v = VARS[vi]; sc = SCALE[v]
    TMP, M, H = G["TMP"], G["M"], G["H"]
    S = np.load(f"{TMP}/S.npy", mmap_mode="r")             # (H, M, 6, N) float32
    Y = np.load(f"{TMP}/Y.npy", mmap_mode="r"); B = np.load(f"{TMP}/B.npy", mmap_mode="r"); D = np.load(f"{TMP}/D.npy", mmap_mode="r")
    W = np.load(f"{TMP}/W.npy"); Mreg = G["Mreg"]; R = Mreg.shape[1]; N = W.shape[1]
    rng = np.random.default_rng(1000 + vi)
    e = np.ascontiguousarray(S[:, :, vi, :], dtype=np.float32) * sc
    t = np.asarray(Y[:, vi, :], dtype=np.float32) * sc
    b = np.asarray(B[:, vi, :], dtype=np.float32) * sc
    d = np.asarray(D[:, vi, :], dtype=np.float32) * sc
    o = {}
    if v == "pr":
        o["neg_frac_mem_raw"] = float((e < 0).mean()); o["neg_frac_det_raw"] = float((d < 0).mean())
        e = np.maximum(e, 0); d = np.maximum(d, 0); b = np.maximum(b, 0); t = np.maximum(t, 0)
    Wf = W.astype(np.float32)
    # ---------------- skill, per pixel and per hour x region; rank histograms; reliability
    keys = ["crps", "mae_det", "mae_bil", "mae_mem1", "se_mean", "se_det", "se_bil", "var_u", "bias_mem", "bias_det", "n"]
    px = {k: np.zeros(N) for k in keys}
    hr = {k: np.zeros((H, R)) for k in keys}
    rank = np.zeros((R, M + 1))
    sub = e[::max(1, H // 50)].std(1, ddof=1).ravel()
    edges = np.unique(np.quantile(sub, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    rel = {k: np.zeros(len(edges) - 1) for k in ("n", "var", "se")}
    cw = (2 * np.arange(1, M + 1) - M - 1).astype(np.float32)[None, :, None]
    for h0 in range(0, H, 48):
        sl = slice(h0, min(H, h0 + 48))
        ee, tt, bb, dd, ww = e[sl], t[sl], b[sl], d[sl], Wf[sl]
        es = np.sort(ee, axis=1)
        t1 = np.abs(ee - tt[:, None]).mean(1)
        t2 = 2 * (es * cw).sum(1) / (2 * M * (M - 1))
        em = ee.mean(1); vu = ee.var(1, ddof=1)
        q = dict(crps=t1 - t2, mae_det=np.abs(dd - tt), mae_bil=np.abs(bb - tt), mae_mem1=np.abs(ee[:, 0] - tt),
                 se_mean=(em - tt) ** 2, se_det=(dd - tt) ** 2, se_bil=(bb - tt) ** 2, var_u=vu, bias_mem=em - tt,
                 bias_det=dd - tt, n=np.ones_like(tt))
        for k in keys:
            qq = q[k].astype(np.float64) * ww
            px[k] += qq.sum(0); hr[k][sl] = qq @ Mreg
        below = (ee < tt[:, None]).sum(1); ties = (ee == tt[:, None]).sum(1)
        rk = below + np.floor(rng.random(below.shape) * (ties + 1)).astype(int)
        for r_ in range(R):
            sel = (Mreg[:, r_] > 0)[None, :] & (ww > 0)
            rank[r_] += np.bincount(rk[sel], minlength=M + 1)[:M + 1]
        sb = np.digitize(np.sqrt(vu), edges[1:-1])
        okw = ww > 0
        rel["n"] += np.bincount(sb[okw], minlength=len(edges) - 1)
        rel["var"] += np.bincount(sb[okw], vu[okw], minlength=len(edges) - 1)
        rel["se"] += np.bincount(sb[okw], ((em - tt) ** 2)[okw], minlength=len(edges) - 1)
    o.update({f"px_{k}": px[k] for k in keys}); o.update({f"hr_{k}": hr[k] for k in keys})
    o["rank"] = rank; o["rel_edges"] = edges; o.update({f"rel_{k}": rel[k] for k in rel})
    # ---------------- realism: fine-scale std, gradients, spectra, histograms, region-mean series
    fs = lambda f: (f - b).std(axis=-1)
    o["finestd_target"] = fs(t); o["finestd_det"] = fs(d); o["finestd_bil"] = np.zeros(H)
    o["finestd_mem"] = np.stack([fs(e[:, m]) for m in range(M)], 1)                     # (H, M)
    hs = np.arange(0, H, 3)
    psd = {k: np.zeros(128) for k in ("target", "det", "bil", "mem")}
    grd = {k: 0.0 for k in psd}
    for h in hs:
        for k, f in (("target", t[h]), ("det", d[h]), ("bil", b[h])):
            psd[k] += radial_psd(f.reshape(256, 256)); grd[k] += mean_grad(f.reshape(256, 256))
        for m in range(M):
            psd["mem"] += radial_psd(e[h, m].reshape(256, 256)) / M; grd["mem"] += mean_grad(e[h, m].reshape(256, 256)) / M
    o.update({f"psd_{k}": psd[k] / len(hs) for k in psd}); o.update({f"grad_{k}": grd[k] / len(hs) for k in grd})
    lo, hi, nb = HB[v]; wm = W.ravel()
    for k, f in (("target", t), ("det", d), ("bil", b)):
        o[f"hist_{k}"] = np.histogram(np.clip(f.ravel()[wm], lo, hi), bins=nb, range=(lo, hi))[0]
    o["hist_mem"] = sum(np.histogram(np.clip(e[:, m].ravel()[wm], lo, hi), bins=nb, range=(lo, hi))[0] for m in range(M))
    o["regmean_target"] = (t * Wf) @ Mreg; o["regmean_det"] = (d * Wf) @ Mreg; o["regmean_bil"] = (b * Wf) @ Mreg
    o["regmean_mem"] = np.stack([(e[:, m] * Wf) @ Mreg for m in range(M)], 1)        # (H, M, R) sums; divide by hr_n
    P_ = G["points"]
    o["pt_target"] = t[:, P_]; o["pt_det"] = d[:, P_]; o["pt_bil"] = b[:, P_]; o["pt_mem"] = e[:, :, P_]
    # ---------------- self-consistency (v2): RMS of the large-scale part of (field - bilinear), per hour (and member)
    okp = Wf > 0
    def lsrms(f, T):
        q_ = lowpass((f - b) * okp, T)
        return np.sqrt((q_ ** 2 * okp).sum(-1) / np.maximum(okp.sum(-1), 1))
    for L_, nm in ((100.0, "sc100"), (25.0, "sc25")):
        T_ = lp_transfer(L_)
        o[f"{nm}_target"] = lsrms(t, T_).astype(np.float32); o[f"{nm}_det"] = lsrms(d, T_).astype(np.float32)
        o[f"{nm}_mem"] = np.stack([lsrms(e[:, m], T_) for m in range(M)], 1).astype(np.float32)     # (H, M)
    # ---------------- pr structure
    if v == "pr":
        from scipy.ndimage import uniform_filter, label
        for k, f in (("target", t), ("det", d), ("bil", b), ("mem1", e[:, 0])):
            wet = (f >= WET) * Wf
            o[f"wet_n_{k}"] = (wet @ Mreg).sum(0); o[f"wet_sum_{k}"] = ((f * wet) @ Mreg).sum(0)
        o["wet_n_mem"] = sum(((e[:, m] >= WET) * Wf) @ Mreg for m in range(M)).sum(0) / M
        o["wet_sum_mem"] = sum(((e[:, m] * (e[:, m] >= WET)) * Wf) @ Mreg for m in range(M)).sum(0) / M
        FN = ("det", "bil", "mem1", "mem2")
        fnum = {k: np.zeros((len(FSS_THR), len(FSS_WIN))) for k in FN}; fden = {k: np.zeros((len(FSS_THR), len(FSS_WIN))) for k in FN}
        base = np.zeros(len(FSS_THR))
        cells = {k: dict(n=0, area=0, hist=np.zeros(len(OBJ_BINS) - 1)) for k in ("target", "det", "bil", "mem")}
        for h in range(0, H, 2):
            fl = {"target": t[h], "det": d[h], "bil": b[h], "mem1": e[h, 0], "mem2": e[h, min(1, M - 1)]}
            for ti, thr in enumerate(FSS_THR):
                bo = (fl["target"] >= thr).reshape(256, 256).astype(np.float32); base[ti] += bo.mean()
                for wi, n in enumerate(FSS_WIN):
                    po = bo if n == 1 else uniform_filter(bo, n, mode="constant")
                    for k in FN:
                        bf = (fl[k] >= thr).reshape(256, 256).astype(np.float32)
                        pf = bf if n == 1 else uniform_filter(bf, n, mode="constant")
                        fnum[k][ti, wi] += float(((pf - po) ** 2).sum()); fden[k][ti, wi] += float((pf ** 2).sum() + (po ** 2).sum())
        for h in range(H):
            for k, fields in (("target", [t[h]]), ("det", [d[h]]), ("bil", [b[h]]), ("mem", [e[h, m] for m in range(M)])):
                for f in fields:
                    lab, nobj = label((f >= OBJ_THR).reshape(256, 256), structure=np.ones((3, 3), int))
                    if nobj:
                        sz = np.bincount(lab.ravel())[1:]
                        cells[k]["n"] += nobj / len(fields); cells[k]["area"] += sz.sum() / len(fields)
                        cells[k]["hist"] += np.histogram(sz, bins=OBJ_BINS)[0] / len(fields)
        for k in FN:
            o[f"fss_num_{k}"], o[f"fss_den_{k}"] = fnum[k], fden[k]
        o["fss_base"] = base / len(range(0, H, 2)); o["fss_nh"] = len(range(0, H, 2))
        for k in cells:
            o[f"cells_n_{k}"], o[f"cells_area_{k}"], o[f"cells_hist_{k}"] = cells[k]["n"], cells[k]["area"], cells[k]["hist"]
    # ---------------- time coherence and daily statistics (contiguous segments only)
    segs = G["segs"]
    if segs:
        S0 = {k: np.zeros(N) for k in ("target", "det", "mem")}
        acc = {k: dict(S0=np.zeros(N), S1=np.zeros(N), S00=np.zeros(N), S11=np.zeros(N), S01=np.zeros(N), n=0) for k in ("target", "det", "mem")}
        dch = {k: np.zeros(N) for k in ("target", "det", "bil", "mem")}; npair = 0
        for s0, s1 in segs:
            r_t, r_d, r_b = t[s0:s1] - b[s0:s1], d[s0:s1] - b[s0:s1], b[s0:s1]
            fl = {"target": [r_t], "det": [r_d], "mem": [e[s0:s1, m] - b[s0:s1] for m in range(M)]}
            for k, L_ in fl.items():
                for f in L_:
                    p0, p1 = f[:-1].astype(np.float64), f[1:].astype(np.float64); w_ = 1.0 / len(L_)
                    a_ = acc[k]; a_["S0"] += w_ * p0.sum(0); a_["S1"] += w_ * p1.sum(0); a_["S00"] += w_ * (p0 * p0).sum(0)
                    a_["S11"] += w_ * (p1 * p1).sum(0); a_["S01"] += w_ * (p0 * p1).sum(0)
                acc[k]["n"] += (s1 - s0 - 1)
            for k, L_ in (("target", [t[s0:s1]]), ("det", [d[s0:s1]]), ("bil", [b[s0:s1]]), ("mem", [e[s0:s1, m] for m in range(M)])):
                for f in L_:
                    dch[k] += ((f[1:] - f[:-1]).astype(np.float64) ** 2).sum(0) / len(L_)
            npair += s1 - s0 - 1
        def lagk(fl, k):                     # per-pixel lag-k correlation over all segments, pooled over the fields in fl
            S0_, S1_, S00_, S11_, S01_ = (np.zeros(N) for _ in range(5)); n_ = 0
            for f, s0, s1 in fl:
                if s1 - s0 <= k: continue
                p0, p1 = f[s0:s1 - k].astype(np.float64), f[s0 + k:s1].astype(np.float64)
                S0_ += p0.sum(0); S1_ += p1.sum(0); S00_ += (p0 * p0).sum(0); S11_ += (p1 * p1).sum(0); S01_ += (p0 * p1).sum(0); n_ += s1 - s0 - k
            cov = S01_ / n_ - (S0_ / n_) * (S1_ / n_)
            return (cov / np.sqrt(np.maximum(S00_ / n_ - (S0_ / n_) ** 2, 1e-30) * np.maximum(S11_ / n_ - (S1_ / n_) ** 2, 1e-30))).astype(np.float32)
        rt_, rd_ = t - b, d - b
        for k in (3, 6, 24):
            o[f"lag{k}_target"] = lagk([(rt_, s0, s1) for s0, s1 in segs], k)
            o[f"lag{k}_det"] = lagk([(rd_, s0, s1) for s0, s1 in segs], k)
            o[f"lag{k}_mem"] = lagk([(e[:, m] - b, s0, s1) for m in range(M) for s0, s1 in segs], k)
        del rt_, rd_
        imp = np.zeros((M, N)); dev2, nh = 0.0, 0
        for s0, s1 in segs:
            dm = e[s0:s1] - e[s0:s1].mean(1, keepdims=True)            # (h, M, N)
            imp += dm.sum(0); dev2 += float((dm.astype(np.float64) ** 2).sum()); nh += s1 - s0
        imp /= nh
        o["imprint_rms"] = float(np.sqrt((imp ** 2).mean())); o["dev_rms"] = float(np.sqrt(dev2 / (nh * M * N)))
        o["imprint_ratio"] = o["imprint_rms"] / max(o["dev_rms"], 1e-30); o["imprint_map_m0"] = imp[0].astype(np.float32)
        for k, a_ in acc.items():
            n_ = a_["n"]
            cov = a_["S01"] / n_ - (a_["S0"] / n_) * (a_["S1"] / n_)
            va = np.maximum(a_["S00"] / n_ - (a_["S0"] / n_) ** 2, 1e-30); vb = np.maximum(a_["S11"] / n_ - (a_["S1"] / n_) ** 2, 1e-30)
            o[f"lag1_{k}"] = (cov / np.sqrt(va * vb)).astype(np.float32)
        for k in dch:
            o[f"dchg_{k}"] = np.sqrt(dch[k] / npair).astype(np.float32)
        days = G["days"]                       # list of (day string, hour indices) for complete UTC days
        if v in ("tas", "pr") and days:
            agg = (lambda f, ix: f[ix].max(0), lambda f, ix: f[ix].min(0)) if v == "tas" else (lambda f, ix: f[ix].sum(0),)
            names = ("dmax", "dmin") if v == "tas" else ("dsum",)
            for nm, fn in zip(names, agg):
                o[f"{nm}_target"] = np.stack([fn(t, ix) for _, ix in days]).astype(np.float32)
                o[f"{nm}_det"] = np.stack([fn(d, ix) for _, ix in days]).astype(np.float32)
                o[f"{nm}_bil"] = np.stack([fn(b, ix) for _, ix in days]).astype(np.float32)
                o[f"{nm}_mem"] = np.stack([np.stack([fn(e[:, m], ix) for m in range(M)]) for _, ix in days]).astype(np.float32)  # (D, M, N)
            if v == "pr":
                for k, L_ in (("target", [t]), ("det", [d]), ("mem", [e[:, m] for m in range(M)])):
                    ns, nw = np.zeros(N), np.zeros(N)
                    for f in L_:
                        for s0, s1 in segs:
                            w_ = f[s0:s1] >= WET
                            ns += (w_[0] + (w_[1:] & ~w_[:-1]).sum(0)) / len(L_); nw += w_.sum(0) / len(L_)
                    o[f"spell_n_{k}"], o[f"spell_wethours_{k}"] = ns, nw
    o["sec"] = time.time() - t0
    print(f"  {v}: done in {o['sec']:.0f} s", flush=True)
    return v, o

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("label"); ap.add_argument("--set", default=None); ap.add_argument("--nwork", type=int, default=6)
    ap.add_argument("--tmp", default=os.environ.get("EVAL_TMP", "/tmp"))
    ap.add_argument("--target", choices=("raw", "df"), default="raw", help="raw = EUROCITIES; df = drift-free target (v2)")
    ap.add_argument("--zarr-suffix", default="", help="e.g. -tebfix: y, x and f zarrs eurocities-*-walps256-2018-2022<suffix>.zarr (v3)")
    ap.add_argument("--x-zarr", default=None, help="input zarr relative to /walps256_sqsh or absolute; overrides the tag rule (v3)")
    a = ap.parse_args()
    SET = a.set or a.label
    XZ = "x-parent" if "parent" in a.tag else "x-perfect"
    DET = f"{RD6A}/inference/det6a_{XZ.replace('-', '_')}/inference-last"
    OUT = f"{RD}/eval/baseline_6b/{a.tag}/{SET}"; os.makedirs(OUT, exist_ok=True)
    TMP = f"{a.tmp}/eval6b_{os.getpid()}"; os.makedirs(TMP, exist_ok=True)
    t0 = time.time()
    js = sorted(glob.glob(f"{RD}/inference/{a.tag}/{a.label}/samples_r*.json"), key=lambda p: int(p.split("_r")[-1][:-5]))
    J = [json.load(open(p)) for p in js]
    zi = np.concatenate([j["zarr_index"] for j in J]).astype(int)
    S = np.concatenate([np.load(p.replace(".json", ".npy"), mmap_mode="r") for p in js]); H, M = S.shape[:2]
    np.save(f"{TMP}/S.npy", S); del S
    from anemoi.datasets import open_dataset
    sx = a.zarr_suffix
    XP = (a.x_zarr if a.x_zarr.startswith("/") else f"{SQ}/{a.x_zarr}") if a.x_zarr else f"{SQ}/eurocities-{XZ}-walps256-2018-2022{sx}.zarr"
    y = open_dataset(f"{SQ}/eurocities-y-walps256-2018-2022{sx}.zarr"); x = open_dataset(XP)
    f_ = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022{sx}.zarr")
    print(f"target y{sx or ' (v1 data)'}; input {XP}", flush=True)
    zd = y.dates.astype("datetime64[s]"); ds = zd[zi]
    assert (np.diff(zi) > 0).all(), "hours must be increasing"
    A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
    Y = np.stack([np.asarray(y[int(i)])[:, 0, :] for i in zi]).astype(np.float32)
    X = np.stack([np.asarray(x[int(i)])[:, 0, :] for i in zi]).astype(np.float64)
    B = (A @ X.transpose(2, 0, 1).reshape(X.shape[2], -1)).reshape(-1, H, 6).transpose(1, 2, 0).astype(np.float32); del X
    D = np.empty_like(Y)
    for k, dd in enumerate(ds.astype(str)):
        m = int(dd[5:7]); jj = json.load(open(f"{DET}/pred_2022-{m:02d}.json"))
        off = int((np.datetime64(dd) - np.datetime64(jj["first"])) / np.timedelta64(1, "h"))
        D[k] = np.load(f"{DET}/pred_2022-{m:02d}.npy", mmap_mode="r")[off]
    np.save(f"{TMP}/Y.npy", Y); np.save(f"{TMP}/B.npy", B); np.save(f"{TMP}/D.npy", D)
    bj = json.load(open(f"{RD6A}/docs/bad_values_scan_2018-2022.json"))["results"]
    bad = {}
    for dd, p, _ in bj.get("y:huss", {}).get("all", []):
        bad.setdefault(dd, []).append(int(p))
    W = np.ones((H, Y.shape[2]), bool)
    for k, dd in enumerate(ds.astype(str)):
        for p in bad.get(dd, []):
            W[k, p] = False
    np.save(f"{TMP}/W.npy", W)
    check1 = {}
    if a.target == "df":                 # drift-free target y_df = y - LP_L(y - M.x), residual 0 at masked pixel-hours (v2)
        for vi, v in enumerate(VARS):
            r_ = (Y[:, vi, :].astype(np.float64) - B[:, vi, :]) * W
            rls = lowpass(r_, lp_transfer(L_DF[v]))
            ydf = Y[:, vi, :] - rls
            Tf = lp_transfer(L_DF[v], full_only=True)
            num = np.sqrt((lowpass(r_ - rls, Tf) ** 2).mean()); den = np.sqrt((lowpass(r_, Tf) ** 2).mean())
            check1[v] = dict(L_km=L_DF[v], rms_ls_residual_y=float(den), rms_ls_residual_ydf=float(num),
                             ratio=float(num / max(den, 1e-30)), rms_removed=float(np.sqrt((rls ** 2).mean())))
            Y[:, vi, :] = np.where(W, ydf, Y[:, vi, :]).astype(np.float32)
            print(f"  drift-free target {v}: L = {L_DF[v]:.0f} km, removed RMS {check1[v]['rms_removed']:.4g} (SI units), "
                  f"check 1 ratio {check1[v]['ratio']:.2e}", flush=True)
        assert all(c["ratio"] < 1e-3 for c in check1.values()), f"check 1 failed: {check1}"
        np.save(f"{TMP}/Y.npy", Y)
    # regions: 6a masks + city/rural pairs (D6b-13)
    rm = np.load(f"{RD6A}/eval/det6a_x_perfect/inference-last/region_masks.npz", allow_pickle=True)
    RN = [str(n) for n in rm["names"]]; masks = [rm[f"mask_{n}"] for n in RN]
    lat, lon = rm["lat"], rm["lon"]
    i0 = int(np.where(zd == np.datetime64("2022-07-01T00:00:00"))[0][0])
    st = {n: np.asarray(f_[i0])[list(f_.variables).index(n), 0, :] for n in ("sfturf", "orog", "land_fraction_nolakes")}
    points, pnames = [], []
    def dist_km(la, lo):
        return 6371.0 * np.hypot(np.radians(lat - la), np.radians(lon - lo) * np.cos(np.radians(la)))
    for c, (la, lo) in CITIES.items():
        dk = dist_km(la, lo)
        city = (dk <= 12) & (st["sfturf"] >= 30)
        oc = float(np.median(st["orog"][city])) if city.any() else 0.0
        rural = np.zeros_like(city)
        for rmax, dz in ((40, 150), (50, 250), (60, 400)):       # relax only if a ring is empty (coastal/mountain cities)
            rural = (dk >= 15) & (dk <= rmax) & (st["sfturf"] < 5) & (st["land_fraction_nolakes"] > 50) & (np.abs(st["orog"] - oc) <= dz)
            if rural.sum() >= 50:
                break
        print(f"city {c}: {int(city.sum())} city px (median orog {oc:.0f} m), {int(rural.sum())} rural px (ring <= {rmax} km, |dz| <= {dz} m)", flush=True)
        RN += [f"city_{c}", f"rural_{c}"]; masks += [city, rural]
        cand = np.where(dk <= 6)[0]; points.append(int(cand[np.argmax(st["sfturf"][cand])])); pnames.append(f"{c}_centre")
    points.append(int(np.argmax(st["orog"]))); pnames.append("highest_mountain")
    sea = rm["mask_sea"] & (rm["edge_km"] > 50); points.append(int(np.where(sea)[0][len(np.where(sea)[0]) // 2])); pnames.append("sea_point")
    Mreg = np.stack(masks, 1).astype(np.float32)
    counts = {n: int(m_.sum()) for n, m_ in zip(RN, masks)}
    print("regions:", counts, flush=True)
    assert all(c_ > 0 for c_ in counts.values()), "empty region"
    # contiguous segments and complete UTC days
    segs, s0 = [], 0
    for k in range(1, H + 1):
        if k == H or (zd[zi[k]] - zd[zi[k - 1]]) != np.timedelta64(3600, "s"):
            if k - s0 >= 24:
                segs.append((s0, k))
            s0 = k
    dayl = ds.astype("datetime64[D]")
    days = []
    for s0_, s1_ in segs:
        for u in np.unique(dayl[s0_:s1_]):
            ix = np.arange(s0_, s1_)[dayl[s0_:s1_] == u]
            if len(ix) == 24:
                days.append((str(u), ix))
    print(f"{a.tag} {a.label} -> set {SET}: {H} hours ({ds[0]} .. {ds[-1]}), {M} members, {len(segs)} contiguous segments, "
          f"{len(days)} complete days; inputs ready in {time.time() - t0:.0f} s", flush=True)
    G.update(TMP=TMP, M=M, H=H, Mreg=Mreg, segs=segs, days=days, points=np.array(points))
    with Pool(min(a.nwork, 6)) as pool:
        res = dict(pool.map(work, range(6)))
    out = dict(README=np.array(__doc__), tag=a.tag, label=a.label, set=SET, target=np.array(a.target), x_zarr=np.array(XP), zarr_suffix=np.array(sx), dates=ds.astype(str), zarr_index=zi, members=M,
               regions=np.array(RN), region_counts=np.array([counts[n] for n in RN]), points=np.array(points), point_names=np.array(pnames),
               segs=np.array(segs), day_names=np.array([d_ for d_, _ in days]), lat=lat, lon=lon,
               sfturf=st["sfturf"], orog=st["orog"], hb=np.array([HB[v] for v in VARS]), fss_thr=np.array(FSS_THR),
               fss_win=np.array(FSS_WIN), obj_bins=np.array(OBJ_BINS), checkpoint=np.array(J[0]["checkpoint"]),
               steps=np.array(str(J[0]["steps"])), s_per_member_hour=np.array(np.mean([j["s_per_member_hour"] for j in J])))
    for v, o in res.items():
        for k, val in o.items():
            out[f"{v}__{k}"] = np.asarray(val)
    np.savez_compressed(f"{OUT}/results.npz", **out)
    summ = {}
    for v in VARS:
        o = res[v]; n = o["px_n"].sum()
        summ[v] = dict(crps=o["px_crps"].sum() / n, mae_det=o["px_mae_det"].sum() / n, mae_bil=o["px_mae_bil"].sum() / n,
                       mae_mem1=o["px_mae_mem1"].sum() / n, rmse_ensmean=np.sqrt(o["px_se_mean"].sum() / n),
                       rmse_det=np.sqrt(o["px_se_det"].sum() / n), rmse_bil=np.sqrt(o["px_se_bil"].sum() / n),
                       spread_skill=float(np.sqrt((M + 1) / M) * np.sqrt(o["px_var_u"].sum() / n) / np.sqrt(o["px_se_mean"].sum() / n)),
                       sc100_mem=float(np.mean(o["sc100_mem"])), sc100_det=float(np.mean(o["sc100_det"])),
                       sc100_target=float(np.mean(o["sc100_target"])), sc25_mem=float(np.mean(o["sc25_mem"])),
                       sc25_det=float(np.mean(o["sc25_det"])), sc25_target=float(np.mean(o["sc25_target"])),
                       unit=DUNIT[v])
        summ[v] = {k: (float(x_) if not isinstance(x_, str) else x_) for k, x_ in summ[v].items()}
    json.dump(dict(tag=a.tag, label=a.label, set=SET, target=a.target, x_zarr=XP, zarr_suffix=sx, hours=int(H), members=int(M), first=str(ds[0]),
                   last=str(ds[-1]), regions=counts, variables=summ, check1_df=check1), open(f"{OUT}/summary.json", "w"), indent=1)
    for k in ("S", "Y", "B", "D", "W"):
        os.remove(f"{TMP}/{k}.npy")
    os.rmdir(TMP)
    print(json.dumps(summ, indent=1)); print(f"wrote {OUT} in {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    main()
