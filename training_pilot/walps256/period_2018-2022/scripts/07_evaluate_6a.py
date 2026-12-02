#!/usr/bin/env python3
"""
07_evaluate_6a.py -- score the 2022 predictions of one 6a run against the 2.5 km target and the bilinear baseline M.x.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/07_evaluate_6a.py
Run  : sbatch slurm/eval_6a.sbatch <run_tag> [<ckpt label>]    (CPU debug node, data staged into RAM, ~10-15 min)
       Input = inference/<run_tag>/<label>/pred_2022-MM.npy from slurm/predict_6a.sbatch (default label inference-last).
Template: det_201907/scripts/07_evaluate.py (July 2019, 145 h). Extended for step 6a (handoff done-criteria 2-4).

MASK  The 6 corrupt target pixel-hours of y huss (docs/bad_values_scan_2018-2022.json, D6a-8; 4 of them in 2022) are
      excluded from EVERY score of EVERY variable (the pixel-hour is dropped as a whole). The unmasked overall RMSE is also
      reported, for the comparison with the training-time validation metric (CHECK D).
CHECKS
  A  grid: grids.npz fine_lat/fine_lon (used for the region masks and maps) == y-zarr latitudes/longitudes, and edge
     distances have the same 256x256 point order
  B  time: 12 prediction files, 8,759 hours in total, dates 2022-01-01T00 .. 2022-12-31T22 == zarr dates
  C  emulator RMSE < bilinear RMSE for every variable (the done-criterion for x_perfect; reported for x_parent)
  D  unmasked overall MSE vs the last val_mse_metric/<var>/1 of the run (mlflow; validation uses 8,752 of the 8,759
     hours): relative difference printed (WARN if > 5%)
SCORES (all over 2022, unweighted means over points; all fine cells have ~the same area)
  overall / per season (DJF = Jan, Feb, Dec 2022) / per region / per edge-distance band: RMSE, bias of emulator and
  bilinear, ratio emu/bilinear, n.
  Regions (from the f-zarr statics; the fractions there are in PERCENT, 0-100; pixel counts printed):
    all; sea (sea_fraction >= 50 %); coast (land within 10 km = 4 px of a sea pixel); city (sfturf >= 30 %);
    suburban (10 % <= sfturf < 30 %); mountain (orog >= 1000 m); rural_lowland (land, orog < 500 m, sfturf < 5 %, not coast)
    (first test run 24075845 used 0-1 thresholds by mistake: suburban came out empty -> fixed)
  Edge bands (distance to the walps256 border): 0-10, 10-25, 25-50, 50-100, >=100 km.
  pr and huss: fraction of negative emulator values, RMSE after clipping at 0.
  tails: quantiles p50 p90 p99 p99.9 p99.99 of all pixel-hours (target, emulator, bilinear), from fixed-bin histograms.
  extremes: daily Tmax / Tmin (UTC days) RMSE and bias per region; annual max of tas per pixel (mean error);
            wet-hour frequency (pr > 0.1 mm/h) and mean wet-hour intensity per region.
  time coherence (deterministic baseline for D18): lag-1 h autocorrelation of the fine-scale part r = field - M.x
            (emulator vs target), and RMS hour-to-hour change of the full field (emulator, target, bilinear), per region.
  spectra: radial power spectra of every variable (every 6th hour), annual and per season.
  SHARPNESS (v2, 2026-11-28: how much fine-scale structure the emulator keeps vs smooths away)
  - spectral ratio: power of the emulator (and of bilinear) / power of the target, per wavelength; 1 = same amount of
    variance at that scale, < 1 = smoothed. "Effective resolution" = the shortest wavelength down to which the ratio
    stays >= 0.5 at all longer wavelengths. Band ratios = share of the target variance kept in 5-10, 10-25, 25-50,
    50-100 km bands.
  - gradient ratio: mean |grad f| of the emulator / of the target (unit per km; 2.5 km centred differences, every 6th hour);
    < 1 = weaker gradients = blurrier fronts, coastlines, valley edges. Per region as well.
  - pr only: fractions skill score (FSS, Roberts & Lean 2008) for thresholds 0.1, 1, 5 mm/h over windows of 1-65 px
    (2.5-162 km): FSS = 1 - sum (Pf - Po)^2 / (sum Pf^2 + sum Po^2), with Pf, Po the fraction of pixels above the threshold in
    each window; the "useful scale" is the smallest window with FSS >= 0.5 + f0/2 (f0 = observed base rate).
    Rain cells: connected areas (8-neighbour) with pr >= 1 mm/h, every hour: number per hour and mean area (km2), and a
    size histogram. A smoothed field has fewer, larger, weaker cells.
FIGURES  eval/<tag>/<label>/maps_rmse.png (per-pixel RMSE emu, bilinear, ratio, bias for tas pr huss uas psl),
         spectra.png (power spectral density, unit^2 km), spectral_ratio.png, pr_structure.png (FSS + rain cells),
         samples_<date>.png (the hottest and the wettest hour of 2022), region_masks.png; all with units, north up,
         axes in km from the SW corner of walps256. Region figures from these results: scripts/09_region_figures.py
         (uses region_masks.npz written here).
OUTPUT   eval/<tag>/<label>/{metrics_overall,metrics_season,metrics_region,metrics_edge,tails,extremes,coherence,sharpness}.csv,
         region_masks.npz (the boolean masks, edge distance, latitude), eval.json (everything), summary.md
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
R = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
SIDE = f"{R}/datasets/walps256/data/side/sub_walps256"
SQ = "/walps256_sqsh"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
UNITS = dict(huss="kg/kg", pr="kg m-2 s-1", psl="Pa", tas="K", uas="m/s", vas="m/s")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
EDGES = [0, 10, 25, 50, 100, 1e9]
HB = dict(huss=(0.0, 0.03, 3000), pr=(0.0, 120.0 / 3600, 12000), psl=(95000.0, 106000.0, 2200), tas=(230.0, 330.0, 2000),
          uas=(-40.0, 40.0, 1600), vas=(-40.0, 40.0, 1600))
QS = [0.5, 0.9, 0.99, 0.999, 0.9999]
WET = 0.1 / 3600   # 0.1 mm/h in kg m-2 s-1
SCALE = dict(huss=1000.0, pr=3600.0, psl=1.0, tas=1.0, uas=1.0, vas=1.0)          # to display units
DUNIT = dict(huss="g/kg", pr="mm/h", psl="Pa", tas="K", uas="m/s", vas="m/s")
DX_KM, L_KM = 2.5, 256 * 2.5
FSS_THR = [0.1, 1.0, 5.0]               # mm/h
FSS_WIN = [1, 3, 9, 17, 33, 65]         # pixels (odd) -> 2.5, 7.5, 22.5, 42.5, 82.5, 162.5 km
OBJ_THR = 1.0                           # mm/h, rain-cell threshold
OBJ_BINS = [1, 2, 5, 17, 65, 257, 65537]  # cell sizes in pixels: 1, 2-4, 5-16, 17-64, 65-256, >256 (x 6.25 km2)
BANDS = [(5, 10), (10, 25), (25, 50), (50, 100)]
_W2 = np.outer(np.hanning(256), np.hanning(256))
_KR = (np.hypot(*(np.indices((256, 256)) - 128))).astype(int).ravel()

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("label", nargs="?", default="inference-last"); ap.add_argument("--nwork", type=int, default=12)
a = ap.parse_args()
XZ = "x-parent" if "parent" in a.tag else "x-perfect"
PD = f"{RD}/inference/{a.tag}/{a.label}"
EV = f"{RD}/eval/{a.tag}/{a.label}"; os.makedirs(EV, exist_ok=True)
G = {}

def radial_psd(a2d):
    """Radial power spectral density in unit^2 km (v2). With P = |FFT(a w)|^2 / (N sum w^2), sum(P) is the (window-
    weighted) variance (Parseval); summing P over each integer wavenumber ring k gives the variance in that ring, and
    dividing by the ring width dk = 1/L (L = 640 km) gives a density. Index k = 1..127 <-> wavelength L/k."""
    a2d = a2d - a2d.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a2d * _W2))) ** 2 / (a2d.size * (_W2 ** 2).sum())
    return np.bincount(_KR, P.ravel(), minlength=182)[:128] * L_KM

def _init(masks, bad):
    from anemoi.datasets import open_dataset
    G["y"] = open_dataset(f"{SQ}/eurocities-y-walps256-2018-2022.zarr")
    G["x"] = open_dataset(f"{SQ}/eurocities-{XZ}-walps256-2018-2022.zarr")
    G["A"] = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
    G["M"] = masks          # (N, R) float32 region + edge-band membership
    G["bad"] = bad          # dict date-string -> list of points

def work(m):
    t0 = time.time()
    y, x, A, M = G["y"], G["x"], G["A"], G["M"]
    dates = y.dates.astype("datetime64[s]")
    idx = np.where(dates.astype("datetime64[M]") == np.datetime64(f"2022-{m:02d}"))[0]
    E = np.load(f"{PD}/pred_2022-{m:02d}.npy", mmap_mode="r")
    assert E.shape == (len(idx), 6, 65536), (E.shape, len(idx))
    Y = np.asarray(y[int(idx[0]):int(idx[-1]) + 1], dtype=np.float32)[:, :, 0, :]
    X = np.asarray(x[int(idx[0]):int(idx[-1]) + 1], dtype=np.float64)[:, :, 0, :]
    T = len(idx)
    MX = (A @ X.reshape(T * 6, -1).T).T.reshape(T, 6, -1).astype(np.float32)
    W = np.ones((T, 65536), np.float32)
    nbad = 0
    for k, d in enumerate(dates[idx].astype(str)):
        for p in G["bad"].get(d, []):
            W[k, p] = 0.0; nbad += 1
    o = dict(m=m, T=T, nbad=nbad, n=(W @ M).sum(0), n_px=W.sum(0), var={}, dom_tas=Y[:, 3].mean(1).tolist(),
             dom_pr=Y[:, 1].mean(1).tolist(), dates=dates[idx].astype(str).tolist())
    hours = dates[idx].astype("datetime64[h]").astype(int) % 24
    day = (dates[idx].astype("datetime64[D]") - dates[idx[0]].astype("datetime64[D]")).astype(int)
    for k, v in enumerate(VARS):
        e, b, t = E[:, k].astype(np.float64), MX[:, k].astype(np.float64), Y[:, k].astype(np.float64)
        de, db = e - t, b - t
        # (T, N) @ (N, R) -> (T, R), summed over the hours of the month -> (R,)
        r = dict(sse_e=(((de ** 2) * W) @ M).sum(0), sse_b=(((db ** 2) * W) @ M).sum(0), sum_e=((de * W) @ M).sum(0),
                 sum_b=((db * W) @ M).sum(0),
                 sse_e_unmasked=float((de ** 2).sum()), sse_b_unmasked=float((db ** 2).sum()),
                 px_sse_e=((de ** 2) * W).sum(0), px_sse_b=((db ** 2) * W).sum(0), px_sum_e=(de * W).sum(0))
        r["neg_e"] = float(((e < 0) * W).sum()); r["neg_t"] = float(((t < 0) * W).sum())
        r["sse_clip"] = float((((np.maximum(e, 0) - t) ** 2) * W).sum())
        lo, hi, nb = HB[v]
        wm = W.ravel() > 0
        r["hist"] = {nm: np.histogram(np.clip(arr.ravel()[wm], lo, hi), bins=nb, range=(lo, hi))[0]
                     for nm, arr in (("target", t), ("emu", e), ("bil", b))}
        # time coherence of the fine-scale part (pairs inside the month)
        for nm, f in (("emu", e - b), ("target", t - b)):
            p0, p1 = f[:-1], f[1:]
            r[f"lag_{nm}"] = dict(S0=(p0 * W[:-1]).sum(0), S1=(p1 * W[1:]).sum(0), S00=(p0 * p0 * W[:-1]).sum(0),
                                  S11=(p1 * p1 * W[1:]).sum(0), S01=(p0 * p1 * W[:-1] * W[1:]).sum(0), n=(W[:-1] * W[1:]).sum(0))
        r["dchg"] = {nm: (((f[1:] - f[:-1]) ** 2) * W[1:] * W[:-1]).sum(0) for nm, f in (("emu", e), ("target", t), ("bil", b))}
        # spectra every 6th hour
        sel = np.arange(0, T, 6)
        r["psd"] = {nm: np.sum([radial_psd(f[i].reshape(256, 256)) for i in sel], 0) for nm, f in (("emu", e), ("target", t), ("bil", b))}
        r["n_psd"] = int(len(sel))
        # sharpness: |grad f| per pixel (unit per km), summed over the same hours as the spectra
        r["grad"] = {nm: np.hypot(*np.gradient(f[sel].reshape(-1, 256, 256), DX_KM, axis=(1, 2))).sum(0).ravel()
                     for nm, f in (("emu", e), ("target", t), ("bil", b))}
        if v == "tas":
            nd = int(day.max()) + 1
            for nm, f in (("emu", e), ("target", t), ("bil", b)):
                dmax = np.stack([f[day == d].max(0) for d in range(nd)]); dmin = np.stack([f[day == d].min(0) for d in range(nd)])
                r[f"dmax_{nm}"], r[f"dmin_{nm}"] = dmax, dmin
                r[f"amax_{nm}"] = f.max(0)
        if v == "pr":
            from scipy.ndimage import uniform_filter, label
            for nm, f in (("emu", e), ("target", t), ("bil", b)):
                wet = (f > WET) * W
                r[f"wet_n_{nm}"] = (wet @ M).sum(0)
                r[f"wet_sum_{nm}"] = ((f * wet) @ M).sum(0)
            Pm = {nm: (f * 3600.0).reshape(T, 256, 256).astype(np.float32) for nm, f in (("emu", e), ("target", t), ("bil", b))}
            fnum = {nm: np.zeros((len(FSS_THR), len(FSS_WIN))) for nm in ("emu", "bil")}
            fden = {nm: np.zeros((len(FSS_THR), len(FSS_WIN))) for nm in ("emu", "bil")}
            base = np.zeros(len(FSS_THR))
            obj = {nm: dict(n=0, area=0, hist=np.zeros(len(OBJ_BINS) - 1)) for nm in Pm}
            for h in range(T):
                for ti, thr in enumerate(FSS_THR):
                    bo = (Pm["target"][h] >= thr).astype(np.float32); base[ti] += bo.mean()
                    bf = {nm: (Pm[nm][h] >= thr).astype(np.float32) for nm in ("emu", "bil")}
                    for wi, n in enumerate(FSS_WIN):
                        po = bo if n == 1 else uniform_filter(bo, n, mode="constant")
                        for nm in ("emu", "bil"):
                            pf = bf[nm] if n == 1 else uniform_filter(bf[nm], n, mode="constant")
                            fnum[nm][ti, wi] += float(((pf - po) ** 2).sum()); fden[nm][ti, wi] += float((pf ** 2).sum() + (po ** 2).sum())
                for nm in Pm:
                    lab, nobj = label(Pm[nm][h] >= OBJ_THR, structure=np.ones((3, 3), int))
                    if nobj:
                        sz = np.bincount(lab.ravel())[1:]
                        obj[nm]["n"] += int(nobj); obj[nm]["area"] += int(sz.sum())
                        obj[nm]["hist"] += np.histogram(sz, bins=OBJ_BINS)[0]
            r["fss_num"], r["fss_den"], r["fss_base"], r["obj"] = fnum, fden, base, obj
        o["var"][v] = r
    o["sec"] = time.time() - t0
    return o

def main():
    from anemoi.datasets import open_dataset
    import zarr
    from scipy.ndimage import binary_dilation
    y = open_dataset(f"{SQ}/eurocities-y-walps256-2018-2022.zarr")
    f = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022.zarr")
    dates = y.dates.astype("datetime64[s]")
    checks = {}
    # ---- CHECK A
    g = np.load(f"{SIDE}/grids.npz")
    dl = float(np.abs(g["fine_lat"].ravel() - y.latitudes).max()); dn = float(np.abs(g["fine_lon"].ravel() - y.longitudes).max())
    checks["A_grid"] = dict(max_dlat=dl, max_dlon=dn, pass_=bool(dl < 1e-4 and dn < 1e-4))
    print("CHECK A grid:", checks["A_grid"], flush=True)
    assert checks["A_grid"]["pass_"]
    # ---- CHECK B
    files = [f"{PD}/pred_2022-{m:02d}.npy" for m in range(1, 13)]
    have = [os.path.exists(p) for p in files]
    iv = np.where(dates >= np.datetime64("2022-01-01T00:00:00"))[0]
    nh = sum(np.load(p, mmap_mode="r").shape[0] for p, h in zip(files, have) if h)
    metas = [json.load(open(p.replace(".npy", ".json"))) for p, h in zip(files, have) if h]
    ck = sorted({mm["checkpoint"] for mm in metas}); ckm = sorted({mm["checkpoint_md5"] for mm in metas})
    checks["B_time"] = dict(n_files=int(sum(have)), n_hours=int(nh), expected=int(len(iv)), checkpoints=ck, checkpoint_md5=ckm,
                            pass_=bool(all(have) and nh == len(iv) and len(ck) == 1))
    print("CHECK B time:", checks["B_time"], flush=True)
    assert checks["B_time"]["pass_"]
    # ---- regions and edge bands
    fv = list(f.variables); F0 = np.asarray(f[int(iv[0])])[:, 0, :]
    st = {v: F0[fv.index(v)] for v in ("sea_fraction", "sfturf", "orog", "land_fraction_nolakes")}
    sea = st["sea_fraction"] >= 50.0; land = ~sea          # f-zarr fractions are in percent (0-100)
    coast = land & binary_dilation(sea.reshape(256, 256), structure=np.ones((9, 9), bool)).ravel()
    edge = np.load(f"{SIDE}/edge_distance_sub_km.npy").ravel()
    regs = {"all": np.ones(65536, bool), "sea": sea, "coast": coast, "city": land & (st["sfturf"] >= 30.0),
            "suburban": land & (st["sfturf"] >= 10.0) & (st["sfturf"] < 30.0), "mountain": land & (st["orog"] >= 1000),
            "rural_lowland": land & (st["orog"] < 500) & (st["sfturf"] < 5.0) & ~coast}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        regs[f"edge_{lo}-{hi if hi < 1e8 else 'inf'}km"] = (edge >= lo) & (edge < hi)
    RN = list(regs); Mreg = np.stack([regs[k] for k in RN], 1).astype(np.float32)
    counts = {k: int(regs[k].sum()) for k in RN}
    np.savez_compressed(f"{EV}/region_masks.npz", edge_km=edge, lat=np.asarray(y.latitudes), lon=np.asarray(y.longitudes),
                        names=np.array(RN), **{f"mask_{k}": regs[k] for k in RN})
    print("region pixel counts:", counts, flush=True)
    assert all(c > 0 for c in counts.values()), "an empty region"
    # ---- bad pixel-hours (D6a-8)
    bj = json.load(open(f"{RD}/docs/bad_values_scan_2018-2022.json"))["results"]
    bad = {}
    for d, p, _ in bj.get("y:huss", {}).get("all", []):
        if d >= "2022-01-01":
            bad.setdefault(d, []).append(int(p))
    print("masked 2022 pixel-hours:", bad, flush=True)
    # ---- parallel over months
    t0 = time.time()
    with Pool(min(a.nwork, 12), initializer=_init, initargs=(Mreg, bad)) as pool:
        parts = sorted(pool.map(work, range(1, 13)), key=lambda o: o["m"])
    print(f"12 months in {time.time() - t0:.0f} s (per month {min(p['sec'] for p in parts):.0f}-{max(p['sec'] for p in parts):.0f} s)", flush=True)
    nbad = sum(p["nbad"] for p in parts)

    def agg(sel, v, key):
        return sum(p["var"][v][key] for p in sel)
    rows_over, rows_season, rows_region, rows_edge = [], [], [], []
    ri = {k: i for i, k in enumerate(RN)}
    for v in VARS:
        for grp, sel in [("year", parts)] + [(s, [p for p in parts if SEASON[p["m"]] == s]) for s in ("DJF", "MAM", "JJA", "SON")]:
            n = sum(p["n"] for p in sel)
            sse_e, sse_b, sm_e, sm_b = (agg(sel, v, k) for k in ("sse_e", "sse_b", "sum_e", "sum_b"))
            for rname in (RN if grp == "year" else ["all"]):
                i = ri[rname]
                row = dict(var=v, unit=UNITS[v], group=grp, region=rname, n=int(n[i]), rmse_emu=float(np.sqrt(sse_e[i] / n[i])),
                           rmse_bil=float(np.sqrt(sse_b[i] / n[i])), bias_emu=float(sm_e[i] / n[i]), bias_bil=float(sm_b[i] / n[i]))
                row["ratio"] = row["rmse_emu"] / row["rmse_bil"]
                if grp == "year" and rname == "all":
                    nall = float(n[i])
                    row["neg_frac_emu"] = agg(sel, v, "neg_e") / nall; row["neg_frac_target"] = agg(sel, v, "neg_t") / nall
                    row["rmse_emu_clip0"] = float(np.sqrt(agg(sel, v, "sse_clip") / nall))
                    row["rmse_emu_unmasked"] = float(np.sqrt(agg(sel, v, "sse_e_unmasked") / (sum(p["T"] for p in sel) * 65536)))
                    row["rmse_bil_unmasked"] = float(np.sqrt(agg(sel, v, "sse_b_unmasked") / (sum(p["T"] for p in sel) * 65536)))
                    rows_over.append(row)
                elif grp != "year":
                    rows_season.append(row)
                elif rname.startswith("edge_"):
                    rows_edge.append(row)
                else:
                    rows_region.append(row)
    # ---- CHECK C
    okc = all(r["ratio"] < 1 for r in rows_over)
    checks["C_beats_bilinear"] = dict(pass_=bool(okc), ratios={r["var"]: round(r["ratio"], 4) for r in rows_over})
    # ---- CHECK D (mlflow)
    import glob
    cand = [os.path.dirname(mm) for mm in glob.glob(f"{RD}/mlflow/*/*/meta.yaml") if f"run_name: {a.tag}\n" in open(mm).read()]
    dd = {}
    if cand:
        mdir = sorted(cand, key=os.path.getmtime)[-1] + "/metrics"
        for r in rows_over:
            pth = f"{mdir}/val_mse_metric/{r['var']}/1"
            if os.path.exists(pth):
                last = float(np.loadtxt(pth, ndmin=2)[-1, 1])
                dd[r["var"]] = dict(val_mse_last=last, eval_mse_unmasked=r["rmse_emu_unmasked"] ** 2,
                                    rel_diff=r["rmse_emu_unmasked"] ** 2 / last - 1)
    checks["D_vs_training_validation"] = dict(note="validation uses 8,752 of 8,759 hours and a final-epoch model; label must be inference-last",
                                              per_var=dd, warn=bool(any(abs(x["rel_diff"]) > 0.05 for x in dd.values())))
    print("CHECK C:", checks["C_beats_bilinear"], "\nCHECK D:", checks["D_vs_training_validation"], flush=True)
    # ---- tails
    rows_tail = []
    for v in VARS:
        lo, hi, nb = HB[v]; centers = lo + (np.arange(nb) + 0.5) * (hi - lo) / nb
        for nm in ("target", "emu", "bil"):
            h = sum(p["var"][v]["hist"][nm] for p in parts); c = np.cumsum(h) / h.sum()
            for q in QS:
                rows_tail.append(dict(var=v, field=nm, q=q, value=float(centers[min(np.searchsorted(c, q), nb - 1)])))
    # ---- extremes
    rows_ext = []
    dm = {nm: np.concatenate([p["var"]["tas"][f"dmax_{nm}"] for p in parts]) for nm in ("emu", "target", "bil")}
    dn_ = {nm: np.concatenate([p["var"]["tas"][f"dmin_{nm}"] for p in parts]) for nm in ("emu", "target", "bil")}
    am = {nm: np.max([p["var"]["tas"][f"amax_{nm}"] for p in parts], 0) for nm in ("emu", "target", "bil")}
    for rname in RN:
        msk = regs[rname]
        for lab, D in (("daily_Tmax", dm), ("daily_Tmin", dn_)):
            for nm in ("emu", "bil"):
                err = (D[nm] - D["target"])[:, msk]
                rows_ext.append(dict(metric=lab, region=rname, field=nm, rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean())))
        for nm in ("emu", "bil"):
            err = (am[nm] - am["target"])[msk]
            rows_ext.append(dict(metric="annual_max_tas", region=rname, field=nm, rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean())))
        i = ri[rname]; ntot = sum(p["n"] for p in parts)[i]
        for nm in ("target", "emu", "bil"):
            wn = sum(p["var"]["pr"][f"wet_n_{nm}"] for p in parts)[i]; ws = sum(p["var"]["pr"][f"wet_sum_{nm}"] for p in parts)[i]
            rows_ext.append(dict(metric="wet_hour_freq", region=rname, field=nm, value=float(wn / ntot)))
            rows_ext.append(dict(metric="wet_hour_mean_mm_h", region=rname, field=nm, value=float(ws / max(wn, 1) * 3600)))
    # ---- coherence
    rows_coh = []
    for v in VARS:
        for nm in ("emu", "target"):
            L = {k: sum(p["var"][v][f"lag_{nm}"][k] for p in parts) for k in ("S0", "S1", "S00", "S11", "S01", "n")}
            n = np.maximum(L["n"], 1)
            cov = L["S01"] / n - (L["S0"] / n) * (L["S1"] / n)
            va = np.maximum(L["S00"] / n - (L["S0"] / n) ** 2, 1e-30); vb = np.maximum(L["S11"] / n - (L["S1"] / n) ** 2, 1e-30)
            rho = cov / np.sqrt(va * vb)
            for rname in RN:
                rows_coh.append(dict(var=v, field=nm, region=rname, metric="lag1h_autocorr_fine_scale", value=float(np.nanmean(rho[regs[rname]]))))
        npair = sum(p["T"] - 1 for p in parts)
        for nm in ("emu", "target", "bil"):
            dc = np.sqrt(sum(p["var"][v]["dchg"][nm] for p in parts) / npair)
            for rname in RN:
                rows_coh.append(dict(var=v, field=nm, region=rname, metric="rms_hourly_change", value=float(dc[regs[rname]].mean())))
    # ---- sharpness (v2)
    wlk = L_KM / np.arange(1, 128)                               # wavelength of rings k = 1..127
    spec = {v: {nm: sum(p["var"][v]["psd"][nm] for p in parts) / sum(p["var"][v]["n_psd"] for p in parts) * SCALE[v] ** 2
                for nm in ("emu", "target", "bil")} for v in VARS}
    spec_season = {s_: {v: {nm: sum(p["var"][v]["psd"][nm] for p in parts if SEASON[p["m"]] == s_) /
                             sum(p["var"][v]["n_psd"] for p in parts if SEASON[p["m"]] == s_) * SCALE[v] ** 2
                         for nm in ("emu", "target")} for v in VARS} for s_ in ("DJF", "JJA")}
    rows_sharp = []
    ngrad = sum(p["var"]["tas"]["n_psd"] for p in parts)
    for v in VARS:
        gr = {nm: sum(p["var"][v]["grad"][nm] for p in parts) / ngrad * SCALE[v] for nm in ("emu", "target", "bil")}
        for nm in ("emu", "bil"):
            ratio = spec[v][nm][1:] / spec[v]["target"][1:]
            badk = np.where(ratio < 0.5)[0]
            effres = float(wlk[-1]) if not len(badk) else (float(wlk[badk[0] - 1]) if badk[0] > 0 else float("inf"))
            row = dict(var=v, field=nm, effective_resolution_km=effres,
                       grad_ratio=float(gr[nm].mean() / gr["target"].mean()),
                       grad_mean=float(gr[nm].mean()), grad_mean_target=float(gr["target"].mean()), grad_unit=f"{DUNIT[v]}/km")
            for lo_, hi_ in BANDS:
                kk = (wlk >= lo_) & (wlk < hi_)
                row[f"var_ratio_{lo_}-{hi_}km"] = float(spec[v][nm][1:][kk].sum() / spec[v]["target"][1:][kk].sum())
            for rname in RN:
                row[f"grad_ratio_{rname}"] = float(gr[nm][regs[rname]].mean() / gr["target"][regs[rname]].mean())
            rows_sharp.append(row)
    nh_tot = sum(p["T"] for p in parts)
    fss = {}
    f0 = sum(p["var"]["pr"]["fss_base"] for p in parts) / nh_tot
    for nm in ("emu", "bil"):
        num = sum(p["var"]["pr"]["fss_num"][nm] for p in parts); den = sum(p["var"]["pr"]["fss_den"][nm] for p in parts)
        fss[nm] = 1 - num / np.maximum(den, 1e-30)
    useful = 0.5 + f0 / 2
    fss_rows = []
    for nm in ("emu", "bil"):
        for ti, thr in enumerate(FSS_THR):
            ok = np.where(fss[nm][ti] >= useful[ti])[0]
            fss_rows.append(dict(field=nm, threshold_mm_h=thr, base_rate=float(f0[ti]), useful_fss=float(useful[ti]),
                                 useful_scale_km=(float(FSS_WIN[ok[0]] * DX_KM) if len(ok) else float("inf")),
                                 **{f"fss_{n * DX_KM:g}km": float(fss[nm][ti, wi]) for wi, n in enumerate(FSS_WIN)}))
    cells = {}
    for nm in ("target", "emu", "bil"):
        n_ = sum(p["var"]["pr"]["obj"][nm]["n"] for p in parts); ar = sum(p["var"]["pr"]["obj"][nm]["area"] for p in parts)
        hs = sum(p["var"]["pr"]["obj"][nm]["hist"] for p in parts)
        cells[nm] = dict(cells_per_hour=n_ / nh_tot, mean_cell_area_km2=ar / max(n_, 1) * DX_KM ** 2,
                         rain_area_fraction=ar / (nh_tot * 65536), size_hist=(hs / max(hs.sum(), 1)).tolist())
    print("sharpness:", [(r["var"], r["field"], round(r["effective_resolution_km"], 1), round(r["grad_ratio"], 3)) for r in rows_sharp], flush=True)
    print("FSS useful scales:", [(r["field"], r["threshold_mm_h"], r["useful_scale_km"]) for r in fss_rows], flush=True)
    print("rain cells:", {k: (round(v_["cells_per_hour"], 1), round(v_["mean_cell_area_km2"], 1)) for k, v_ in cells.items()}, flush=True)
    # ---- write CSVs
    def wcsv(name, rows):
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(f"{EV}/{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for name, rows in (("metrics_overall", rows_over), ("metrics_season", rows_season), ("metrics_region", rows_region),
                       ("metrics_edge", rows_edge), ("tails", rows_tail), ("extremes", rows_ext), ("coherence", rows_coh),
                       ("sharpness", rows_sharp), ("pr_fss", fss_rows)):
        wcsv(name, rows)
    # ---- figures (v2: units on every colour bar / axis, km axes, north up, 3 font sizes, centred diverging scales)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 8, "figure.titlesize": 10, "axes.titlelocation": "left"})
    # north up: flip the rows when row 0 is the SOUTHERN row (imshow origin="upper" draws row 0 at the top).
    # (fixed 2026-11-27: the det_201907 template flipped in the opposite case, so its maps showed the sea at the top)
    flip = g["fine_lat"][0, 0] < g["fine_lat"][-1, 0]
    img = lambda q: (q.reshape(256, 256)[::-1] if flip else q.reshape(256, 256))
    latimg = img(g["fine_lat"].ravel())
    assert latimg[0].mean() > latimg[-1].mean(), "map orientation: top row must be north of the bottom row"
    EXT = [0, L_KM, 0, L_KM]                       # km from the SW corner of walps256
    def mapax(axx, q, cmap, vmin=None, vmax=None, norm=None, cbl="", title="", left=False, bottom=False):
        im = axx.imshow(img(q), cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm, extent=EXT)
        cb = plt.colorbar(im, ax=axx, fraction=0.046, pad=0.02); cb.set_label(cbl)
        axx.set_title(title)
        axx.set_xticks([0, 200, 400, 600]); axx.set_yticks([0, 200, 400, 600])
        if bottom: axx.set_xlabel("x [km]")
        else: axx.set_xticklabels([])
        if left: axx.set_ylabel("y [km]")
        else: axx.set_yticklabels([])
        return im
    NAMES = {"emu": "emulator", "target": "target (ALARO 2.5 km)", "bil": "bilinear M·x"}
    COL = {"emu": "#d55e00", "target": "black", "bil": "#0072b2"}
    npx = sum(p["n_px"] for p in parts)
    SH = ["tas", "pr", "huss", "uas", "psl"]
    fig, ax = plt.subplots(len(SH), 4, figsize=(16, 3.7 * len(SH)))
    for i, v in enumerate(SH):
        sc, u = SCALE[v], DUNIT[v]
        re = np.sqrt(sum(p["var"][v]["px_sse_e"] for p in parts) / npx) * sc
        rb = np.sqrt(sum(p["var"][v]["px_sse_b"] for p in parts) / npx) * sc
        bi = sum(p["var"][v]["px_sum_e"] for p in parts) / npx * sc
        vmax = np.percentile(rb, 99); bm = np.percentile(np.abs(bi), 99)
        last = i == len(SH) - 1
        mapax(ax[i, 0], re, "viridis", 0, vmax, cbl=f"RMSE [{u}]", title=f"{v}: RMSE emulator", left=True, bottom=last)
        mapax(ax[i, 1], rb, "viridis", 0, vmax, cbl=f"RMSE [{u}]", title=f"{v}: RMSE bilinear M·x", bottom=last)
        mapax(ax[i, 2], re / np.maximum(rb, 1e-30), "RdBu_r", norm=TwoSlopeNorm(1.0, 0.0, 2.0), cbl="RMSE ratio [-] (<1 = emulator better)",
              title=f"{v}: RMSE emulator / bilinear", bottom=last)
        mapax(ax[i, 3], bi, "RdBu_r", norm=TwoSlopeNorm(0.0, -bm, bm), cbl=f"bias [{u}]", title=f"{v}: mean bias emulator - target", bottom=last)
    fig.suptitle(f"{a.tag} ({a.label}): per-pixel scores over 2022, {nh} hours ({nbad} corrupt target pixel-hours masked)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{EV}/maps_rmse.png", dpi=80); plt.close(fig)
    # spectra (unit^2 km) and spectral ratio
    SR = {r_["var"] + r_["field"]: r_ for r_ in rows_sharp}
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for axx, v in zip(ax.ravel(), VARS):
        for nm in ("target", "emu", "bil"):
            axx.loglog(wlk, spec[v][nm][1:], c=COL[nm], lw=1.6 if nm != "bil" else 1.0, label=NAMES[nm] + " (2022)")
        for s_, ls in (("JJA", "--"), ("DJF", ":")):
            for nm in ("target", "emu"):
                axx.loglog(wlk, spec_season[s_][v][nm][1:], c=COL[nm], ls=ls, lw=0.8, label=f"{NAMES[nm]} {s_}" if v == "huss" else None)
        axx.invert_xaxis(); axx.set_xlabel("wavelength [km]"); axx.set_ylabel(f"power spectral density [({DUNIT[v]})² km]")
        axx.set_title(f"{v}: variance per scale"); axx.legend(frameon=False)
    fig.suptitle(f"{a.tag}: radial power spectra over 2022 (every 6th hour; Hann window, mean removed)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{EV}/spectra.png", dpi=90); plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True, sharey=True)
    for axx, v in zip(ax.ravel(), VARS):
        for nm in ("emu", "bil"):
            axx.semilogx(wlk, spec[v][nm][1:] / spec[v]["target"][1:], c=COL[nm], lw=1.6, label=NAMES[nm])
            er = SR[v + nm]["effective_resolution_km"]
            if np.isfinite(er):
                axx.axvline(er, c=COL[nm], ls=":", lw=1)
                axx.text(er, 1.33 if nm == "emu" else 1.21, f" {er:.0f} km", color=COL[nm], fontsize=7)
        axx.axhline(1, c="black", lw=0.8); axx.axhline(0.5, c="grey", lw=0.8, ls="--")
        axx.set_ylim(0, 1.45); axx.invert_xaxis()
        axx.set_title(f"{v}: share of the target variance kept per scale")
        if v in ("huss", "tas"): axx.set_ylabel("power ratio to target [-]")
        if v in ("tas", "uas", "vas"): axx.set_xlabel("wavelength [km]")
    ax[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle(f"{a.tag}: spectral ratio (1 = as much fine-scale variance as the target, <1 = smoothed; dotted = effective "
                 f"resolution, where the ratio first drops below 0.5)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{EV}/spectral_ratio.png", dpi=90); plt.close(fig)
    # pr structure: FSS per scale and rain cells
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    wkm = [n * DX_KM for n in FSS_WIN]
    for ti, thr in enumerate(FSS_THR):
        c_ = ["#009e73", "#e69f00", "#cc79a7"][ti]
        ax[0].semilogx(wkm, fss["emu"][ti], "-o", c=c_, ms=4, label=f"emulator, pr >= {thr:g} mm/h")
        ax[0].semilogx(wkm, fss["bil"][ti], "--", c=c_, lw=1, label=f"bilinear, pr >= {thr:g} mm/h")
        ax[0].axhline(useful[ti], c=c_, lw=0.6, ls=":")
    ax[0].set_xlabel("neighbourhood width [km]"); ax[0].set_ylabel("fractions skill score [-] (higher = better)")
    ax[0].set_ylim(0, 1.02); ax[0].set_title("Rain placement skill vs scale (dotted: useful level 0.5 + f0/2)"); ax[0].legend(frameon=False, fontsize=7)
    labs = ["1", "2-4", "5-16", "17-64", "65-256", ">256"]
    xs = np.arange(len(labs))
    for k_, nm in enumerate(("target", "emu", "bil")):
        ax[1].bar(xs + (k_ - 1) * 0.27, np.array(cells[nm]["size_hist"]) * 100, width=0.27, color=COL[nm], label=NAMES[nm])
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labs)
    ax[1].set_xlabel(f"rain-cell size [pixels of 6.25 km²] (pr >= {OBJ_THR:g} mm/h)"); ax[1].set_ylabel("share of cells [%]")
    ax[1].set_title("Rain-cell size distribution, 2022"); ax[1].legend(frameon=False)
    a2b = ax[2].twinx()
    for k_, nm in enumerate(("target", "emu", "bil")):
        ax[2].bar(k_ - 0.2, cells[nm]["cells_per_hour"], width=0.4, color=COL[nm])
        a2b.bar(k_ + 0.2, cells[nm]["mean_cell_area_km2"], width=0.4, color="white", edgecolor=COL[nm], hatch="//")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([NAMES[n] for n in ("target", "emu", "bil")], fontsize=7)
    ax[2].set_ylabel("rain cells per hour [-] (filled bars)"); a2b.set_ylabel("mean cell area [km²] (hatched bars)")
    ax[2].set_title(f"Number and size of rain cells (pr >= {OBJ_THR:g} mm/h)")
    fig.suptitle(f"{a.tag}: precipitation structure over 2022 (base rates f0: " + ", ".join(f"{t_:g} mm/h {100 * f_:.1f}%" for t_, f_ in zip(FSS_THR, f0)) + ")", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{EV}/pr_structure.png", dpi=90); plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.3))
    for k_, (axx, k) in enumerate(zip(ax, ["city", "mountain", "coast", "rural_lowland"])):
        mapax(axx, regs[k].astype(float), "Greys", 0, 1, cbl="in region (1) / not (0)", title=f"{k} ({counts[k]} px)", left=k_ == 0, bottom=True)
    fig.tight_layout(); fig.savefig(f"{EV}/region_masks.png", dpi=80); plt.close(fig)
    # sample hours: hottest (max domain-mean tas) and wettest (max domain-mean pr)
    alld = sum((p["dates"] for p in parts), []); dt_ = np.array(sum((p["dom_tas"] for p in parts), [])); dp_ = np.array(sum((p["dom_pr"] for p in parts), []))
    from anemoi.datasets import open_dataset as od
    xds = od(f"{SQ}/eurocities-{XZ}-walps256-2018-2022.zarr"); A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
    samples = []
    LONG = dict(tas="2 m temperature", pr="precipitation", huss="2 m specific humidity", uas="10 m wind, west-east component")
    for why, k in (("hottest", int(np.argmax(dt_))), ("wettest", int(np.argmax(dp_)))):
        d = alld[k]; m = int(d[5:7]); i0 = int(np.where(dates == np.datetime64(d))[0][0])
        kk = k - sum(p["T"] for p in parts if p["m"] < m)
        E1 = np.load(f"{PD}/pred_2022-{m:02d}.npy", mmap_mode="r")[kk]; Y1 = np.asarray(y[i0])[:, 0, :]; X1 = np.asarray(xds[i0])[:, 0, :]
        MX1 = (A @ X1.T.astype(np.float64)).T
        fig, ax = plt.subplots(4, 4, figsize=(15.5, 14))
        for rI, (v, cm) in enumerate([("tas", "RdYlBu_r"), ("pr", "Blues"), ("huss", "YlGnBu"), ("uas", "PuOr")]):
            j = VARS.index(v); sc, u = SCALE[v], DUNIT[v]; fl = [MX1[j] * sc, E1[j] * sc, Y1[j] * sc]
            if v == "pr":
                vmn, vmx, nrm = 0, max(np.percentile(fl[2], 99.5), 0.5), None
            elif v == "uas":
                mm_ = np.percentile(np.abs(fl[2]), 99); vmn, vmx, nrm = -mm_, mm_, None
            else:
                vmn, vmx, nrm = np.percentile(fl[2], 1), np.percentile(fl[2], 99), None
            last = rI == 3
            for cI, (q, nm) in enumerate(zip(fl, ("bil", "emu", "target"))):
                mapax(ax[rI, cI], q, cm, vmn, vmx, cbl=f"{v} [{u}]", title=f"{NAMES[nm]}: {LONG[v]}", left=cI == 0, bottom=last)
            dd2 = fl[1] - fl[2]; mm = max(np.percentile(np.abs(dd2), 99), 1e-12)
            mapax(ax[rI, 3], dd2, "RdBu_r", norm=TwoSlopeNorm(0.0, -mm, mm), cbl=f"difference [{u}]",
                  title=f"emulator - target ({v}); RMSE {np.sqrt((dd2 ** 2).mean()):.3g} {u}", bottom=last)
        fig.suptitle(f"{a.tag}: {why} hour of 2022 ({d} UTC; domain-mean " + ("tas" if why == "hottest" else "pr") + " maximum)", x=0.01, ha="left")
        fig.tight_layout()
        fn = f"samples_{why}_{d[:13].replace(':', '')}.png"; fig.savefig(f"{EV}/{fn}", dpi=75); plt.close(fig)
        samples.append(dict(why=why, date=d, file=fn))
    # ---- json + summary
    out = dict(tag=a.tag, label=a.label, checkpoint=ck, checkpoint_md5=ckm, n_hours=int(nh), masked_pixel_hours=nbad, region_counts=counts,
               region_thresholds="fractions in percent: sea: sea_fraction>=50; coast: land within 10 km of sea; city: sfturf>=30; "
                                 "suburban: 10<=sfturf<30; mountain: orog>=1000 m; rural_lowland: land, orog<500 m, sfturf<5, not coast",
               checks=checks, overall=rows_over, season=rows_season, region=rows_region, edge=rows_edge, tails=rows_tail,
               extremes=rows_ext, coherence=rows_coh, samples=samples, sharpness=rows_sharp, pr_fss=fss_rows, pr_cells=cells,
               spectra=dict(wavelength_km=wlk.tolist(), unit="display unit^2 km", annual={v: {nm: spec[v][nm][1:].tolist() for nm in spec[v]} for v in VARS}))
    json.dump(out, open(f"{EV}/eval.json", "w"), indent=1, default=float)
    L = [f"# 6a evaluation: {a.tag} ({a.label}), 2022 (8,759 h)", "",
         f"Checkpoint `{ck[0]}` (md5 {ckm[0]}). Masked {nbad} corrupt target pixel-hours (D6a-8).", "",
         f"Checks: A grid {'PASS' if checks['A_grid']['pass_'] else 'FAIL'}, B time {'PASS' if checks['B_time']['pass_'] else 'FAIL'}, "
         f"C beats bilinear for all variables {'PASS' if okc else 'FAIL'}, D vs training validation {'WARN' if checks['D_vs_training_validation']['warn'] else 'ok'}.", "",
         "| var | RMSE emulator | RMSE bilinear | ratio | bias emulator | DJF ratio | JJA ratio | city ratio | mountain ratio |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows_over:
        v = r["var"]
        sr = {x["group"]: x["ratio"] for x in rows_season if x["var"] == v}; rr = {x["region"]: x["ratio"] for x in rows_region if x["var"] == v}
        L.append(f"| {v} [{UNITS[v]}] | {r['rmse_emu']:.4g} | {r['rmse_bil']:.4g} | {r['ratio']:.3f} | {r['bias_emu']:.3g} | {sr['DJF']:.3f} | {sr['JJA']:.3f} | {rr['city']:.3f} | {rr['mountain']:.3f} |")
    prr = [r for r in rows_over if r["var"] == "pr"][0]
    L += ["", f"pr: {100 * prr['neg_frac_emu']:.1f}% of emulator values < 0; RMSE after clipping at 0: {prr['rmse_emu_clip0']:.4g}.",
          "", "## Sharpness (smoothing) vs the target", "",
          "| var | effective resolution emu / bilinear [km] | gradient ratio emu / bilinear | variance kept 5-10 km emu / bil | 10-25 km | 25-50 km |",
          "|---|---|---|---|---|---|"]
    for v in VARS:
        e_, b_ = SR[v + "emu"], SR[v + "bil"]
        L.append(f"| {v} | {e_['effective_resolution_km']:.0f} / {b_['effective_resolution_km']:.0f} | {e_['grad_ratio']:.2f} / {b_['grad_ratio']:.2f} | "
                 f"{e_['var_ratio_5-10km']:.2f} / {b_['var_ratio_5-10km']:.2f} | {e_['var_ratio_10-25km']:.2f} / {b_['var_ratio_10-25km']:.2f} | "
                 f"{e_['var_ratio_25-50km']:.2f} / {b_['var_ratio_25-50km']:.2f} |")
    L += ["", "pr placement (FSS useful scale, emulator / bilinear): " + "; ".join(
              f"{r1['threshold_mm_h']:g} mm/h {r1['useful_scale_km']:g} / {r2['useful_scale_km']:g} km"
              for r1, r2 in zip([r_ for r_ in fss_rows if r_['field'] == 'emu'], [r_ for r_ in fss_rows if r_['field'] == 'bil'])),
          "pr cells >= 1 mm/h (per hour, mean area): " + "; ".join(f"{NAMES[n]} {cells[n]['cells_per_hour']:.1f}, {cells[n]['mean_cell_area_km2']:.0f} km2" for n in ("target", "emu", "bil")),
          "", "Files: metrics_*.csv, tails.csv, extremes.csv, coherence.csv, sharpness.csv, pr_fss.csv, maps_rmse.png, spectra.png, "
          "spectral_ratio.png, pr_structure.png, samples_*.png, region_masks.png, region_masks.npz, eval.json"]
    open(f"{EV}/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print("wrote", EV)

if __name__ == "__main__":
    main()
