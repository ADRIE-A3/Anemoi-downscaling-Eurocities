#!/usr/bin/env python3
"""
01_make_ydf_v3_zarr.py -- build the drift-free target v3: humidity drift-free AND consistent (split done on relative humidity)
Path : /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3/scripts/01_make_ydf_v3_zarr.py
Run  : by scripts/01_make_ydf_v3.sbatch (cpu_milan_rhel9, account 2022_205), python of env anemoi-ds (zarr 2.18, numpy 2.4, scipy 1.17)
Made from driftfree_target_v2/scripts/01_make_ydf_v2_zarr.py (md5 f705caf8); only the humidity step and its diagnostics change.
WHY   v1 (huss shifted directly): consistent large scales, but 2.3 % supersaturated pixel-hours and 3x dry rain. v2 (EUROCITIES RH kept, huss
      recomputed at the shifted state): consistent, but its large-scale humidity departs 0.78 g/kg from EUR-12 (EUROCITIES itself 0.87), i.e.
      humidity does not follow the parent. User decision 2026-12-03: build v3 (humidity should follow the parent like temperature does).
WHAT  tas, psl, uas, vas : y_df = y - LP_100km(y - M.x_parent)   (identical to v1 and v2)
      huss               : the same "large scales from EUR-12, detail from EUROCITIES" split, but on RELATIVE humidity, capped to [0, 1]:
                           RH_y  = huss_y / q_sat(tas_y, p_s(psl_y, tas_y))                       (EUROCITIES, 2.5 km)
                           RH_x  = (M.huss_x) / q_sat(M.tas_x, p_s(M.psl_x, M.tas_x))             (EUR-12 bilinear on the 2.5 km grid)
                           RH_df = clip(RH_y - LP_100km(RH_y - RH_x), 0, 1)
                           huss_df = RH_df * q_sat(tas_df, p_s(psl_df, tas_df))
                           p_s = psl * exp(-g orog / (Rd tas)) with the fine orography (g 9.80665, Rd 287.04), q_sat Bolton (1980) over water
                           (the formulas of the consistency checks, LUMI scripts 27/29). Approximation: RH_x uses the bilinear EUR-12 tas
                           (valid at EUR-12's smoother orography) with the fine orography; only its >100 km part is used.
      pr                 : unchanged (bit-identical).
      Low-pass LP_L: copied verbatim from LUMI scripts/14_evaluate_6b.py (via v2).
CHECKS check 1 for tas, psl, uas, vas (< 1e-6); pr bit-identical; finite; huss >= 0; RH of the output <= 1 + 1e-5 (max reported), RH > 1.02 = 0;
       dry rain (pr >= 1 mm/h with RH < 0.7) of output vs y; fractions capped at 1 and at 0; large-scale residuals vs EUR-12 on the fully passed
       modes for huss (y, v1, v2, v3) and for RH (y, v3): v3 should be close to 0 for both (not exactly: capping and the nonlinear q_sat).
OUTPUT data/zarr/eurocities-y-dfv3-walps256-2018-2022-tebfix.zarr (layout and statistics as v2), reports/01_make_ydf_v3_report.json.
--test: only the first 3 blocks, output to data/zarr_test/ and reports/01_test_report.json.
v1 2026-12-03
"""
import argparse, json, os, sys, time, uuid
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp, zarr

T_DIR = "/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3"
DG = "/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/dataset_generation"
YZ = f"{DG}/data/zarr/eurocities-y-walps256-2018-2022-tebfix.zarr"
XZ = f"{DG}/data/zarr/eurocities-x-parent-walps256-2018-2022-tebfix.zarr"
FZ = f"{DG}/data/zarr/eurocities-f-walps256-2018-2022-tebfix.zarr"
SIDE = f"{DG}/data/side/sub_walps256"
OUTD = f"{T_DIR}/data/zarr"; ZN = "eurocities-y-dfv3-walps256-2018-2022-tebfix.zarr"
L_KM, DX_KM = 100.0, 2.5
G0, RD_AIR = 9.80665, 287.04

# ---- copied verbatim from LUMI dif_pmf-imf_2018-2022/scripts/14_evaluate_6b.py (v3; these functions are unchanged since md5 3a63e59b, file md5 112f3d70 after the 2026-12-02 path rewrite) ----
_KD = np.hypot(*np.indices((256, 256))).astype(np.float64)       # DCT index |k|; wavelength = 2 * 256 * 2.5 km / |k|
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
# ---- end of the verbatim copy ----

def ps_of(T, psl, orog):
    return psl * np.exp(-G0 * orog / (RD_AIR * T))
def qsat(T, ps):
    es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    return 0.622 * es / (ps - 0.378 * es)

G = {}
def work(blk):
    t0, t1 = blk
    y = zarr.open_group(YZ, mode="r"); x = zarr.open_group(XZ, mode="r"); out = zarr.open_group(f"{G['OUTD']}/{ZN}", mode="r+")
    V = list(y.attrs["variables"]); iv = {v: V.index(v) for v in V}
    A, orog = G["A"], G["orog"]; T = lp_transfer(L_KM); Tf = lp_transfer(L_KM, full_only=True)
    Y = np.asarray(y["data"][t0:t1, :, 0, :]); X = np.asarray(x["data"][t0:t1, :, 0, :]).astype(np.float64)
    n = t1 - t0
    B = (A @ X.transpose(2, 0, 1).reshape(X.shape[2], -1)).reshape(-1, n, len(V)).transpose(1, 2, 0)     # (n, 6, 65536) = M.x
    O = Y.copy(); chk = []
    for v in ("tas", "psl", "uas", "vas"):                                     # identical to v1
        r = Y[:, iv[v]].astype(np.float64) - B[:, iv[v]]
        rls = lowpass(r, T)
        O[:, iv[v]] = (Y[:, iv[v]] - rls).astype(np.float32)
        for k in range(0, n, 97):
            num = np.sqrt((lowpass(r[k:k + 1] - rls[k:k + 1], Tf) ** 2).mean()); den = np.sqrt((lowpass(r[k:k + 1], Tf) ** 2).mean())
            chk.append(float(num / max(den, 1e-30)))
    Ty = Y[:, iv["tas"]].astype(np.float64); Py = ps_of(Ty, Y[:, iv["psl"]].astype(np.float64), orog)
    qy = Y[:, iv["huss"]].astype(np.float64)
    rh_raw = qy / qsat(Ty, Py)
    RHy = np.clip(rh_raw, 0.0, 1.0)
    Tx = B[:, iv["tas"]]; Px = ps_of(Tx, B[:, iv["psl"]], orog)
    RHx = np.clip(B[:, iv["huss"]] / qsat(Tx, Px), 0.0, 1.0)                  # EUR-12 RH on the fine grid (bilinear fields)
    rls_rh = lowpass(RHy - RHx, T)
    RHd_raw = RHy - rls_rh
    RHd = np.clip(RHd_raw, 0.0, 1.0)
    Td = O[:, iv["tas"]].astype(np.float64); Pd = ps_of(Td, O[:, iv["psl"]].astype(np.float64), orog)
    O[:, iv["huss"]] = (RHd * qsat(Td, Pd)).astype(np.float32)
    # diagnostics
    q_out = O[:, iv["huss"]].astype(np.float64)
    rh_out = q_out / qsat(Td, Pd)
    rain = Y[:, iv["pr"]].astype(np.float64) * 3600.0 >= 1.0
    rq = qy - B[:, iv["huss"]]; q_v1 = qy - lowpass(rq, T)                     # v1 huss (without the 6-pixel mask), for comparison
    q_v2 = RHy * qsat(Td, Pd)                                                  # v2 huss, for comparison
    lsr = dict(y=[], v1=[], v2=[], v3=[], rh_y=[], rh_v3=[])
    for k in range(0, n, 97):
        for key, q in (("y", qy[k:k + 1]), ("v1", q_v1[k:k + 1]), ("v2", q_v2[k:k + 1]), ("v3", q_out[k:k + 1])):
            lsr[key].append(float(np.sqrt((lowpass(q - B[k:k + 1, iv["huss"]], Tf) ** 2).mean())))
        for key, rr in (("rh_y", RHy[k:k + 1]), ("rh_v3", rh_out[k:k + 1])):
            lsr[key].append(float(np.sqrt((lowpass(rr - RHx[k:k + 1], Tf) ** 2).mean())))
    assert np.isfinite(O).all(), f"non-finite y_df in {t0}..{t1}"
    out["data"][t0:t1, :, 0, :] = O
    st = G["stat_mask"][t0:t1]; Os = O[st].astype(np.float64)
    return dict(s=Os.sum((0, 2)), q=(Os ** 2).sum((0, 2)), mn=Os.min((0, 2)) if len(Os) else np.full(len(V), np.inf),
                mx=Os.max((0, 2)) if len(Os) else np.full(len(V), -np.inf), n=int(Os.shape[0] * Os.shape[2]),
                pr_same=bool(np.array_equal(O[:, iv["pr"]], Y[:, iv["pr"]])), chk=chk, nh=n, npx=int(rh_out.size),
                rms_removed=((Y.astype(np.float64) - O) ** 2).mean((0, 2)), rh_out_max=float(rh_out.max()),
                n_rh_out_gt_1p02=int((rh_out > 1.02).sum()), n_rh_raw_gt_1=int((rh_raw > 1.0).sum()), n_rh_raw_lt_0=int((rh_raw < 0).sum()),
                n_huss_neg=int((q_out < 0).sum()), n_rain=int(rain.sum()), n_dry_rain_y=int((rain & (np.clip(rh_raw, 0, None) < 0.7)).sum()),
                n_dry_rain_out=int((rain & (rh_out < 0.7)).sum()), sq_v2_v1=float(((q_out - q_v1) ** 2).sum()), lsr=lsr,
                n_cap1=int((RHd_raw > 1.0).sum()), n_cap0=int((RHd_raw < 0.0).sum()), sq_v3_v2=float(((q_out - q_v2) ** 2).sum()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--block", type=int, default=48)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(); t_start = time.time()
    global OUTD
    if a.test: OUTD = f"{T_DIR}/data/zarr_test"
    os.makedirs(OUTD, exist_ok=True); os.makedirs(f"{T_DIR}/reports", exist_ok=True)
    y = zarr.open_group(YZ, mode="r"); x = zarr.open_group(XZ, mode="r"); f = zarr.open_group(FZ, mode="r")
    assert np.array_equal(y["dates"][:], x["dates"][:]) and np.array_equal(y["dates"][:], f["dates"][:]), "y, x, f dates differ"
    assert list(y.attrs["variables"]) == ["huss", "pr", "psl", "tas", "uas", "vas"], y.attrs["variables"]
    dst = f"{OUTD}/{ZN}"
    if os.path.exists(dst): sys.exit(f"{dst} exists; move it away first")
    out = zarr.open_group(dst, mode="w"); out.attrs.update(y.attrs.asdict())
    for k in y.array_keys():
        if k != "data": zarr.copy(y[k], out, name=k)
    d = y["data"]
    out.create_dataset("data", shape=d.shape, chunks=d.chunks, dtype=d.dtype, compressor=d.compressor, fill_value=d.fill_value, order=d.order)
    out["data"].attrs.update(d.attrs.asdict())
    dates = y["dates"][:].astype("datetime64[s]")
    s0, s1 = np.datetime64(y.attrs["statistics_start_date"]), np.datetime64(y.attrs["statistics_end_date"])
    G["stat_mask"] = (dates >= s0) & (dates <= s1)
    G["A"] = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
    G["orog"] = np.asarray(f["data"][0, list(f.attrs["variables"]).index("orog"), 0, :]).astype(np.float64)
    print(f"[01] {len(dates)} dates, statistics hours {int(G['stat_mask'].sum())}, orog {G['orog'].min():.0f}..{G['orog'].max():.0f} m, "
          f"{a.workers} workers, block {a.block}", flush=True)
    blocks = [(t, min(len(dates), t + a.block)) for t in range(0, len(dates), a.block)]
    if a.test: blocks = blocks[:3]
    V = list(y.attrs["variables"]); S = np.zeros(len(V)); Q = np.zeros(len(V)); MN = np.full(len(V), np.inf); MX = np.full(len(V), -np.inf)
    acc = dict(N=0, prsame=True, chk=[], rr=np.zeros(len(V)), nh=0, npx=0, rhmax=0.0, gt102=0, rawgt1=0, rawlt0=0, qneg=0, rain=0, dry_y=0,
               dry_out=0, sq=0.0, sq32=0.0, cap1=0, cap0=0, lsr=dict(y=[], v1=[], v2=[], v3=[], rh_y=[], rh_v3=[]))
    G["OUTD"] = OUTD
    with Pool(a.workers) as pool:
        for i, p in enumerate(pool.imap_unordered(work, blocks)):
            S += p["s"]; Q += p["q"]; MN = np.minimum(MN, p["mn"]); MX = np.maximum(MX, p["mx"]); acc["N"] += p["n"]
            acc["prsame"] &= p["pr_same"]; acc["chk"] += p["chk"]; acc["rr"] += p["rms_removed"] * p["nh"]; acc["nh"] += p["nh"]
            acc["npx"] += p["npx"]; acc["rhmax"] = max(acc["rhmax"], p["rh_out_max"]); acc["gt102"] += p["n_rh_out_gt_1p02"]
            acc["rawgt1"] += p["n_rh_raw_gt_1"]; acc["rawlt0"] += p["n_rh_raw_lt_0"]; acc["qneg"] += p["n_huss_neg"]; acc["rain"] += p["n_rain"]
            acc["dry_y"] += p["n_dry_rain_y"]; acc["dry_out"] += p["n_dry_rain_out"]; acc["sq"] += p["sq_v2_v1"]; acc["sq32"] += p["sq_v3_v2"]; acc["cap1"] += p["n_cap1"]; acc["cap0"] += p["n_cap0"]
            for k in acc["lsr"]: acc["lsr"][k] += p["lsr"][k]
            if i % 50 == 0: print(f"[01] {i + 1}/{len(blocks)} blocks ({time.time() - t_start:.0f} s)", flush=True)
    mean = S / acc["N"]; std = np.sqrt(np.maximum(Q / acc["N"] - mean ** 2, 0))
    old = {k: np.asarray(y[k][:]) for k in ("mean", "stdev", "minimum", "maximum")}
    out["mean"][:] = mean; out["stdev"][:] = std; out["minimum"][:] = MN; out["maximum"][:] = MX
    out.attrs["ydf"] = dict(script=f"{T_DIR}/scripts/01_make_ydf_v3_zarr.py", version=3,
                            definition="tas, psl, uas, vas: y - LP_L(y - M.x_parent) (as v1); huss: clip(RH_y - LP_L(RH_y - RH_x), 0, 1) * q_sat(tas_df, p_s(psl_df)); pr unchanged",
                            L_km=L_KM, pr="unchanged", y=YZ, x=XZ, f=FZ, interp=f"{SIDE}/interp_x_to_y.npz")
    out.attrs["uuid"] = str(uuid.uuid4())
    out.attrs["description"] = ("DRIFT-FREE EUROCITIES target v3 (EUR-12 scales above 100 km + EUROCITIES detail below for tas/psl/uas/vas and for relative "
                                "humidity, capped at saturation), walps256, TEB-2m-corrected; " + str(y.attrs.get("description", "")))
    ok = bool(acc["prsame"] and max(acc["chk"]) < 1e-6 and acc["rhmax"] <= 1.0 + 1e-5 and acc["gt102"] == 0 and acc["qneg"] == 0)
    rep = dict(ok=ok, pr_bit_identical=bool(acc["prsame"]), check1_max=float(max(acc["chk"])), check1_n=len(acc["chk"]),
               rh_output_max=acc["rhmax"], frac_rh_output_gt_1p02=acc["gt102"] / acc["npx"], frac_huss_negative=acc["qneg"] / acc["npx"],
               frac_rh_y_gt_1_clipped=acc["rawgt1"] / acc["npx"], frac_rh_y_lt_0_clipped=acc["rawlt0"] / acc["npx"],
               rain_pixel_hours=acc["rain"], frac_dry_rain_y=acc["dry_y"] / max(acc["rain"], 1), frac_dry_rain_v2=acc["dry_out"] / max(acc["rain"], 1),
               rms_huss_v3_minus_v1=float(np.sqrt(acc["sq"] / acc["npx"])), rms_huss_v3_minus_v2=float(np.sqrt(acc["sq32"] / acc["npx"])),
               frac_rh_capped_at_1=acc["cap1"] / acc["npx"], frac_rh_capped_at_0=acc["cap0"] / acc["npx"],
               largescale_residual_rms_vs_eur12=dict({k: float(np.sqrt(np.mean(np.square(v)))) for k, v in acc["lsr"].items()}, n_hours=len(acc["lsr"]["y"]),
                    note="huss in kg/kg (y, v1, v2, v3), RH as fraction (rh_y, rh_v3); fully passed modes (>= 125 km)"),
               rms_removed={v: float(np.sqrt(acc["rr"][i] / acc["nh"])) for i, v in enumerate(V)},
               statistics={v: dict(mean=[float(old["mean"][i]), float(mean[i])], stdev=[float(old["stdev"][i]), float(std[i])],
                                   minimum=[float(old["minimum"][i]), float(MN[i])], maximum=[float(old["maximum"][i]), float(MX[i])]) for i, v in enumerate(V)},
               wall_s=round(time.time() - t_start, 1))
    json.dump(rep, open(f"{T_DIR}/reports/" + ("01_test_report.json" if a.test else "01_make_ydf_v3_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
