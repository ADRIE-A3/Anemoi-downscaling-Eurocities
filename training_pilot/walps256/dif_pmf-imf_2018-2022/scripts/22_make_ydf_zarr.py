#!/usr/bin/env python3
"""
22_make_ydf_zarr.py -- build the DRIFT-FREE training target y_df for the imf fine-tune (report_6b_baseline.md 10.2 fix 2)
==========================================================================================================================
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/22_make_ydf_zarr.py
Run  : sbatch slurm/make_ydf_zarr.sbatch   (CPU node, the TEB-fixed image staged in RAM and mounted at /walps256_sqsh)
WHAT  y_df = y - LP_L(y - M.x_parent) for huss, psl, tas, uas, vas, every hour 2018-01-01T01 .. 2022-12-31T22:
      the EUR-12 input's scales above L plus EUROCITIES' detail below L. Same low-pass as 14_evaluate_6b.py v2 (imported from it:
      lp_transfer / lowpass, 2-D DCT-II on the 256 x 256 domain, transfer 1 above 1.25 L, 0 below 0.8 L, cos^2 taper; L = 100 km).
      y  = eurocities-y-walps256-2018-2022-tebfix.zarr (TEB-2m-corrected EUROCITIES, user decision for the next round),
      x  = eurocities-x-parent-walps256-2018-2022-tebfix.zarr (EUR-12), M = sub_walps256/interp_x_to_y.npz (bilinear).
      pr is NOT changed (copied bit-identical). Reason: an additive large-scale correction of rain gives negative values and
      smooth drizzle, a multiplicative one keeps intermittency but cannot move rain to where EUR-12 has it; rain drift is mostly
      placement. Alternatives (additive with clipping, multiplicative ratio of low-passed totals) are left for later.
      The corrupt y huss pixel-hours of the 6a scan (D6a-8) get residual 0 before filtering (as in 14 v2), so they do not
      spread; their own y_df value is y - r_LS as everywhere.
OUTPUT /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/build_ydf/eurocities-y-df-walps256-2018-2022-tebfix.zarr
      = a copy of the y-tebfix zarr layout (same dates, latitudes, longitudes, chunks one date each, lz4 blosc, attributes) with
      data replaced and the statistics arrays (mean, stdev, minimum, maximum over the statistics period 2018-01-01T01 ..
      2021-12-31T23, as anemoi) recomputed; attrs 'ydf' document the construction. Then packed by the sbatch into
      datasets/walps256/2018-2022_tebfix_y_driftfree/walps256_y_df_2018-2022-tebfix.sqsh (+ .md5, manifest) for the mount /dfy_sqsh.
CHECKS (written to datasets/walps256/build_ydf/22_make_ydf_report.json; exit 1 on failure): check 1 of 14 v2 on every 97th hour
      (low-passed y_df - M.x on the fully passed modes / same for y < 1e-6); pr bit-identical on every hour; all values finite;
      dates/lat/lon identical to y. v1 2026-12-01.
"""
import argparse, importlib.util, json, os, sys, time
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp, zarr

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
RD6A = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_pmf-imf_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/side"
OUTD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/build_ydf"
YZ, XZ = "/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr", "/walps256_sqsh/eurocities-x-parent-walps256-2018-2022-tebfix.zarr"
ZN = "eurocities-y-df-walps256-2018-2022-tebfix.zarr"
_s = importlib.util.spec_from_file_location("e14", f"{RD}/scripts/14_evaluate_6b.py"); e14 = importlib.util.module_from_spec(_s); _s.loader.exec_module(e14)
L_KM = 100.0
G = {}

def work(blk):
    t0, t1 = blk
    y = zarr.open_group(YZ, mode="r"); x = zarr.open_group(XZ, mode="r"); out = zarr.open_group(f"{OUTD}/{ZN}", mode="r+")
    V = list(y.attrs["variables"]); A = G["A"]; T = e14.lp_transfer(L_KM); Tf = e14.lp_transfer(L_KM, full_only=True)
    Y = np.asarray(y["data"][t0:t1, :, 0, :]); X = np.asarray(x["data"][t0:t1, :, 0, :]).astype(np.float64)
    n = t1 - t0
    B = (A @ X.transpose(2, 0, 1).reshape(X.shape[2], -1)).reshape(-1, n, len(V)).transpose(1, 2, 0)     # (n, 6, 65536)
    W = np.ones((n, Y.shape[2]), bool)
    for k in range(n):
        for p in G["bad"].get(int(t0 + k), []): W[k, p] = False
    O = Y.copy(); chk = []
    for iv, v in enumerate(V):
        if v == "pr": continue
        r = (Y[:, iv].astype(np.float64) - B[:, iv]) * W
        rls = e14.lowpass(r, T)
        O[:, iv] = (Y[:, iv] - rls).astype(np.float32)
        for k in range(0, n, 97):
            num = np.sqrt((e14.lowpass(r[k:k + 1] - rls[k:k + 1], Tf) ** 2).mean()); den = np.sqrt((e14.lowpass(r[k:k + 1], Tf) ** 2).mean())
            chk.append(float(num / max(den, 1e-30)))
    assert np.isfinite(O).all(), f"non-finite y_df in {t0}..{t1}"
    out["data"][t0:t1, :, 0, :] = O
    st = G["stat_mask"][t0:t1]
    Os = O[st].astype(np.float64)
    part = dict(s=Os.sum((0, 2)), q=(Os ** 2).sum((0, 2)), mn=Os.min((0, 2)) if len(Os) else np.full(len(V), np.inf),
                mx=Os.max((0, 2)) if len(Os) else np.full(len(V), -np.inf), n=int(Os.shape[0] * Os.shape[2]),
                pr_same=bool(np.array_equal(O[:, V.index("pr")], Y[:, V.index("pr")])), chk=chk,
                rms_removed=((Y.astype(np.float64) - O) ** 2).mean((0, 2)), nh=n)
    return part

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--block", type=int, default=96)
    a = ap.parse_args(); t_start = time.time()
    os.makedirs(OUTD, exist_ok=True)
    y = zarr.open_group(YZ, mode="r"); x = zarr.open_group(XZ, mode="r")
    assert np.array_equal(y["dates"][:], x["dates"][:]), "y and x dates differ"
    dst = f"{OUTD}/{ZN}"
    if os.path.exists(dst): sys.exit(f"{dst} exists; move it away first")
    out = zarr.open_group(dst, mode="w")
    out.attrs.update(y.attrs.asdict())
    for k in y.array_keys():
        if k == "data": continue
        zarr.copy(y[k], out, name=k)
    d = y["data"]
    out.create_dataset("data", shape=d.shape, chunks=d.chunks, dtype=d.dtype, compressor=d.compressor, fill_value=d.fill_value, order=d.order)
    out["data"].attrs.update(d.attrs.asdict())
    dates = y["dates"][:].astype("datetime64[s]")
    s0, s1 = np.datetime64(y.attrs["statistics_start_date"]), np.datetime64(y.attrs["statistics_end_date"])
    G["stat_mask"] = (dates >= s0) & (dates <= s1)
    G["A"] = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr()
    bj = json.load(open(f"{RD6A}/docs/bad_values_scan_2018-2022.json"))["results"]
    dl = {str(dd)[:19]: i for i, dd in enumerate(dates)}; bad = {}
    for dd, p, _ in bj.get("y:huss", {}).get("all", []):
        key = str(np.datetime64(dd, "s"))[:19]
        if key in dl: bad.setdefault(dl[key], []).append(int(p))
    G["bad"] = bad
    print(f"[22] {len(dates)} dates, statistics hours {int(G['stat_mask'].sum())}, masked pixel-hours {sum(len(v) for v in bad.values())}, "
          f"{a.workers} workers, block {a.block}", flush=True)
    blocks = [(t, min(len(dates), t + a.block)) for t in range(0, len(dates), a.block)]
    V = list(y.attrs["variables"]); S = np.zeros(len(V)); Q = np.zeros(len(V)); MN = np.full(len(V), np.inf); MX = np.full(len(V), -np.inf)
    N = 0; prsame = True; chk = []; rr = np.zeros(len(V)); nh = 0
    with Pool(a.workers) as pool:
        for i, p in enumerate(pool.imap_unordered(work, blocks)):
            S += p["s"]; Q += p["q"]; MN = np.minimum(MN, p["mn"]); MX = np.maximum(MX, p["mx"]); N += p["n"]
            prsame &= p["pr_same"]; chk += p["chk"]; rr += p["rms_removed"] * p["nh"]; nh += p["nh"]
            if i % 50 == 0: print(f"[22] {i + 1}/{len(blocks)} blocks ({time.time() - t_start:.0f} s)", flush=True)
    mean = S / N; std = np.sqrt(np.maximum(Q / N - mean ** 2, 0))
    old = {k: np.asarray(y[k][:]) for k in ("mean", "stdev", "minimum", "maximum")}
    out["mean"][:] = mean; out["stdev"][:] = std; out["minimum"][:] = MN; out["maximum"][:] = MX
    out.attrs["ydf"] = dict(script=f"{RD}/scripts/22_make_ydf_zarr.py", version=1, definition="y_df = y - LP_L(y - M.x_parent), DCT low-pass as 14_evaluate_6b.py v2",
                            L_km=L_KM, variables_changed=[v for v in V if v != "pr"], pr="unchanged", y=YZ, x=XZ, interp=f"{SIDE}/interp_x_to_y.npz")
    import uuid; out.attrs["uuid"] = str(uuid.uuid4())
    out.attrs["description"] = "DRIFT-FREE EUROCITIES target (EUR-12 scales above 100 km + EUROCITIES detail below), walps256, TEB-2m-corrected; " + str(y.attrs.get("description", ""))
    rep = dict(ok=bool(prsame and max(chk) < 1e-6), pr_bit_identical=bool(prsame), check1_max=float(max(chk)), check1_n=len(chk),
               rms_removed={v: float(np.sqrt(rr[i] / nh)) for i, v in enumerate(V)},
               statistics={v: dict(mean=[float(old["mean"][i]), float(mean[i])], stdev=[float(old["stdev"][i]), float(std[i])],
                                   minimum=[float(old["minimum"][i]), float(MN[i])], maximum=[float(old["maximum"][i]), float(MX[i])]) for i, v in enumerate(V)},
               wall_s=round(time.time() - t_start, 1))
    json.dump(rep, open(f"{OUTD}/22_make_ydf_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    sys.exit(0 if rep["ok"] else 1)

if __name__ == "__main__":
    main()
