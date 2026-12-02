#!/usr/bin/env python3
"""
19_xperf_on_parent_6b.py (v3, naming pmf/imf/det/dif/memb, dif_pmf_on_parent) -- test: what happens when the x_perfect-trained diffusion model (6b-1) gets the real EUR-12 input?

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/19_xperf_on_parent_6b.py
Run  : login node, ~1 min (reads only results.npz):  bash ../../../env/containers/run.sh python scripts/19_xperf_on_parent_6b.py
Why  : option A of the drift design choice (members share the input's large scale) comes for free with an x_perfect-trained
       model, but on real EUR-12 input that model sees fields from another model run (report 6b baseline, section 9).
Runs compared (all scored against EUROCITIES on exactly the same hours, with the same noise seeds per hour and member):
   diff6b_x_parent           6b-2: trained on EUR-12 (x_parent), epoch 20
   diff6b_xperf_on_x_parent  6b-1 (trained on x_perfect, epoch 20) applied to EUR-12 input  <- the test (D6b-15)
   diff6b_x_perfect          6b-1 on its own input (coarsened EUROCITIES): the ideal reference, not reachable in practice
   6a x_parent and bilinear  inside the x_parent results (same deterministic model and hours for both x_parent runs)
INPUTS eval/baseline_6b/<run>/{even,jja20}/results.npz (14_evaluate_6b.py); region masks of the 6a evaluation
       even = even months 2022, 252 h, 4 members, 40 steps;  jja20 = JJA block 23 Jul - 5 Aug 2022, every hour, 5 members, 20 steps
OUTPUT eval/baseline_6b/xperf_on_parent/{summary.json, metrics.csv, table.md}
       v2 (2026-12-01): adds the bilinear EUR-12 values (what the bare input carries) for Tmax/Tmin, tropical nights and UHI,
       spectral band ratios (5-10 km, 100-600 km), and a night-UHI panel to F19
       eval/baseline_6b/figures/F19_xperf_on_parent.png (+ _preview.jpg)
"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
EB = f"{RD}/eval/baseline_6b"; FD = f"{EB}/figures"; OD = f"{EB}/xperf_on_parent"; os.makedirs(OD, exist_ok=True)
MASKS = f"{RD}/../det_pmf-imf_2018-2022/eval/det6a_x_perfect/inference-last/region_masks.npz"
RUNS = {"diff6b_x_parent": dict(lab="dif_imf memb", c="tab:orange"),
        "diff6b_xperf_on_x_parent": dict(lab="dif_pmf_on_parent memb (test)", c="tab:purple"),
        "diff6b_x_perfect": dict(lab="dif_pmf memb (own input, ideal)", c="tab:blue")}
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
ROWS = []
def g(z, v, k): return z[f"{v}__{k}"]
def rows(run, s, v, reg, m, val): ROWS.append(dict(run=run, set=s, var=v, region=reg, metric=m, value=float(val)))
def scores(z, v, ri=0):
    M = int(z["members"]); s_ = lambda k: g(z, v, f"hr_{k}")[:, ri].sum(); n = s_("n")
    return dict(crps=s_("crps") / n, mae_det=s_("mae_det") / n, mae_bil=s_("mae_bil") / n, rmse_mean=np.sqrt(s_("se_mean") / n),
                rmse_det=np.sqrt(s_("se_det") / n), ss=np.sqrt((M + 1) / M) * np.sqrt(s_("var_u") / n) / np.sqrt(s_("se_mean") / n),
                bias_mem=s_("bias_mem") / n, bias_det=s_("bias_det") / n)
Z = {s: {r: np.load(f"{EB}/{r}/{s}/results.npz", allow_pickle=True) for r in RUNS if os.path.exists(f"{EB}/{r}/{s}/results.npz")} for s in ("even", "jja20")}
for s in Z:
    print(s, "runs:", list(Z[s]))
masks = np.load(MASKS)

# ---- even months: skill, calibration, bias, 6a and bilinear
for r, z in Z["even"].items():
    for v in VARS:
        sc = scores(z, v)
        for k, val in sc.items(): rows(r, "even", v, "all", k, val)
        rows(r, "even", v, "all", "crps_over_mae6a", sc["crps"] / sc["mae_det"])
        wl = 640.0 / np.arange(1, 128); tgt = g(z, v, "psd_target")[1:]
        for lo_, hi_ in ((5, 10), (100, 640)):
            sel = (wl >= lo_) & (wl < hi_)
            for k in ("mem", "det", "bil"):
                rows(r, "even", v, "all", f"variance_ratio_{lo_}-{hi_}km_{k}", g(z, v, f"psd_{k}")[1:][sel].sum() / tgt[sel].sum())
# ---- JJA block: time coherence, daily extremes, tropical nights, daily pr, spells, UHI
CITIES = ["milan", "lyon", "turin", "marseille"]
for r, z in Z["jja20"].items():
    for v in VARS:
        rows(r, "jja20", v, "all", "rms_hourly_change_over_target_mem", np.mean(g(z, v, "dchg_mem")) / np.mean(g(z, v, "dchg_target")))
        rows(r, "jja20", v, "all", "rms_hourly_change_over_target_det", np.mean(g(z, v, "dchg_det")) / np.mean(g(z, v, "dchg_target")))
        sc = scores(z, v); rows(r, "jja20", v, "all", "crps_over_mae6a", sc["crps"] / sc["mae_det"]); rows(r, "jja20", v, "all", "ss", sc["ss"])
    for nm in ("dmax", "dmin"):
        tg = g(z, "tas", f"{nm}_target")
        rows(r, "jja20", "tas", "all", f"{nm}_bias_K_mem", (g(z, "tas", f"{nm}_mem") - tg[:, None]).mean())
        rows(r, "jja20", "tas", "all", f"{nm}_bias_K_det", (g(z, "tas", f"{nm}_det") - tg).mean())
        rows(r, "jja20", "tas", "all", f"{nm}_bias_K_bil", (g(z, "tas", f"{nm}_bil") - tg).mean())
    for c in ("city", "rural_lowland", "mountain"):
        msk = masks[f"mask_{c}"]
        for k in ("target", "det", "mem", "bil"):
            rows(r, "jja20", "tas", c, f"tropical_nights_{k}", np.greater(g(z, "tas", f"dmin_{k}")[..., msk], 293.15).sum(0).mean())
    tg = g(z, "pr", "dsum_target").ravel()
    for k in ("target", "det", "mem"):
        rows(r, "jja20", "pr", "all", f"daily_total_q0.999_{k}", np.quantile(g(z, "pr", f"dsum_{k}").ravel(), 0.999))
        ns = g(z, "pr", f"spell_n_{k}"); nw = g(z, "pr", f"spell_wethours_{k}")
        rows(r, "jja20", "pr", "all", f"mean_wet_spell_hours_{k}", nw.sum() / max(ns.sum(), 1))
    regs = list(map(str, z["regions"])); n = g(z, "tas", "hr_n"); hod = np.array([int(d[11:13]) for d in z["dates"]])
    for c in CITIES:
        rc, rr = regs.index(f"city_{c}"), regs.index(f"rural_{c}")
        for k in ("target", "det", "mem", "bil"):
            a = g(z, "tas", f"regmean_{k}")
            u = (a[:, :, rc] / n[:, rc][:, None] - a[:, :, rr] / n[:, rr][:, None]).mean(1) if k == "mem" else a[:, rc] / n[:, rc] - a[:, rr] / n[:, rr]
            for h_ in (3, 15): rows(r, "jja20", "tas", f"uhi_{c}", f"uhi_K_{h_:02d}UTC_{k}", u[hod == h_].mean())

with open(f"{OD}/metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "set", "var", "region", "metric", "value"]); w.writeheader(); w.writerows(ROWS)
def val(run, s, v, reg, m):
    for x in ROWS:
        if (x["run"], x["set"], x["var"], x["region"], x["metric"]) == (run, s, v, reg, m): return x["value"]
    return np.nan
json.dump(dict(runs=RUNS, rows=ROWS), open(f"{OD}/summary.json", "w"), indent=1)

# ---- markdown table (printed + written); columns: test, 6b-2, 6a x_parent, EUR-12 bilinear, target (or ideal)
T, B, P = "diff6b_xperf_on_x_parent", "diff6b_x_parent", "diff6b_x_perfect"
f2 = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.2f}"
L = ["| metric | dif_pmf_on_parent memb (test) | dif_imf memb | det_imf | bil_imf (EUR-12 input) | target (ideal = dif_pmf on own input) |", "|---|---|---|---|---|---|"]
def line(name, s_, v, reg, m_mem, m_det=None, m_bil=None, tgt=None):
    L.append(f"| {name} | {f2(val(T, s_, v, reg, m_mem))} | {f2(val(B, s_, v, reg, m_mem))} | {f2(val(B, s_, v, reg, m_det)) if m_det else '-'} | "
             f"{f2(val(B, s_, v, reg, m_bil)) if m_bil else '-'} | {tgt} |")
for v in VARS:
    line(f"CRPS / MAE det_imf, {v} (even)", "even", v, "all", "crps_over_mae6a", tgt=f"1 for det_imf; ideal {f2(val(P, 'even', v, 'all', 'crps_over_mae6a'))} vs det_pmf")
for v in VARS:
    line(f"spread-skill, {v} (even)", "even", v, "all", "ss", tgt="1")
for v, u in (("psl", "Pa"), ("tas", "K"), ("uas", "m/s"), ("huss", "g/kg")):
    L.append(f"| mean bias {v} [{u}] (even) | {val(T,'even',v,'all','bias_mem'):+.3f} | {val(B,'even',v,'all','bias_mem'):+.3f} | {val(B,'even',v,'all','bias_det'):+.3f} | - | 0 |")
for v in VARS:
    line(f"variance kept 5-10 km, {v} (even)", "even", v, "all", "variance_ratio_5-10km_mem", "variance_ratio_5-10km_det", "variance_ratio_5-10km_bil", tgt="1")
for v in ("pr", "tas", "uas"):
    line(f"variance kept 100-640 km, {v} (even)", "even", v, "all", "variance_ratio_100-640km_mem", "variance_ratio_100-640km_det", "variance_ratio_100-640km_bil", tgt="1")
for v in ("huss", "psl", "tas", "uas"):
    line(f"hourly change / target, {v} (JJA)", "jja20", v, "all", "rms_hourly_change_over_target_mem", "rms_hourly_change_over_target_det", tgt="1")
for nm, lab in (("dmax", "daily Tmax bias [K] (JJA)"), ("dmin", "daily Tmin bias [K] (JJA)")):
    line(lab, "jja20", "tas", "all", f"{nm}_bias_K_mem", f"{nm}_bias_K_det", f"{nm}_bias_K_bil", tgt="0")
for c in ("city", "rural_lowland"):
    line(f"tropical nights per pixel, {c} (JJA)", "jja20", "tas", c, "tropical_nights_mem", "tropical_nights_det", "tropical_nights_bil", tgt=f2(val(B, 'jja20', 'tas', c, 'tropical_nights_target')))
L.append(f"| daily pr q99.9 [mm/day] (JJA) | {f2(val(T,'jja20','pr','all','daily_total_q0.999_mem'))} | {f2(val(B,'jja20','pr','all','daily_total_q0.999_mem'))} | {f2(val(B,'jja20','pr','all','daily_total_q0.999_det'))} | - | {f2(val(B,'jja20','pr','all','daily_total_q0.999_target'))} |")
L.append(f"| mean wet spell [h] (JJA) | {f2(val(T,'jja20','pr','all','mean_wet_spell_hours_mem'))} | {f2(val(B,'jja20','pr','all','mean_wet_spell_hours_mem'))} | {f2(val(B,'jja20','pr','all','mean_wet_spell_hours_det'))} | - | {f2(val(B,'jja20','pr','all','mean_wet_spell_hours_target'))} |")
for c in CITIES:
    for h_ in (3, 15):
        line(f"UHI {c} {h_:02d} UTC [K] (JJA)", "jja20", "tas", "uhi_" + c, f"uhi_K_{h_:02d}UTC_mem", f"uhi_K_{h_:02d}UTC_det", f"uhi_K_{h_:02d}UTC_bil",
             tgt=f2(val(B, 'jja20', 'tas', 'uhi_' + c, f'uhi_K_{h_:02d}UTC_target')))
open(f"{OD}/table.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# ---- figure F19
fig, ax = plt.subplots(1, 5, figsize=(25, 4.8), constrained_layout=True)
x = np.arange(6); w = 0.27
for j, r in enumerate([T, B, "diff6b_x_perfect"]):
    st = RUNS[r]
    cr = [val(r, "even", v, "all", "crps_over_mae6a") for v in VARS]; ss = [val(r, "even", v, "all", "ss") for v in VARS]
    ax[0].bar(x + (j - 1) * w, cr, w, color=st["c"], label=st["lab"], alpha=0.85 if j < 2 else 0.4)
    ax[0].plot(x + (j - 1) * w, ss, "k.", ms=7, label="spread-skill" if j == 0 else None)
    dc = [val(r, "jja20", v, "all", "rms_hourly_change_over_target_mem") for v in VARS]
    ax[1].bar(x + (j - 1) * w, dc, w, color=st["c"], label=st["lab"], alpha=0.85 if j < 2 else 0.4)
ax[0].axhline(1, color="k", lw=0.8); ax[0].set_xticks(x); ax[0].set_xticklabels(VARS)
ax[0].set_ylabel("CRPS / MAE det (bars), spread-skill (dots) [-]"); ax[0].set_title("skill, even months 2022\n(CRPS vs det_imf; ideal vs det_pmf)")
ax[1].axhline(1, color="k", lw=0.8); ax[1].set_xticks(x); ax[1].set_xticklabels(VARS)
ax[1].set_ylabel("RMS hour-to-hour change / target [-]"); ax[1].set_title("jumpiness, JJA block (1 = as the target)")
labs = ["bil_imf (EUR-12 input)", "det_imf", RUNS[B]["lab"], RUNS[T]["lab"], RUNS["diff6b_x_perfect"]["lab"]]
for i_, nm in enumerate(("dmax", "dmin")):
    vals = [val(B, "jja20", "tas", "all", f"{nm}_bias_K_bil"), val(B, "jja20", "tas", "all", f"{nm}_bias_K_det"), val(B, "jja20", "tas", "all", f"{nm}_bias_K_mem"),
            val(T, "jja20", "tas", "all", f"{nm}_bias_K_mem"), val("diff6b_x_perfect", "jja20", "tas", "all", f"{nm}_bias_K_mem")]
    for k, (vv, c_) in enumerate(zip(vals, ["0.75", "0.5", RUNS[B]["c"], RUNS[T]["c"], RUNS["diff6b_x_perfect"]["c"]])):
        ax[2].bar(i_ + (k - 2) * 0.16, vv, 0.16, color=c_, label=labs[k] if i_ == 0 else None, alpha=0.4 if k == 4 else 0.85)
ax[2].axhline(0, color="k", lw=0.8); ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["daily Tmax", "daily Tmin"])
ax[2].set_ylabel("mean error, model - target [K]"); ax[2].set_title("daily extremes, JJA block")
for ci, c in enumerate(("city", "rural_lowland")):
    vals = [val(B, "jja20", "tas", c, "tropical_nights_target"), val(B, "jja20", "tas", c, "tropical_nights_bil"), val(B, "jja20", "tas", c, "tropical_nights_det"),
            val(B, "jja20", "tas", c, "tropical_nights_mem"), val(T, "jja20", "tas", c, "tropical_nights_mem")]
    for k, (vv, c_) in enumerate(zip(vals, ["k", "0.75", "0.5", RUNS[B]["c"], RUNS[T]["c"]])):
        ax[3].bar(ci + (k - 2) * 0.16, vv, 0.16, color=c_, label=(["target"] + labs[:4])[k] if ci == 0 else None)
ax[3].set_xticks([0, 1]); ax[3].set_xticklabels(["city", "rural lowland"]); ax[3].set_ylabel("tropical nights per pixel in 14 days [-]")
ax[3].set_title("tropical nights (Tmin > 20 °C), JJA block"); ax[3].set_ylim(0, ax[3].get_ylim()[1] * 1.45)
xc = np.arange(len(CITIES))
for k, (rr_, m_, c_, lab_) in enumerate(((B, "uhi_K_03UTC_target", "k", "target"), (B, "uhi_K_03UTC_bil", "0.75", "bil_imf (EUR-12 input)"),
                                          (B, "uhi_K_03UTC_mem", RUNS[B]["c"], RUNS[B]["lab"]), (T, "uhi_K_03UTC_mem", RUNS[T]["c"], RUNS[T]["lab"]),
                                          (P, "uhi_K_03UTC_bil", "0.45", "bil_pmf (coarsened EUROCITIES input)"))):
    ax[4].bar(xc + (k - 2) * 0.16, [val(rr_, "jja20", "tas", "uhi_" + c, m_) for c in CITIES], 0.16, color=c_, label=lab_)
ax[4].set_xticks(xc); ax[4].set_xticklabels([c.capitalize() for c in CITIES]); ax[4].set_ylabel("UHI = city - rural tas at 03 UTC [K]")
ax[4].set_title("night urban heat island, JJA block")
for a_ in ax: a_.grid(axis="y", alpha=0.3); a_.legend(fontsize=7)
fig.suptitle("F19  dif_pmf_on_parent (pmf-trained diffusion model on EUR-12 input) vs dif_imf (trained on EUR-12); same hours, same noise seeds; scored against EUROCITIES")
fig.savefig(f"{FD}/F19_xperf_on_parent.png", dpi=100)
from PIL import Image
im = Image.open(f"{FD}/F19_xperf_on_parent.png").convert("RGB"); f_ = min(1.0, 1100 / im.width)
im.resize((int(im.width * f_), int(im.height * f_)), Image.LANCZOS).save(f"{FD}/F19_xperf_on_parent_preview.jpg", quality=82)
print("wrote", f"{FD}/F19_xperf_on_parent.png", f"{OD}/table.md")
