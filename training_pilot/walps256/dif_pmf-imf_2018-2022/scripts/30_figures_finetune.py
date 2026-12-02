#!/usr/bin/env python3
"""
30_figures_finetune.py (v1) -- figures F20-F23 of the fine-tune round (TEB-fixed target, drift-free imf, city-free / urban-augmented pmf,
AR(1) sampling), same conventions as 16_baseline_figures_6b.py (units on every axis, preview jpg next to every png).
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/30_figures_finetune.py
Run  : login node, < 1 min:  bash ../../../env/containers/run.sh python scripts/30_figures_finetune.py
INPUTS (nothing is recomputed; all written earlier by scripts 14, 23, 25, 29):
  eval/<model name>/<set>/summary.json, results.npz      hour-by-hour scores and point time series
  eval/summary/coherent_summary_<run tag>.json            time statistics of the jja20 sets (script 23)
  eval/summary/uhi_cities_6c.json                          15-city night UHI 03 UTC (script 25)
OUTPUT eval/summary/figures/F20_uhi_cities_finetune.png   night UHI per city, model minus target, (a) EUR-12 input (b) pmf on own input
       eval/summary/figures/F21_time_statistics_finetune.png  hourly change, lag-1, Tmin/Tmax, tropical nights, pr extremes, wet spells
       eval/summary/figures/F22_hourly_scores_finetune.png  CRPS (vs drift-free target, raw target as dot) and spread/skill, even months
       eval/summary/figures/F23_timeseries_setups.png       F16 for the different setups: tas at Milan centre, pr at the highest mountain
       (+ _preview.jpg each) and eval/summary/figures_finetune_values.csv (every plotted number)
Target: TEB-fixed EUROCITIES for every row (sets *_tf); F22 bars: drift-free target (sets *_tf_df).
Colours: dif_imf orange, imf drift-free red, pmf control blue, pmf city-free green, pmf urban-aug purple; AR(1) sampling = hatched bar /
dashed line; pmf on its own input (upper-limit diagnostic) = light bar with black edge.
v1 2026-12-02; v1.1: F21 target drawn per bar (lag-1 of the detail vs the bilinear input depends on the input: 0.86 on EUR-12,
      0.68 on own input; v1 drew only the last one as a line), legends of F21/F22 kept inside the saved figure (bbox_inches tight).
      v1.2: F23 shows ONE member (member 1) as a line and the 5-member range as shading, first 7 days (user: 5 overlaid members
      made the jumpiness of a single member hard to judge).
"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
EV = f"{RD}/eval"; SU = f"{EV}/summary"; FD = f"{SU}/figures"; os.makedirs(FD, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.5, "figure.dpi": 100})
DUNIT = dict(huss="g/kg", pr="mm/h", psl="Pa", tas="K", uas="m/s", vas="m/s")
VALS = []
# setups: key -> label, run tag (coherent json), model folder, jja set, even set (tf), uhi key, colour, AR(1)?, own input?
S = {
 "imf":      ("dif_imf",                      "diff6b_x_parent",               "dif_imf",                   "jja20_tf",     "even_tf",  "diff6b_x_parent/jja20",               "tab:orange", False, False),
 "imf_ar":   ("dif_imf, AR(1)",               "diff6b_x_parent",               "dif_imf",                   "jja20_ar6_tf", None,       None,                                  "tab:orange", True,  False),
 "df":       ("imf drift-free",               "diff6c_imf_df_x_parent",        "dif_imf_driftfree",         "jja20_tf",     "even_tf",  "diff6c_imf_df_x_parent/jja20",        "tab:red",    False, False),
 "df_ar":    ("imf drift-free, AR(1)",        "diff6c_imf_df_x_parent",        "dif_imf_driftfree",         "jja20_ar6_tf", None,       "diff6c_imf_df_x_parent/jja20_ar6",    "tab:red",    True,  False),
 "ctl":      ("pmf control on EUR-12",        "diff6c_pmf_tebfix_on_x_parent", "dif_pmf_tebfix_on_parent",  "jja20_tf",     "even_tf",  "diff6c_pmf_tebfix_on_x_parent/jja20", "tab:blue",   False, False),
 "pmf_ar":   ("dif_pmf on EUR-12, AR(1)",     "diff6b_xperf_on_x_parent",      "dif_pmf_on_parent",         "jja20_ar6_tf", None,       None,                                  "tab:blue",   True,  False),
 "cf":       ("pmf city-free on EUR-12",      "diff6c_pmf_cityfree_on_x_parent", "dif_pmf_cityfree_on_parent", "jja20_tf",  "even_tf",  "diff6c_pmf_cityfree_on_x_parent/jja20", "tab:green", False, False),
 "ua":       ("pmf urban-aug on EUR-12",      "diff6c_pmf_urbaug_on_x_parent", "dif_pmf_urbaug_on_parent",  "jja20_tf",     "even_tf",  "diff6c_pmf_urbaug_on_x_parent/jja20", "tab:purple", False, False),
 "ctl_own":  ("pmf control, own input",       "diff6c_pmf_tebfix",             "dif_pmf_tebfix",            "jja20_tf",     "even_tf",  "diff6c_pmf_tebfix/jja20",             "tab:blue",   False, True),
 "cf_own":   ("pmf city-free, own input",     "diff6c_pmf_cityfree",           "dif_pmf_cityfree",          "jja20_tf",     "even_tf",  "diff6c_pmf_cityfree/jja20",           "tab:green",  False, True),
 "ua_own":   ("pmf urban-aug, own input",     "diff6c_pmf_urbaug",             "dif_pmf_urbaug",            "jja20_tf",     "even_tf",  "diff6c_pmf_urbaug/jja20",             "tab:purple", False, True),
}
def lab(k): return S[k][0]
def bar_style(k):
    c, ar, own = S[k][6], S[k][7], S[k][8]
    if own:
        return dict(facecolor=c, alpha=0.35, edgecolor="k", linewidth=0.8)
    return dict(facecolor=c, edgecolor="k" if ar else c, hatch="///" if ar else None, linewidth=0.6)
def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None
def save(fig, name):
    p = f"{FD}/{name}.png"; fig.savefig(p, dpi=100, bbox_inches="tight"); plt.close(fig)
    try:
        from PIL import Image
        im = Image.open(p).convert("RGB"); w, h = im.size; f_ = min(1.0, 1100 / w)
        im.resize((int(w * f_), int(h * f_)), Image.LANCZOS).save(p.replace(".png", "_preview.jpg"), quality=82)
    except Exception as ex:
        print("preview failed", ex)
    print("wrote", p)
def val(fig, setup, metric, v):
    VALS.append(dict(figure=fig, setup=lab(setup), metric=metric, value=v))

# ---------------- F20 night UHI per city
U = jl(f"{SU}/uhi_cities_6c.json")
cities = sorted(U["cities"], key=lambda c: -U["cities"][c]["n_city"])
tgt = {c: U["sets"]["diff6b_x_parent/jja20"][c]["target"] for c in cities}
groups = [["imf", "df", "df_ar", "ctl", "cf", "ua"], ["ctl_own", "cf_own", "ua_own"]]
fig, ax = plt.subplots(2, 1, figsize=(17, 9), constrained_layout=True)
for gi, grp in enumerate(groups):
    a_ = ax[gi]; n = len(grp); w = 0.8 / n; x = np.arange(len(cities))
    for i, k in enumerate(grp):
        d = U["sets"].get(S[k][5])
        if d is None: continue
        e = np.array([d[c]["mem"] - d[c]["target"] for c in cities])
        a_.bar(x - 0.4 + w * (i + 0.5), e, w, label=f"{lab(k)}: MAE {np.abs(e).mean():.2f} K, bias {e.mean():+.2f} K", **bar_style(k))
        for c, v in zip(cities, e): val("F20", k, f"uhi_err_{c}", float(v))
    ref = U["sets"][S[grp[0]][5]]
    inp = np.array([ref[c]["input"] - ref[c]["target"] for c in cities])
    a_.plot(x, inp, "kx", ms=7, label=f"bilinear input ({'EUR-12' if gi == 0 else 'coarsened EUROCITIES'}) minus target: mean {inp.mean():+.2f} K")
    a_.axhline(0, color="k", lw=0.6); a_.grid(axis="y", alpha=0.3)
    a_.set_xticks(x); a_.set_xticklabels([f"{c}\n{tgt[c]:.2f} K\n{U['cities'][c]['n_city']} px" for c in cities], fontsize=8.5)
    a_.set_ylabel("member UHI - target UHI [K]")
    a_.set_title(("(a) EUR-12 input (application setting)" if gi == 0 else "(b) pmf on its own input (coarsened EUROCITIES; upper-limit diagnostic)"))
    a_.legend(fontsize=8, ncol=2, loc="lower left")
fig.suptitle("F20  Night UHI (03 UTC, city - rural tas), 2022-07-23..08-05, 5 memb, independent noise unless AR(1); city labels: target UHI and city pixels "
             "(sfturf >= 30 % within 12 km)")
save(fig, "F20_uhi_cities_finetune")

# ---------------- F21 time statistics
MET = [("tas_hchg", "hourly change tas [ratio]", 1.0), ("huss_hchg", "hourly change huss [ratio]", 1.0), ("pr_hchg", "hourly change pr [ratio]", 1.0),
       ("uas_hchg", "hourly change uas [ratio]", 1.0), ("tas_lag1", "lag-1 autocorrelation tas [-]", "tgt"), ("huss_lag1", "lag-1 autocorrelation huss [-]", "tgt"),
       ("Tmin_bias", "Tmin bias [K]", 0.0), ("Tmax_bias", "Tmax bias [K]", 0.0), ("trop", "tropical nights (Tmin > 20 °C) [nights]", "tgt"),
       ("pr_daily_q999", "daily pr 99.9th percentile [mm/day]", "tgt"), ("wet_spell_h", "mean wet-spell length [h]", "tgt"), ("pr_var5_10", "pr variance 5-10 km [ratio]", 1.0)]
order = ["imf", "imf_ar", "df", "df_ar", "ctl", "pmf_ar", "cf", "ua", "ctl_own"]
CS = {k: (jl(f"{SU}/coherent_summary_{S[k][1]}.json") or {}).get(S[k][3]) for k in order}
fig, ax = plt.subplots(3, 4, figsize=(18, 11), constrained_layout=True)
for mi, (m, ttl, ref) in enumerate(MET):
    a_ = ax.flat[mi]; tv = None
    for i, k in enumerate(order):
        C = CS[k]
        if C is None: continue
        if m == "trop":
            v, tv = C["trop_nights_mem"], C["trop_nights_tgt"]
        else:
            v = C[m]
            if isinstance(v, list): v, tv = v
        a_.bar(i, v, 0.8, **bar_style(k)); val("F21", k, m, float(v))
        if ref == "tgt" and tv is not None:
            a_.plot([i - 0.42, i + 0.42], [tv, tv], "k-", lw=2.2); val("F21", k, m + "_target", float(tv))
    if ref != "tgt":
        a_.axhline(ref, color="k", lw=1.0, ls="-" if ref else "--")
    a_.set_title(ttl); a_.set_xticks(range(len(order))); a_.set_xticklabels([""] * len(order)); a_.grid(axis="y", alpha=0.3)
from matplotlib.patches import Patch
h = [Patch(label=lab(k), **bar_style(k)) for k in order] + [plt.Line2D([], [], color="k", lw=2.2, label="target value (black tick per bar; ratio panels: 1, bias panels: 0)")]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("F21  Time statistics, 2022-07-23..08-05 hourly, 5 memb, vs TEB-fixed target; hatched = AR(1) noise (tau 6 h, churn 0), light = pmf on own input")
save(fig, "F21_time_statistics_finetune")

# ---------------- F22 hour-by-hour scores, even months
order22 = ["imf", "df", "ctl", "cf", "ua"]
pmf6b = ("dif_pmf on EUR-12 (6b)", "dif_pmf_on_parent")
VV = ["tas", "huss", "psl", "uas", "pr"]
fig, ax = plt.subplots(2, 5, figsize=(18, 7.5), constrained_layout=True)
for vi, v in enumerate(VV):
    for i, k in enumerate(order22):
        d = jl(f"{EV}/{S[k][2]}/even_tf_df/summary.json"); r = jl(f"{EV}/{S[k][2]}/even_tf/summary.json")
        if d is None or r is None: continue
        ax[0, vi].bar(i, d["variables"][v]["crps"], 0.8, **bar_style(k)); ax[0, vi].plot(i, r["variables"][v]["crps"], "ko", ms=5)
        ax[1, vi].bar(i, d["variables"][v]["spread_skill"], 0.8, **bar_style(k))
        val("F22", k, f"{v}_crps_df", d["variables"][v]["crps"]); val("F22", k, f"{v}_crps_raw", r["variables"][v]["crps"]); val("F22", k, f"{v}_ss_df", d["variables"][v]["spread_skill"])
    bil = jl(f"{EV}/dif_imf/even_tf_df/summary.json")
    if bil: ax[0, vi].axhline(bil["variables"][v]["mae_bil"], color="0.5", ls="--", lw=1.0, label="bil_imf MAE")
    ax[0, vi].set_title(f"{v}: CRPS [{DUNIT[v]}]"); ax[1, vi].set_title(f"{v}: spread / skill [-]"); ax[1, vi].axhline(1, color="k", lw=1.0)
    for a_ in ax[:, vi]:
        a_.set_xticks(range(len(order22))); a_.set_xticklabels([""] * len(order22)); a_.grid(axis="y", alpha=0.3)
h = [Patch(label=lab(k), **bar_style(k)) for k in order22] + [plt.Line2D([], [], color="k", marker="o", ls="", label="CRPS vs raw TEB-fixed target"),
     plt.Line2D([], [], color="0.5", ls="--", label="MAE of bilinear EUR-12 vs drift-free target")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("F22  Hour-by-hour scores, even months 2022 (252 h, 4 memb), EUR-12 input; bars vs drift-free target (imf drift-free was TRAINED on it: home advantage)")
save(fig, "F22_hourly_scores_finetune")

# ---------------- F23 = F16 for the different setups
rows_ = ["imf", "imf_ar", "df", "df_ar", "ctl", "pmf_ar"]
fig, ax = plt.subplots(len(rows_), 2, figsize=(18, 3.1 * len(rows_)), constrained_layout=True, sharex=True)
zt = np.load(f"{EV}/dif_imf/jja20_tf/results.npz", allow_pickle=True)   # TEB-fixed target (same hours in every set)
pn = list(map(str, zt["point_names"]))
for ri, k in enumerate(rows_):
    z = np.load(f"{EV}/{S[k][2]}/{S[k][3]}/results.npz", allow_pickle=True)
    assert list(map(str, z["point_names"])) == pn
    for ci, (v, p) in enumerate((("tas", "milan_centre"), ("pr", "highest_mountain"))):
        a_ = ax[ri, ci]; j = pn.index(p); M = z[f"{v}__pt_mem"]; tt = np.arange(M.shape[0])
        H = slice(0, 168); th = tt[H]
        a_.fill_between(th, M[H, :, j].min(1), M[H, :, j].max(1), color=S[k][6], alpha=0.22, lw=0, label="range of 5 memb")
        a_.plot(th, M[H, 0, j], color=S[k][6], lw=1.3, label="member 1")
        a_.plot(th, z[f"{v}__pt_bil"][H, j], color="0.6", lw=1.0, ls=":", label="bilinear EUR-12")
        a_.plot(th, zt[f"{v}__pt_target"][H, j], "k", lw=1.3, label="target (TEB-fixed)")
        if v == "pr": a_.set_ylim(bottom=0)
        a_.set_ylabel(f"{v} [{DUNIT[v]}]"); a_.grid(alpha=0.3); a_.legend(fontsize=7, ncol=3, loc="upper right")
        a_.set_title(f"{lab(k)}: {v} at {p.replace('_', ' ')}")
for a_ in ax[-1]: a_.set_xlabel("hours since 2022-07-23T00 UTC")
fig.suptitle("F23  Hourly time series at one pixel, first 7 days of the 2022-07-23..08-05 block, EUR-12 input: member 1 (line) and the range of the 5 members (shading); rows with AR(1) = AR(1) noise tau 6 h")
save(fig, "F23_timeseries_setups")

with open(f"{SU}/figures_finetune_values.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["figure", "setup", "metric", "value"]); w.writeheader(); w.writerows(VALS)
print("values:", len(VALS))
