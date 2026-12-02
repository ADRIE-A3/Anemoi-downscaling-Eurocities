#!/usr/bin/env python3
"""
31_scorecard_finetune.py (v1) -- model comparison of the fine-tune round: (a) the imf models, (b) the pmf models on EUR-12 input,
(c) the best imf model against the best pmf model. Figure F24 (scorecard heat map) + markdown/json tables. Nothing is recomputed.
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/31_scorecard_finetune.py
Run  : login node:  bash ../../../env/containers/run.sh python scripts/31_scorecard_finetune.py
INPUTS eval/<model>/even_tf{,_df}/summary.json (hour-by-hour, even months 2022, 252 h, 4 memb, independent noise; an AR(1) row uses the
       even-month scores of the same model sampled with independent noise -- AR(1) does not change hour-by-hour CRPS, shown earlier),
       eval/summary/coherent_summary_<run tag>.json (time statistics, 2022-07-23..08-05, 5 memb), eval/summary/uhi_cities_6c.json (15-city
       night UHI), eval/summary/member_saturation.json (humidity consistency, where available). All vs the TEB-fixed target, except
       'vs drift-free' (drift-free target built from EUR-12 by 14_evaluate_6b.py).
SCORE  every metric is turned into an error (0 = like the target): ratio metrics |v - 1|; metrics with a target value |v / t - 1|;
       biases |v| (K); UHI MAE (K) and |bias| (K); spread/skill |v - 1|. CRPS rows are shown but NOT used for the ranking (they
       mix two targets and the drift-free model has a home advantage on the drift-free target). Colours: each row is scaled by its
       largest error over all columns of the figure (0 green .. 1 red). Ranking within a family = mean scaled error over the ranked
       rows; 'best' = lowest mean. Missing values (grey) are left out of the mean.
OUTPUT eval/summary/figures/F24_scorecard_finetune.png (+ _preview.jpg), eval/summary/scorecard_finetune.md and .json
v1 2026-12-02. v1.1: colours and scores scaled per row by the largest error over ALL models of the figure (v1 scaled per panel, so
      near-identical values all showed red and panel scores were not comparable); humidity keys for the pmf rows.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
EV = f"{RD}/eval"; SU = f"{EV}/summary"; FD = f"{SU}/figures"
def jl(p): return json.load(open(p)) if os.path.exists(p) else None
# model key: (label, run tag, eval folder for the even sets, coherent set, uhi key, saturation key)
M = {
 "imf":       ("dif_imf",                     "diff6b_x_parent",               "dif_imf",                    "jja20_tf",     "diff6b_x_parent/jja20",                 "diff6b_x_parent/jja20"),
 "imf_ar":    ("dif_imf AR(1)",               "diff6b_x_parent",               "dif_imf",                    "jja20_ar6_tf", "diff6b_x_parent/jja20_ar6",             "diff6b_x_parent/jja20_ar6"),
 "df":        ("imf drift-free",              "diff6c_imf_df_x_parent",        "dif_imf_driftfree",          "jja20_tf",     "diff6c_imf_df_x_parent/jja20",          "diff6c_imf_df_x_parent/jja20"),
 "df_ar":     ("imf drift-free AR(1)",        "diff6c_imf_df_x_parent",        "dif_imf_driftfree",          "jja20_ar6_tf", "diff6c_imf_df_x_parent/jja20_ar6",      "diff6c_imf_df_x_parent/jja20_ar6"),
 "pmf":       ("dif_pmf on EUR-12",           "diff6b_xperf_on_x_parent",      "dif_pmf_on_parent",          "jja20_tf",     "diff6b_xperf_on_x_parent/jja20",        "diff6b_xperf_on_x_parent/jja20"),
 "pmf_ar":    ("dif_pmf on EUR-12 AR(1)",     "diff6b_xperf_on_x_parent",      "dif_pmf_on_parent",          "jja20_ar6_tf", "diff6b_xperf_on_x_parent/jja20_ar6",    "diff6b_xperf_on_x_parent/jja20_ar6"),
 "ctl":       ("pmf control on EUR-12",       "diff6c_pmf_tebfix_on_x_parent", "dif_pmf_tebfix_on_parent",   "jja20_tf",     "diff6c_pmf_tebfix_on_x_parent/jja20",   "diff6c_pmf_tebfix_on_x_parent/jja20"),
 "cf":        ("pmf city-free on EUR-12",     "diff6c_pmf_cityfree_on_x_parent", "dif_pmf_cityfree_on_parent", "jja20_tf",   "diff6c_pmf_cityfree_on_x_parent/jja20", "diff6c_pmf_cityfree_on_x_parent/jja20"),
 "ua":        ("pmf urban-aug on EUR-12",     "diff6c_pmf_urbaug_on_x_parent", "dif_pmf_urbaug_on_parent",   "jja20_tf",     "diff6c_pmf_urbaug_on_x_parent/jja20",   "diff6c_pmf_urbaug_on_x_parent/jja20"),
 "ua_ar":     ("pmf urban-aug on EUR-12 AR(1)", "diff6c_pmf_urbaug_on_x_parent", "dif_pmf_urbaug_on_parent", "jja20_ar6_tf", "diff6c_pmf_urbaug_on_x_parent/jja20_ar6", "diff6c_pmf_urbaug_on_x_parent/jja20_ar6"),
}
FAM = {"imf": ["imf", "imf_ar", "df", "df_ar"], "pmf": ["pmf", "pmf_ar", "ctl", "cf", "ua", "ua_ar"]}
U = (jl(f"{SU}/uhi_cities_6c.json") or {}).get("sets", {}); SAT = jl(f"{SU}/member_saturation.json") or {}
ROWS = []   # (group, name, getter -> (value, target or None), error fn, ranked?)
def R(group, name, fn, err, ranked=True): ROWS.append((group, name, fn, err, ranked))
def even(k, v, key, df):
    d = jl(f"{EV}/{M[k][2]}/even_tf{'_df' if df else ''}/summary.json")
    return None if d is None else d["variables"][v][key]
def coh(k):
    return (jl(f"{SU}/coherent_summary_{M[k][1]}.json") or {}).get(M[k][3])
def cval(k, m):
    C = coh(k)
    if C is None or m not in C: return None
    return C[m]
def uhi(k):
    S = U.get(M[k][4])
    if not S: return None
    e = np.array([S[c]["mem"] - S[c]["target"] for c in S]); return float(np.abs(e).mean()), float(e.mean())
for v, u in (("tas", "K"), ("huss", "g/kg"), ("psl", "Pa"), ("uas", "m/s"), ("pr", "mm/h")):
    R("hour-by-hour", f"CRPS {v} vs drift-free [{u}]", lambda k, v=v: even(k, v, "crps", True), lambda x, t: x, False)
    R("hour-by-hour", f"CRPS {v} vs TEB-fixed [{u}]", lambda k, v=v: even(k, v, "crps", False), lambda x, t: x, False)
for v in ("tas", "huss", "pr"):
    R("hour-by-hour", f"spread/skill {v} vs drift-free", lambda k, v=v: even(k, v, "spread_skill", True), lambda x, t: abs(x - 1))
for v in ("tas", "huss", "uas", "pr"):
    R("time", f"hourly change {v} (ratio)", lambda k, v=v: cval(k, f"{v}_hchg"), lambda x, t: abs(x - 1))
for v in ("tas", "huss"):
    R("time", f"lag-1 {v}", lambda k, v=v: cval(k, f"{v}_lag1"), lambda x, t: abs(x / t - 1))
R("daily", "Tmin bias [K]", lambda k: cval(k, "Tmin_bias"), lambda x, t: abs(x))
R("daily", "Tmax bias [K]", lambda k: cval(k, "Tmax_bias"), lambda x, t: abs(x))
R("daily", "tropical nights", lambda k: (cval(k, "trop_nights_mem"), cval(k, "trop_nights_tgt")) if coh(k) else None, lambda x, t: abs(x / t - 1))
R("daily", "daily pr q99.9 [mm]", lambda k: cval(k, "pr_daily_q999"), lambda x, t: abs(x / t - 1))
R("daily", "wet-spell length [h]", lambda k: cval(k, "wet_spell_h"), lambda x, t: abs(x / t - 1))
R("space", "pr variance 5-10 km (ratio)", lambda k: cval(k, "pr_var5_10"), lambda x, t: abs(x - 1))
R("space", "tas variance 5-10 km (ratio)", lambda k: cval(k, "tas_var5_10"), lambda x, t: abs(x - 1))
R("urban", "night UHI MAE, 15 cities [K]", lambda k: uhi(k)[0] if uhi(k) else None, lambda x, t: x)
R("urban", "night UHI bias [K]", lambda k: uhi(k)[1] if uhi(k) else None, lambda x, t: abs(x))
R("humidity", "RH > 1.02 [% px-h]", lambda k: 100 * SAT[M[k][5]]["members"]["frac_RH_gt_1p02"] if M[k][5] in SAT else None, lambda x, t: x)
def get(fn, k):
    try:
        r = fn(k)
    except Exception:
        return None, None
    if r is None: return None, None
    if isinstance(r, (list, tuple)): return float(r[0]), (None if r[1] is None else float(r[1]))
    return float(r), None
def table(keys):
    V = np.full((len(ROWS), len(keys)), np.nan); E = V.copy(); Tg = [None] * len(ROWS)
    for i, (_, _, fn, err, _) in enumerate(ROWS):
        for j, k in enumerate(keys):
            x, t = get(fn, k)
            if x is None: continue
            V[i, j] = x; E[i, j] = err(x, t)
            if t is not None: Tg[i] = t
    return V, E, Tg
ROWMAX = None   # v1.1: largest error per row over all available models (set below)
def rank(keys):
    V, E, _ = table(keys); rk = np.array([r[4] for r in ROWS])
    S = E / ROWMAX
    sc = {k: float(np.nanmean(S[rk, j])) for j, k in enumerate(keys) if np.isfinite(S[rk, j]).sum() >= 10}
    return sc
avail = lambda ks: [k for k in ks if coh(k) is not None]
_, _EA, _ = table(avail(FAM["imf"] + FAM["pmf"])); ROWMAX = np.nanmax(np.where(np.isfinite(_EA), _EA, np.nan), axis=1, keepdims=True).clip(1e-12)
sc_imf = rank(avail(FAM["imf"])); sc_pmf = rank(avail(FAM["pmf"]))
best_imf = min(sc_imf, key=sc_imf.get); best_pmf = min(sc_pmf, key=sc_pmf.get)
panels = [("(a) imf models (trained on EUR-12 input)", avail(FAM["imf"]), sc_imf), ("(b) pmf models applied to EUR-12 input", avail(FAM["pmf"]), sc_pmf),
          ("(c) best imf vs best pmf", [best_imf, best_pmf], rank([best_imf, best_pmf]))]
fig, ax = plt.subplots(1, 3, figsize=(22, 13), gridspec_kw=dict(width_ratios=[len(p[1]) + 0.8 for p in panels]), constrained_layout=True)
out = {"rule": "mean of row-scaled errors over ranked rows (CRPS rows not ranked)", "panels": {}}
md = ["# Scorecard of the fine-tune round (script 31, v1 2026-12-02)", "",
      "Errors: 0 = like the target. Ranked rows: spread/skill, time statistics, daily statistics, small-scale variance, UHI, humidity (where available). CRPS rows are shown, not ranked.", ""]
for pi, (ttl, keys, sc) in enumerate(panels):
    V, E, Tg = table(keys)
    S = E / ROWMAX
    a_ = ax[pi]; cmap = plt.get_cmap("RdYlGn_r").copy(); cmap.set_bad("0.85")
    a_.imshow(np.ma.masked_invalid(S), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(ROWS)):
        for j in range(len(keys)):
            if np.isfinite(V[i, j]):
                x = V[i, j]; s = f"{x:.3f}" if abs(x) < 1 else (f"{x:.2f}" if abs(x) < 10 else f"{x:.1f}")
                a_.text(j, i, s, ha="center", va="center", fontsize=8, color="k")
    a_.set_xticks(range(len(keys))); a_.set_xticklabels([f"{M[k][0]}\nscore {sc.get(k, float('nan')):.2f}" for k in keys], rotation=30, ha="right", fontsize=9)
    if pi == 0:
        a_.set_yticks(range(len(ROWS))); a_.set_yticklabels([f"{r[1]}{'' if r[4] else ' *'}" + (f"  (target {Tg[i]:.2f})" if Tg[i] is not None else "") for i, r in enumerate(ROWS)], fontsize=9)
    else:
        a_.set_yticks(range(len(ROWS))); a_.set_yticklabels([])
    for i in range(1, len(ROWS)):
        if ROWS[i][0] != ROWS[i - 1][0]: a_.axhline(i - 0.5, color="k", lw=1.0)
    a_.set_title(ttl, fontsize=11)
    out["panels"][ttl] = {M[k][0]: dict(score=sc.get(k), values={ROWS[i][1]: (None if not np.isfinite(V[i, j]) else float(V[i, j])) for i in range(len(ROWS))}) for j, k in enumerate(keys)}
    md += [f"## {ttl}", "", "| metric | " + " | ".join(M[k][0] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    md += [f"| {r[1]}{'' if r[4] else ' *'} | " + " | ".join("-" if not np.isfinite(V[i, j]) else f"{V[i, j]:.3g}" for j in range(len(keys))) + " |" for i, r in enumerate(ROWS)]
    md += ["| **score (lower = better)** | " + " | ".join(f"**{sc.get(k, float('nan')):.2f}**" for k in keys) + " |", ""]
md += ["* = shown, not ranked. AR(1) rows reuse the hour-by-hour scores of the same model with independent noise.", f"best imf: {M[best_imf][0]}; best pmf: {M[best_pmf][0]}"]
fig.suptitle("F24  Scorecard of the fine-tune round, EUR-12 input, vs TEB-fixed target (colour: error scaled per row over ALL models, green = closest to target; "
             "grey = not available; * = not ranked); score = mean scaled error, lower is better", fontsize=11)
p = f"{FD}/F24_scorecard_finetune.png"; fig.savefig(p, dpi=100, bbox_inches="tight"); plt.close(fig)
try:
    from PIL import Image
    im = Image.open(p).convert("RGB"); w, h = im.size; f_ = min(1.0, 1100 / w); im.resize((int(w * f_), int(h * f_)), Image.LANCZOS).save(p.replace(".png", "_preview.jpg"), quality=82)
except Exception as ex:
    print("preview failed", ex)
out["best_imf"], out["best_pmf"] = M[best_imf][0], M[best_pmf][0]
open(f"{SU}/scorecard_finetune.md", "w").write("\n".join(md) + "\n"); json.dump(out, open(f"{SU}/scorecard_finetune.json", "w"), indent=1)
print("wrote", p); print("scores imf", sc_imf); print("scores pmf", sc_pmf); print("best", best_imf, best_pmf)
