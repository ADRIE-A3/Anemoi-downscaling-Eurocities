#!/usr/bin/env python3
"""
28_compare_6c.py -- one comparison table of the fine-tune round (drift-free imf, city-free pmf, urban-augmented pmf) against the 6b baselines
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/28_compare_6c.py
Run  : python3 scripts/28_compare_6c.py        (login node, plain python3, only json; no container needed)
READS (all produced earlier, nothing is recomputed):
  eval/baseline_6b/<tag>/even_tf_df/summary.json  hour-by-hour scores vs the drift-free TEB-fixed target (even months 2022, 252 h, 4 members)
  eval/baseline_6b/<tag>/even_tf/summary.json     same vs the raw TEB-fixed target
  eval/baseline_6b/coherent_summary_<tag>.json    set jja20_tf (20 summer days, hourly, independent noise): time statistics (script 23 v2)
  eval/baseline_6b/uhi_cities_6c.json             15-city night UHI at 03 UTC, jja20 (script 25 v2)
WRITES eval/baseline_6b/compare_6c.md (markdown tables) and compare_6c.json (same numbers).
All sampling here uses independent noise (the 6b sampler), so the rows are like-for-like; the AR(1) sampler is not applied yet.
v1 2026-12-02. v2 2026-12-02: AR(1)-sampled rows (tau 6 h, churn 0; tables B and C only: no even-month AR(1) set) and
      table D (humidity consistency of the members, eval/summary/member_saturation.json from script 29).
"""
import json, os
E = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/eval/baseline_6b"
ROWS = [  # (label, tag, uhi-set key in uhi_cities_6c.json)
    ("dif_imf (6b)",              "diff6b_x_parent",                 "diff6b_x_parent/jja20"),
    ("imf drift-free (6c)",       "diff6c_imf_df_x_parent",          "diff6c_imf_df_x_parent/jja20"),
    ("dif_pmf on EUR-12 (6b)",    "diff6b_xperf_on_x_parent",        "diff6b_xperf_on_x_parent/jja20"),
    ("pmf control on EUR-12",     "diff6c_pmf_tebfix_on_x_parent",   "diff6c_pmf_tebfix_on_x_parent/jja20"),
    ("pmf city-free on EUR-12",   "diff6c_pmf_cityfree_on_x_parent", "diff6c_pmf_cityfree_on_x_parent/jja20"),
    ("pmf urban-aug on EUR-12",   "diff6c_pmf_urbaug_on_x_parent",   "diff6c_pmf_urbaug_on_x_parent/jja20"),
    ("pmf control, own input",    "diff6c_pmf_tebfix",               "diff6c_pmf_tebfix/jja20"),
    ("pmf city-free, own input",  "diff6c_pmf_cityfree",             "diff6c_pmf_cityfree/jja20"),
    ("pmf urban-aug, own input",  "diff6c_pmf_urbaug",               "diff6c_pmf_urbaug/jja20"),
]
AR_ROWS = [  # (label, tag, uhi key, coherent set): AR(1) noise tau 6 h, churn 0
    ("dif_imf, AR(1) 6 h",        "diff6b_x_parent",                 None,                                 "jja20_ar6_tf"),
    ("imf drift-free, AR(1) 6 h", "diff6c_imf_df_x_parent",          "diff6c_imf_df_x_parent/jja20_ar6",   "jja20_ar6_tf"),
    ("dif_pmf on EUR-12, AR(1) 6 h", "diff6b_xperf_on_x_parent",     None,                                 "jja20_ar6_tf"),
]
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None
def f(v, n=2):
    return "-" if v is None else f"{v:.{n}f}"
U = load(f"{E}/uhi_cities_6c.json") or {"sets": {}}
out, md = {}, []
md.append("## A. Hour-by-hour scores, even months 2022 (vs drift-free target; raw-target CRPS in brackets)\n")
md.append("| model | CRPS tas K | CRPS psl Pa | CRPS huss g/kg | CRPS uas m/s | CRPS pr mm/h | spread/skill tas | spread/skill huss | sc100 tas K |")
md.append("|---|---|---|---|---|---|---|---|---|")
for lab, tag, _ in ROWS:
    d = load(f"{E}/{tag}/even_tf_df/summary.json"); r = load(f"{E}/{tag}/even_tf/summary.json")
    if r is None: continue
    R = r["variables"]
    o = {v: dict(crps_df=(d["variables"][v]["crps"] if d else None), crps_raw=R[v]["crps"], ss_df=(d["variables"][v]["spread_skill"] if d else None),
                 ss_raw=R[v]["spread_skill"], sc100=R[v].get("sc100_mem")) for v in ("tas", "psl", "huss", "uas", "pr")}
    out[lab] = dict(tag=tag, hourly=o)
    c = lambda v, n: (f"{o[v]['crps_df']:.{n}f} ({o[v]['crps_raw']:.{n}f})" if o[v]["crps_df"] is not None else f"- ({o[v]['crps_raw']:.{n}f})")
    md.append(f"| {lab} | {c('tas',3)} | {c('psl',1)} | {c('huss',3)} | {c('uas',3)} | {c('pr',3)} | {f(o['tas']['ss_df'] if d else o['tas']['ss_raw'])} | "
              f"{f(o['huss']['ss_df'] if d else o['huss']['ss_raw'])} | {f(o['tas']['sc100'],3)} |")
md.append("\nOwn-input rows have no drift-free set (no drift by construction): raw-target scores and raw spread/skill only.\n")
md.append("## B. Time statistics, 20 summer days (jja20, vs raw TEB-fixed target)\n")
md.append("| model | hourly change tas | hourly change huss | tas lag-1 (target) | Tmin bias K | Tmax bias K | tropical nights (target) | daily pr q99.9 mm (target) | wet spell h (target) | tas var 5-10 km | pr var 5-10 km |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
for lab, tag, cs in [(l, t, "jja20_tf") for l, t, _ in ROWS] + [(l, t, c) for l, t, _, c in AR_ROWS]:
    C = (load(f"{E}/coherent_summary_{tag}.json") or {}).get(cs)
    if C is None: continue
    out.setdefault(lab, dict(tag=tag))["coherent"] = C
    l1 = C.get("tas_lag1")
    md.append(f"| {lab} | {C['tas_hchg']:.2f} | {C['huss_hchg']:.2f} | {('-' if not l1 else f'{l1[0]:.2f} ({l1[1]:.2f})')} | {C['Tmin_bias']:+.2f} | {C['Tmax_bias']:+.2f} | "
              f"{C['trop_nights_mem']:.1f} ({C['trop_nights_tgt']:.1f}) | {C['pr_daily_q999'][0]:.1f} ({C['pr_daily_q999'][1]:.1f}) | "
              f"{C['wet_spell_h'][0]:.2f} ({C['wet_spell_h'][1]:.2f}) | {C['tas_var5_10']:.2f} | {C['pr_var5_10']:.2f} |")
md.append("\nhourly change = rms hour-to-hour change of members / of target (1 = right); var 5-10 km = member / target variance at 5-10 km scales.\n")
md.append("## C. Night UHI 03 UTC, jja20, 15 cities (city - rural tas, K)\n")
md.append("| model | MAE vs target | mean bias | mean member UHI | mean target UHI | mean input UHI |")
md.append("|---|---|---|---|---|---|")
for lab, tag, uk in ROWS + [(l, t, u) for l, t, u, _ in AR_ROWS if u]:
    S = U["sets"].get(uk)
    if not S: continue
    e = [S[c]["mem"] - S[c]["target"] for c in S]
    row = dict(mae=sum(abs(x) for x in e) / len(e), bias=sum(e) / len(e), mem=sum(S[c]["mem"] for c in S) / len(S),
               target=sum(S[c]["target"] for c in S) / len(S), input=sum(S[c]["input"] for c in S) / len(S), cities=S)
    out.setdefault(lab, dict(tag=tag))["uhi"] = row
    md.append(f"| {lab} | {row['mae']:.2f} | {row['bias']:+.2f} | {row['mem']:.2f} | {row['target']:.2f} | {row['input']:.2f} |")
cities = list(U.get("cities", {}).keys())
uh = [(lab, U["sets"][uk]) for lab, _, uk in ROWS + [(l, t, u) for l, t, u, _ in AR_ROWS if u] if uk in U["sets"]]
md.append("\nPer city: member UHI minus target UHI (K); target UHI in the last column\n")
md.append("| city | " + " | ".join(l for l, _ in uh) + " | target |")
md.append("|---|" + "---|" * (len(uh) + 1))
for c in cities:
    md.append(f"| {c} | " + " | ".join(f"{S[c]['mem'] - S[c]['target']:+.2f}" if c in S else "-" for _, S in uh) +
              f" | {uh[0][1][c]['target']:.2f} |")
MS = load(f"{E}/../summary/member_saturation.json") or {}
md.append("\n## D. Humidity consistency of the members (script 29; targets on the same hours)\n")
md.append("| set | RH>1.02 members | RH>1.02 target y | RH>1.02 drift-free y_df | RH>1.10 members | dry rain members | dry rain y | dry rain y_df |")
md.append("|---|---|---|---|---|---|---|---|")
NM = {"diff6c_imf_df_x_parent": "imf drift-free", "diff6b_x_parent": "dif_imf", "diff6c_pmf_tebfix_on_x_parent": "pmf control on EUR-12"}
for k, o in MS.items():
    t, l = k.split("/"); m, y, d = o["members"], o["y"], o["y_df"]
    md.append(f"| {NM.get(t, t)} / {l} | {100*m['frac_RH_gt_1p02']:.2f} % | {100*y['frac_RH_gt_1p02']:.2f} % | {100*d['frac_RH_gt_1p02']:.2f} % | "
              f"{100*m['frac_RH_gt_1p10']:.3f} % | {100*m['frac_dry_rain_RH_lt_0p7']:.1f} % | {100*y['frac_dry_rain_RH_lt_0p7']:.1f} % | {100*d['frac_dry_rain_RH_lt_0p7']:.1f} % |")
md.append("\ndry rain = share of rain pixel-hours (>= 1 mm/h) with RH < 0.7. Sets: jja20 = 2022-07-23..08-05 hourly, 5 members; even20 / fin_ep20 = even months 2022, 252 h, 4 members; _ar6 = AR(1) sampling.\n")
open(f"{E}/compare_6c.md", "w").write("\n".join(md) + "\n"); json.dump(out, open(f"{E}/compare_6c.json", "w"), indent=1)
print("\n".join(md))
