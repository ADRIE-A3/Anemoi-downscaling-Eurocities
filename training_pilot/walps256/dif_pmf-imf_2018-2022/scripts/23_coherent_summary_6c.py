# 23_coherent_summary_6c.py -- compact table of the time-coherent sampling variants (reads eval/baseline_6b/<tag>/<set>/results.npz + summary.json)
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/23_coherent_summary_6c.py ; run: bash ../../../env/containers/run.sh python scripts/23_coherent_summary_6c.py <tag> <set1,set2,...>
# writes eval/baseline_6b/coherent_summary_<tag>.json. v1 2026-12-01 (v1 first run divided tropical nights by the member count twice; fixed).
# v2 2026-12-02: merges into the existing json (sets from earlier calls are kept), so the TEB-fixed sets (jja20_tf) can be added.

import numpy as np, json, sys, os
E="/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/eval/baseline_6b"
tag=sys.argv[1]; sets=sys.argv[2].split(",")
OJ=f"{E}/coherent_summary_{tag}.json"
out=json.load(open(OJ)) if os.path.exists(OJ) else {}   # v2: merge
new=[]
for s in sets:
    z=np.load(f"{E}/{tag}/{s}/results.npz"); S=json.load(open(f"{E}/{tag}/{s}/summary.json"))["variables"]
    o={}
    for v in ("huss","psl","tas","uas","pr"):
        dm,dt=z[f"{v}__dchg_mem"],z[f"{v}__dchg_target"]
        o[f"{v}_hchg"]=float(np.sqrt((dm**2).mean())/np.sqrt((dt**2).mean()))
        o[f"{v}_crps"]=S[v]["crps"]; o[f"{v}_ss"]=S[v]["spread_skill"]
        pm,pt=z[f"{v}__psd_mem"],z[f"{v}__psd_target"]; o[f"{v}_var5_10"]=float(pm[64:128].sum()/pt[64:128].sum())
        if f"{v}__imprint_ratio" in z.files: o[f"{v}_imprint"]=float(z[f"{v}__imprint_ratio"])
    for v in ("tas","huss"):
        for k in (1,6,24):
            key=f"{v}__lag{k}_mem" if k>1 else f"{v}__lag1_mem"
            o[f"{v}_lag{k}"]=(float(np.nanmean(z[key])), float(np.nanmean(z[key.replace('_mem','_target')]))) if key in z.files else None
    dmin_m,dmin_t=z["tas__dmin_mem"],z["tas__dmin_target"]; dmax_m,dmax_t=z["tas__dmax_mem"],z["tas__dmax_target"]
    o["Tmin_bias"]=float(dmin_m.mean()-dmin_t.mean()); o["Tmax_bias"]=float(dmax_m.mean()-dmax_t.mean())
    o["trop_nights_mem"]=float((dmin_m>293.15).sum(0).mean()); o["trop_nights_tgt"]=float((dmin_t>293.15).sum(0).mean())
    ds_m,ds_t=z["pr__dsum_mem"],z["pr__dsum_target"]
    o["pr_daily_q999"]=(float(np.quantile(ds_m,0.999)),float(np.quantile(ds_t,0.999)))
    o["wet_spell_h"]=(float(z["pr__spell_wethours_mem"].sum()/z["pr__spell_n_mem"].sum()), float(z["pr__spell_wethours_target"].sum()/z["pr__spell_n_target"].sum()))
    out[s]=o; new.append(s)
json.dump(out, open(OJ,"w"), indent=1)
for s in new:
    o=out[s]
    print(s, json.dumps(o))
