#!/usr/bin/env python3
"""
24_uhi_summary_6c.py -- city/rural summary of 6c sample sets: night UHI at 03 UTC and tropical nights per city (D6b-13 masks)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/24_uhi_summary_6c.py
Run  : ANEMOI_EXTRA_BINDS=<tebfix image>:/walps256_sqsh:image-src=/ bash ../../../env/containers/run.sh python scripts/24_uhi_summary_6c.py <tag/set> [<tag/set> ...]
Reads eval/baseline_6b/<tag>/<set>/results.npz (14_evaluate_6b.py). Night UHI = mean over 03 UTC hours of (city mean - rural mean) of tas,
from the region sums regmean_* / region_counts; also for the bilinear input (bil) to split UHI into the part already in the input and the
part the model adds. Tropical nights = number of days with Tmin > 20 C per pixel, averaged over the city / rural pixels (members averaged).
City and rural masks are rebuilt exactly as in 14_evaluate_6b.py (D6b-13) from the f zarr statics (sfturf, orog, land_fraction_nolakes).
Writes eval/baseline_6b/uhi_summary_6c.json (appends/overwrites entries per tag/set). v1 2026-12-02.
"""
import json, os, sys
import numpy as np
E = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/eval/baseline_6b"
CITIES = {"milan": (45.464, 9.190), "turin": (45.070, 7.687), "lyon": (45.764, 4.836), "marseille": (43.296, 5.370)}
from anemoi.datasets import open_dataset
f_ = open_dataset("/walps256_sqsh/eurocities-f-walps256-2018-2022-tebfix.zarr")
zd = f_.dates.astype("datetime64[s]"); i0 = int(np.where(zd == np.datetime64("2022-07-01T00:00:00"))[0][0])
st = {n: np.asarray(f_[i0])[list(f_.variables).index(n), 0, :] for n in ("sfturf", "orog", "land_fraction_nolakes")}
out = json.load(open(f"{E}/uhi_summary_6c.json")) if os.path.exists(f"{E}/uhi_summary_6c.json") else {}
for ts in sys.argv[1:]:
    z = np.load(f"{E}/{ts}/results.npz"); lat, lon = z["lat"], z["lon"]
    RN = list(z["regions"]); cnt = z["region_counts"]; dates = z["dates"].astype("datetime64[h]"); hod = dates.astype(int) % 24
    n3 = hod == 3
    res = {}
    for c, (la, lo) in CITIES.items():
        dk = 6371.0 * np.hypot(np.radians(lat - la), np.radians(lon - lo) * np.cos(np.radians(la)))
        city = (dk <= 12) & (st["sfturf"] >= 30); oc = float(np.median(st["orog"][city]))
        for rmax, dz in ((40, 150), (50, 250), (60, 400)):
            rural = (dk >= 15) & (dk <= rmax) & (st["sfturf"] < 5) & (st["land_fraction_nolakes"] > 50) & (np.abs(st["orog"] - oc) <= dz)
            if rural.sum() >= 50: break
        ic, ir = RN.index(f"city_{c}"), RN.index(f"rural_{c}")
        assert cnt[ic] == city.sum() and cnt[ir] == rural.sum(), f"mask mismatch {c}"
        u = {}
        for k in ("target", "bil", "det"):
            rm = z[f"tas__regmean_{k}"]; u[k] = float((rm[n3, ic] / cnt[ic] - rm[n3, ir] / cnt[ir]).mean())
        rm = z["tas__regmean_mem"]; u["mem"] = float((rm[n3, :, ic] / cnt[ic] - rm[n3, :, ir] / cnt[ir]).mean())
        tn = {}
        if "tas__dmin_target" in z.files:
            dt_, dm_ = z["tas__dmin_target"], z["tas__dmin_mem"]
            for nm, msk in (("city", city), ("rural", rural)):
                tn[f"{nm}_target"] = float((dt_[:, msk] > 293.15).sum(0).mean()); tn[f"{nm}_mem"] = float((dm_[:, :, msk] > 293.15).sum(0).mean())
            tn["tmin_city_bias"] = float(dm_[:, :, city].mean() - dt_[:, city].mean()); tn["tmin_rural_bias"] = float(dm_[:, :, rural].mean() - dt_[:, rural].mean())
        res[c] = dict(night_uhi_03utc=u, tropical_nights=tn)
    out[ts] = res
    print(ts); [print("  ", c, {k: round(v, 2) for k, v in r_["night_uhi_03utc"].items()}, {k: round(v, 2) for k, v in r_["tropical_nights"].items()}) for c, r_ in res.items()]
json.dump(out, open(f"{E}/uhi_summary_6c.json", "w"), indent=1)
