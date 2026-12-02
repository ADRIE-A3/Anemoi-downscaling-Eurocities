#!/usr/bin/env python3
"""
25_uhi_cities_6c.py -- night UHI (03 UTC, city mean - rural mean of tas) for MORE cities, from the stored members of 6c sample sets
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022/scripts/25_uhi_cities_6c.py
Run  : (login node, in the container, TEB-fixed image at /walps256_sqsh and the city-free image at /cityfree_sqsh)
       bash ../../../containers/run.sh python scripts/25_uhi_cities_6c.py <tag>/<label>=<input zarr rel. to /walps256_sqsh> ...
WHY  14_evaluate_6b.py keeps region sums only for Milan, Turin, Lyon, Marseille; the user asked for smaller cities, where the 12.5 km
     input (EUR-12) carries even less urban signal. City / rural masks follow D6b-13 exactly (city = sfturf >= 30 % within 12 km of the
     centre; rural = 15-40 km ring, sfturf < 5 %, land > 50 %, |orog - city median| <= 150 m; relaxed to 50 km/250 m, 60 km/400 m
     only if < 50 rural pixels); cities with fewer than 5 city pixels are skipped.
WHAT per set: UHI of the target (TEB-fixed EUROCITIES), of the bilinear input M.x ('input') and of the members (mean over members),
     averaged over the 03 UTC hours of the set; plus the city's urban size: number of city pixels and the mean sfturf (%) within
     6.25 km of the centre (about one 12.5 km input cell). Writes eval/baseline_6b/uhi_cities_6c.json. v1 2026-12-02; v2: merges into the existing json (sets of earlier calls are kept).
"""
import glob, json, sys
import numpy as np, scipy.sparse as sp
from anemoi.datasets import open_dataset
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022"
SIDE = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256"
SQ = "/walps256_sqsh"
CITIES = {"milan": (45.464, 9.190), "turin": (45.070, 7.687), "lyon": (45.764, 4.836), "marseille": (43.296, 5.370),
          "genoa": (44.407, 8.934), "zurich": (47.377, 8.540), "geneva": (46.204, 6.143), "nice": (43.710, 7.262),
          "grenoble": (45.188, 5.724), "bergamo": (45.698, 9.677), "brescia": (45.541, 10.211), "verona": (45.438, 10.992),
          "bern": (46.948, 7.447), "toulon": (43.124, 5.928), "avignon": (43.949, 4.806), "novara": (45.446, 8.622)}
y = open_dataset(f"{SQ}/eurocities-y-walps256-2018-2022-tebfix.zarr"); f_ = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022-tebfix.zarr")
zd = y.dates.astype("datetime64[s]"); i0 = int(np.where(zd == np.datetime64("2022-07-01T00:00:00"))[0][0])
st = {n: np.asarray(f_[i0])[list(f_.variables).index(n), 0, :] for n in ("sfturf", "orog", "land_fraction_nolakes")}
G = np.load(f"{SIDE}/grids.npz"); lat, lon = G["fine_lat"].ravel(), G["fine_lon"].ravel()
A = sp.load_npz(f"{SIDE}/interp_x_to_y.npz").tocsr(); IT = list(y.variables).index("tas")
masks = {}
for c, (la, lo) in CITIES.items():
    dk = 6371.0 * np.hypot(np.radians(lat - la), np.radians(lon - lo) * np.cos(np.radians(la)))
    city = (dk <= 12) & (st["sfturf"] >= 30)
    if city.sum() < 5: print(f"skip {c}: {int(city.sum())} city pixels"); continue
    oc = float(np.median(st["orog"][city]))
    for rmax, dz in ((40, 150), (50, 250), (60, 400)):
        rural = (dk >= 15) & (dk <= rmax) & (st["sfturf"] < 5) & (st["land_fraction_nolakes"] > 50) & (np.abs(st["orog"] - oc) <= dz)
        if rural.sum() >= 50: break
    masks[c] = (city, rural, dict(n_city=int(city.sum()), n_rural=int(rural.sum()), ring_km=rmax, dz_m=dz,
                                  sfturf_cell=float(st["sfturf"][dk <= 6.25].mean()), sfturf_city=float(st["sfturf"][city].mean())))
import os
OJ = f"{RD}/eval/baseline_6b/uhi_cities_6c.json"
out = json.load(open(OJ)) if os.path.exists(OJ) else {"sets": {}}   # v2: merge, earlier sets are kept
out["cities"] = {c: m[2] for c, m in masks.items()}
for arg in sys.argv[1:]:
    ts, xz = arg.split("=")
    js = sorted(glob.glob(f"{RD}/inference/{ts}/samples_r*.json"), key=lambda p: int(p.split("_r")[-1][:-5]))
    x = open_dataset(f"{SQ}/{xz}"); IX = list(x.variables).index("tas")
    acc = {c: dict(target=[], input=[], mem=[]) for c in masks}
    for p in js:
        j = json.load(open(p)); S = np.load(p.replace(".json", ".npy"), mmap_mode="r")
        for k, (zi, d) in enumerate(zip(j["zarr_index"], j["dates"])):
            if not d.endswith("T03:00:00"): continue
            t = np.asarray(y[zi])[IT, 0, :]; b = A @ np.asarray(x[zi])[IX, 0, :].astype(np.float64); e = np.asarray(S[k, :, 3, :])   # var order huss pr psl tas uas vas
            for c, (city, rural, _) in masks.items():
                acc[c]["target"].append(t[city].mean() - t[rural].mean()); acc[c]["input"].append(b[city].mean() - b[rural].mean())
                acc[c]["mem"].append(float((e[:, city].mean(1) - e[:, rural].mean(1)).mean()))
    out["sets"][ts] = {c: {k: float(np.mean(v)) for k, v in a.items()} | {"n_hours": len(a["target"])} for c, a in acc.items()}
    print(ts, xz)
    for c, r in out["sets"][ts].items():
        print(f"   {c:10s} target {r['target']:.2f} input {r['input']:.2f} mem {r['mem']:.2f}  (n {r['n_hours']}, city px {masks[c][2]['n_city']}, cell sfturf {masks[c][2]['sfturf_cell']:.0f}%)")
json.dump(out, open(f"{RD}/eval/baseline_6b/uhi_cities_6c.json", "w"), indent=1)
