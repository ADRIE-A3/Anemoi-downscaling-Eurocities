#!/usr/bin/env python3
"""
09_region_figures.py -- figures for the per-region part of the 6a evaluation (where the masks are, and the scores per region).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/09_region_figures.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
       bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python scripts/09_region_figures.py [label]
       (login node, ~20 s; after slurm/eval_6a.sbatch v2 for both tags; reads no zarr data)
HOW THE MASKS ARE USED IN THE EVALUATION (scripts/07_evaluate_6a.py)
  The masks are built once from the static fields of the f zarr (fractions in percent): sea = sea_fraction >= 50;
  coast = land within 10 km (4 px) of sea; city = sfturf >= 30; suburban = 10 <= sfturf < 30; mountain = orog >= 1000 m;
  rural_lowland = land, orog < 500 m, sfturf < 5, not coast; edge bands = distance to the walps256 border.
  The regions OVERLAP (a coastal city counts as city and as coast). For every hour and variable the squared error,
  error, daily Tmax/Tmin, wet hours, |grad f| and hour-to-hour change are summed over the pixels of each mask, so every
  regional number is a mean over exactly the pixels of that mask and all 8,759 hours of 2022 (corrupt huss pixel-hours
  excluded). Seasons are computed for the whole domain only.
INPUTS  eval/<tag>/<label>/eval.json and region_masks.npz for det6a_x_perfect and det6a_x_parent
OUTPUT  eval/regions_6a/{region_definitions,region_rmse_ratio,region_tmax_tmin,region_pr,region_pr_cells,region_sharpness,edge_bands}.png
        (v2 2026-11-28: legends moved off the data, end labels spread, edge-band title shortened, rain-cell figure added)
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
LAB = sys.argv[1] if len(sys.argv) > 1 else "inference-last"
TAGS = {"det6a_x_perfect": "x_perfect (coarsened 2.5 km)", "det6a_x_parent": "x_parent (EUR-12 run)"}
TC = {"det6a_x_perfect": "#0072b2", "det6a_x_parent": "#d55e00"}
OUT = f"{RD}/eval/regions_6a"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "figure.titlesize": 10, "axes.titlelocation": "left"})
E = {t: json.load(open(f"{RD}/eval/{t}/{LAB}/eval.json")) for t in TAGS}
Z = np.load(f"{RD}/eval/det6a_x_perfect/{LAB}/region_masks.npz")
lat = Z["lat"].reshape(256, 256)
flip = lat[0, 0] < lat[-1, 0]
img = lambda q: (q.reshape(256, 256)[::-1] if flip else q.reshape(256, 256))
assert img(Z["lat"])[0].mean() > img(Z["lat"])[-1].mean(), "north must be up"
EXT = [0, 640, 0, 640]
REG = ["all", "sea", "coast", "rural_lowland", "suburban", "city", "mountain"]
RLAB = {"all": "whole domain", "sea": "sea", "coast": "coast (<= 10 km)", "rural_lowland": "rural lowland", "suburban": "suburban",
        "city": "city", "mountain": "mountain (>= 1000 m)"}
EDG = ["edge_0-10km", "edge_10-25km", "edge_25-50km", "edge_50-100km", "edge_100-infkm"]
ELAB = ["0-10", "10-25", "25-50", "50-100", ">= 100"]
VARS = ["tas", "psl", "uas", "vas", "huss", "pr"]
cnt = E["det6a_x_perfect"]["region_counts"]
mask = {k: Z[f"mask_{k}"] for k in REG[1:] + EDG}

# ---- 1. region definitions (display priority for overlapping masks: city > suburban > coast > mountain > rural > sea)
cls = np.zeros(65536, int)          # 0 = other land
order = [("sea", 1), ("rural_lowland", 2), ("mountain", 3), ("coast", 4), ("suburban", 5), ("city", 6)]
for k, c in order:
    cls[mask[k]] = c
cols = ["#d9d9d9", "#a6cee3", "#b2df8a", "#8c6d31", "#1f78b4", "#fdbf6f", "#e31a1c"]
names = ["other land (in 'whole domain' only)", "sea", "rural lowland", "mountain (>= 1000 m)", "coast (<= 10 km)", "suburban", "city"]
keys = [None, "sea", "rural_lowland", "mountain", "coast", "suburban", "city"]
fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
ax[0].imshow(img(cls), cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(-0.5, 7.5), 7), extent=EXT, interpolation="nearest")
ax[0].legend(handles=[Patch(color=c, label=n + (f": {cnt[k]} px" if k else "")) for c, n, k in zip(cols, names, keys)],
             loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
ax[0].set_title("Evaluation regions (overlaps drawn with priority city > suburban > coast > mountain)")
ax[0].set_xlabel("x [km]"); ax[0].set_ylabel("y [km]")
ecls = np.zeros(65536, int)
for i, k in enumerate(EDG): ecls[mask[k]] = i
im = ax[1].imshow(img(ecls), cmap=ListedColormap(plt.cm.viridis(np.linspace(0.1, 0.95, 5))), norm=BoundaryNorm(np.arange(-0.5, 5.5), 5),
                  extent=EXT, interpolation="nearest")
cb = plt.colorbar(im, ax=ax[1], ticks=range(5), fraction=0.046); cb.ax.set_yticklabels(ELAB); cb.set_label("distance to the walps256 border [km]")
ax[1].set_title("Edge-distance bands")
ax[1].text(0, -0.13, "pixels per band: " + ", ".join(f"{l} km: {cnt[k]}" for l, k in zip(ELAB, EDG)), transform=ax[1].transAxes, fontsize=7)
ax[1].set_xlabel("x [km]")
fig.suptitle("walps256 (256 x 256 px at 2.5 km): masks used to split the 6a scores. Masks overlap in the scores; "
             "thresholds: sea_fraction >= 50 %, sfturf >= 30 % (city), 10-30 % (suburban), rural: orog < 500 m and sfturf < 5 %",
             x=0.01, ha="left", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/region_definitions.png", dpi=110); plt.close(fig)

# ---- 2. RMSE ratio per region, both inputs
def reg_rows(t, key="region"):
    return {(r["var"], r["region"]): r for r in E[t][key]} | {(r["var"], "all"): r for r in E[t]["overall"]}
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for axx, v in zip(ax.ravel(), VARS):
    for j, t in enumerate(TAGS):
        rr = reg_rows(t)
        y = np.arange(len(REG)) + (j - 0.5) * 0.25
        x = [rr[(v, k)]["ratio"] for k in REG]
        axx.hlines(y, 0, x, color=TC[t], lw=1)
        axx.plot(x, y, "o", color=TC[t], ms=6, label=TAGS[t])
        for xi, yi in zip(x, y): axx.text(xi + 0.015, yi, f"{xi:.2f}", va="center", fontsize=7, color=TC[t])
    axx.axvline(1, c="black", lw=0.8); axx.set_xlim(0, 1.15)
    axx.set_yticks(range(len(REG))); axx.set_yticklabels([RLAB[k] for k in REG]); axx.invert_yaxis()
    u = E["det6a_x_perfect"]["overall"][[r["var"] for r in E["det6a_x_perfect"]["overall"]].index(v)]["unit"]
    axx.set_title(f"{v}: RMSE emulator / RMSE bilinear  (1 = no gain; lower = better)")
    if v in ("huss", "pr", "vas"): axx.set_xlabel("RMSE ratio [-]")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Gain over bilinear interpolation per region, 2022 (8,759 h; regions overlap; whole-domain value on top)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/region_rmse_ratio.png", dpi=110); plt.close(fig)

# ---- 3. daily Tmax / Tmin per region (urban-rural relevance)
ex = {t: {(r["metric"], r["region"], r["field"]): r for r in E[t]["extremes"]} for t in TAGS}
fig, ax = plt.subplots(1, 4, figsize=(17, 4.8), sharey=True)
for col, (met, q) in enumerate([("daily_Tmax", "rmse"), ("daily_Tmax", "bias"), ("daily_Tmin", "rmse"), ("daily_Tmin", "bias")]):
    axx = ax[col]
    for j, t in enumerate(TAGS):
        for fld, mk in (("emu", "o"), ("bil", "s")):
            y = np.arange(len(REG)) + (j - 0.5) * 0.3 + (0.08 if fld == "bil" else -0.08)
            x = [ex[t][(met, k, fld)][q] for k in REG]
            axx.plot(x, y, mk, color=TC[t], ms=6, mfc=TC[t] if fld == "emu" else "white",
                     label=f"{'emulator' if fld == 'emu' else 'bilinear'}, {TAGS[t]}" if col == 0 else None)
    if q == "bias": axx.axvline(0, c="black", lw=0.8)
    axx.set_yticks(range(len(REG))); axx.set_yticklabels([RLAB[k] for k in REG]); axx.invert_yaxis()
    axx.set_xlabel(f"{'RMSE' if q == 'rmse' else 'mean bias (model - target)'} [K]")
    axx.set_title(f"{met.replace('_', ' ')} {('RMSE (lower = better)' if q == 'rmse' else 'bias (0 = unbiased)')}")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Daily maximum and minimum 2 m temperature per region, 2022 (UTC days; filled = emulator, open = bilinear)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/region_tmax_tmin.png", dpi=110); plt.close(fig)

# ---- 4. precipitation occurrence and intensity per region
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for col, (met, sc, xl) in enumerate([("wet_hour_freq", 100, "wet hours (pr > 0.1 mm/h) [% of hours]"), ("wet_hour_mean_mm_h", 1, "mean pr in wet hours [mm/h]")]):
    axx = ax[col]
    y0 = np.arange(len(REG))
    axx.plot([ex["det6a_x_perfect"][(met, k, "target")]["value"] * sc for k in REG], y0, "D", color="black", ms=7, label="target (ALARO 2.5 km)")
    for j, t in enumerate(TAGS):
        for fld, mk in (("emu", "o"), ("bil", "s")):
            y = y0 + (j - 0.5) * 0.3 + (0.08 if fld == "bil" else -0.08)
            axx.plot([ex[t][(met, k, fld)]["value"] * sc for k in REG], y, mk, color=TC[t], ms=6, mfc=TC[t] if fld == "emu" else "white",
                     label=f"{'emulator' if fld == 'emu' else 'bilinear'}, {TAGS[t]}")
    axx.set_yticks(y0); axx.set_yticklabels([RLAB[k] for k in REG]); axx.invert_yaxis(); axx.set_xlabel(xl)
    axx.set_title(("How often it rains" if col == 0 else "How hard it rains when it rains") + " (closer to the black diamond = better)")
ax[1].legend(frameon=False, loc="lower right", fontsize=7)
fig.suptitle("Precipitation occurrence and intensity per region, 2022 (the drizzle effect: too many wet hours, too little rain per hour)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/region_pr.png", dpi=110); plt.close(fig)

# ---- 4b. rain cells (connected areas with pr >= 1 mm/h): number per hour and mean area, both inputs
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
lab3 = ["target (ALARO 2.5 km)"] + [f"emulator, {TAGS[t]}" for t in TAGS] + [f"bilinear, {TAGS[t]}" for t in TAGS]
cel = [E["det6a_x_perfect"]["pr_cells"]["target"]] + [E[t]["pr_cells"]["emu"] for t in TAGS] + [E[t]["pr_cells"]["bil"] for t in TAGS]
colr = ["black", TC["det6a_x_perfect"], TC["det6a_x_parent"], "white", "white"]
edge = ["black", TC["det6a_x_perfect"], TC["det6a_x_parent"], TC["det6a_x_perfect"], TC["det6a_x_parent"]]
for axx, key, xl in ((ax[0], "cells_per_hour", "rain cells per hour [-]"), (ax[1], "mean_cell_area_km2", "mean area of a rain cell [km²]")):
    vals = [c[key] for c in cel]
    axx.barh(range(5), vals, color=colr, edgecolor=edge, linewidth=1.5)
    for i, v_ in enumerate(vals): axx.text(v_, i, f" {v_:.0f}" if v_ >= 10 else f" {v_:.1f}", va="center", fontsize=7)
    axx.set_yticks(range(5)); axx.set_yticklabels(lab3 if axx is ax[0] else []); axx.invert_yaxis(); axx.set_xlabel(xl)
    axx.margins(x=0.15)
ax[0].set_title("How many separate rain cells (closer to target = better)"); ax[1].set_title("How large each rain cell is")
fig.suptitle("Rain cells = connected areas (8 neighbours) with pr >= 1 mm/h, counted every hour of 2022: smoothing gives fewer, larger cells", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/region_pr_cells.png", dpi=110); plt.close(fig)

# ---- 5. sharpness per region (gradient ratio)
sh = {t: {(r["var"], r["field"]): r for r in E[t]["sharpness"]} for t in TAGS}
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
xs = np.arange(len(VARS))
for j, t in enumerate(TAGS):
    for k_, k in enumerate(["all", "city", "mountain", "coast"]):
        vals = [sh[t][(v, "emu")][f"grad_ratio_{k}"] for v in VARS]
        ax.plot(xs + (j - 0.5) * 0.36 + (k_ - 1.5) * 0.07, vals, ["o", "^", "s", "D"][k_], color=TC[t], ms=6,
                label=f"{TAGS[t]}, {RLAB[k]}")
ax.axhline(1, c="black", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels(VARS); ax.set_ylim(0, 1.15)
ax.set_ylabel("mean |gradient| emulator / target [-]  (1 = as sharp as the target)")
ax.set_title("Sharpness of the emulator fields per region (gradient ratio; < 1 = smoothed)")
ax.legend(frameon=False, ncol=2, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/region_sharpness.png", dpi=110); plt.close(fig)

# ---- 6. edge bands
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for axx, t in zip(ax, TAGS):
    ed = {(r["var"], r["region"]): r["ratio"] for r in E[t]["edge"]}
    ends = []
    for v, c in zip(VARS, ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"]):
        vals = [ed[(v, k)] for k in EDG]
        axx.plot(range(5), vals, "-o", color=c, ms=4); ends.append([vals[-1], v, c])
    ends.sort(); gap = 0.035                                   # minimum vertical distance between end labels
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for yv, v, c in ends:
        axx.text(4.1, yv, v, color=c, va="center", fontsize=8)
    axx.axhline(1, c="black", lw=0.8); axx.set_xticks(range(5)); axx.set_xticklabels(ELAB); axx.set_xlim(-0.2, 4.6)
    axx.set_xlabel("distance to the walps256 border [km]"); axx.set_title(f"{TAGS[t]}: RMSE ratio emulator / bilinear vs edge distance")
ax[0].set_ylabel("RMSE ratio [-] (lower = better)")
fig.suptitle("Border effect: is the emulator worse near the edge of the training domain? (2022)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/edge_bands.png", dpi=110); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
