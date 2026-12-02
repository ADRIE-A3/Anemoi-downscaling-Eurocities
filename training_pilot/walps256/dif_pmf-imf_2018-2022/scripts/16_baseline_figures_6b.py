#!/usr/bin/env python3
"""
16_baseline_figures_6b.py (v5) -- figures + metrics table of the 6b baseline report (dif_pmf = 6b-1 diff6b_x_perfect, dif_imf = 6b-2 diff6b_x_parent).
Naming (v5, user convention 2026-12-01): pmf / imf = perfect / imperfect model framework (trained on coarsened EUROCITIES /
on EUR-12), det = deterministic (6a), dif = diffusion (6b), memb = member, bil = bilinear interpolation of the input.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/16_baseline_figures_6b.py
Run  : login node, ~1-3 min:  bash ../../../env/containers/run.sh python scripts/16_baseline_figures_6b.py [--part A|B|all]
INPUTS eval/baseline_6b/<run>/even/results.npz   (Part A: even months 2022, 252 h, 4 members, epoch 20; 14_evaluate_6b.py)
       eval/baseline_6b/<run>/blocks/results.npz, .../jja20/results.npz   (Part B: four 14-day blocks, every hour, 5 members)
       eval/<run>/select_metrics.csv   (per-epoch scores of the epoch selection, 13_select_epoch_6b.py)
OUTPUT eval/baseline_6b/figures/FNN_<name>.png (+ _preview.jpg, ~1000 px wide, for download) and
       eval/baseline_6b/baseline_6b_metrics.csv (every number shown in the figures, one row per run/set/var/region/metric)
Conventions: units on every axis and colour bar, maps north up with km from the SW corner of walps256 (row 0 = south),
       ratio maps centred on 1, pmf = blue / solid, imf = orange / dashed, det = grey, bil = light grey.
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
EB = f"{RD}/eval/baseline_6b"; FD = f"{EB}/figures"; os.makedirs(FD, exist_ok=True)
RUNS = {"diff6b_x_perfect": dict(lab="dif_pmf", fw="pmf", c="tab:blue", ls="-"), "diff6b_x_parent": dict(lab="dif_imf", fw="imf", c="tab:orange", ls="--")}
def NM(r, k):
    """legend name of field k (target / mem / det / bil) of run r, naming convention v5"""
    if k == "target":
        return "target"
    fw = RUNS[r]["fw"]
    return {"mem": f"dif_{fw} memb", "det": f"det_{fw}", "bil": f"bil_{fw}"}[k]
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
DUNIT = dict(huss="g/kg", pr="mm/h", psl="Pa", tas="K", uas="m/s", vas="m/s")
LONG = dict(huss="2 m specific humidity", pr="precipitation", psl="mean sea-level pressure", tas="2 m temperature",
            uas="10 m wind (W-E)", vas="10 m wind (S-N)")
REG = ["all", "city", "suburban", "rural_lowland", "mountain", "coast", "sea"]
EDGE = ["edge_0-10km", "edge_10-25km", "edge_25-50km", "edge_50-100km", "edge_100-infkm"]
SEAS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.5, "figure.dpi": 100})
PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
ROWS = []

def load(run, s):
    p = f"{EB}/{run}/{s}/results.npz"
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None

def g(z, v, k):
    return z[f"{v}__{k}"]

def save(fig, name):
    p = f"{FD}/{name}.png"; fig.savefig(p, dpi=100); plt.close(fig)
    try:
        from PIL import Image
        im = Image.open(p).convert("RGB"); w, h = im.size; f_ = min(1.0, 1100 / w)
        im.resize((int(w * f_), int(h * f_)), Image.LANCZOS).save(p.replace(".png", "_preview.jpg"), quality=82)
    except Exception as ex:
        print("preview failed", ex)
    print("wrote", p)

def rows(run, s, v, region, metric, value):
    ROWS.append(dict(run=run, set=s, var=v, region=region, metric=metric, value=float(value)))

def reg_index(z, name):
    return list(map(str, z["regions"])).index(name)

def scores(z, v, ri=None, hsel=None):
    """CRPS etc. from the hour x region sums; ri = region index, hsel = boolean over hours."""
    M = int(z["members"])
    hs = slice(None) if hsel is None else hsel
    def s_(k):
        a = g(z, v, f"hr_{k}")[hs]
        return a[:, ri].sum() if ri is not None else a[:, 0].sum()
    n = s_("n")
    return dict(crps=s_("crps") / n, mae_det=s_("mae_det") / n, mae_bil=s_("mae_bil") / n, mae_mem1=s_("mae_mem1") / n,
                rmse_mean=np.sqrt(s_("se_mean") / n), rmse_det=np.sqrt(s_("se_det") / n), rmse_bil=np.sqrt(s_("se_bil") / n),
                ss=np.sqrt((M + 1) / M) * np.sqrt(s_("var_u") / n) / np.sqrt(s_("se_mean") / n),
                bias_mem=s_("bias_mem") / n, bias_det=s_("bias_det") / n)

def kmaxes(ax):
    ax.set_xlabel("x [km from SW corner]"); ax.set_ylabel("y [km, north up]")

def coast(ax, z):
    sea = np.load(glob.glob(f"{RD}/../det_pmf-imf_2018-2022/eval/det6a_x_perfect/inference-last/region_masks.npz")[0])["mask_sea"].reshape(256, 256)
    ax.contour(np.linspace(1.25, 638.75, 256), np.linspace(1.25, 638.75, 256), sea.astype(float), [0.5], colors="k", linewidths=0.5)

# =============================================================== PART A (even months)
def part_a():
    Z = {r: load(r, "even") for r in RUNS}
    Z = {r: z for r, z in Z.items() if z is not None}
    if not Z:
        print("no Part A results yet"); return
    # ---- F01 epoch curves
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True, sharex=True)
    for j, r in enumerate(RUNS):
        p = f"{RD}/eval/{r}/select_metrics.csv"
        if not os.path.exists(p):
            continue
        T = list(csv.DictReader(open(p)))
        eps = sorted({int(t["label"][2:]) for t in T})
        for v in VARS:
            cr = [float(t["crps"]) / float(t["mae_det"]) for e in eps for t in T if t["label"] == f"ep{e:02d}" and t["var"] == v]
            ss = [float(t["spread_skill"]) for e in eps for t in T if t["label"] == f"ep{e:02d}" and t["var"] == v]
            ax[0, j].plot(eps, cr, "o-", ms=3, label=v); ax[1, j].plot(eps, ss, "o-", ms=3, label=v)
            for e, c_, s_ in zip(eps, cr, ss):
                rows(r, "select", v, "all", f"crps_over_mae6a_ep{e:02d}", c_); rows(r, "select", v, "all", f"spread_skill_ep{e:02d}", s_)
        ax[0, j].set_title(f"{RUNS[r]['lab']}: CRPS dif / MAE det (selection set, 256 h, 4 memb)")
        ax[1, j].set_title(f"{RUNS[r]['lab']}: spread-skill ratio")
        ax[0, j].set_yscale("log"); ax[0, j].set_ylim(0.5, 3.2)
        ax[0, j].set_yticks([0.5, 0.6, 0.7, 0.8, 1, 1.5, 2, 3]); ax[0, j].set_yticklabels(["0.5", "0.6", "0.7", "0.8", "1", "1.5", "2", "3"])
        for i in (0, 1):
            ax[i, j].axhline(1, color="k", lw=0.8, ls="--"); ax[i, j].grid(alpha=0.3); ax[i, j].legend(ncol=3)
        ax[0, j].set_ylabel("CRPS dif / MAE det [-] (log axis)"); ax[1, j].set_ylabel("spread-skill [-]"); ax[1, j].set_xlabel("epoch (1 epoch = 4,380 steps)")
    fig.suptitle("F01  Training length: scores per saved epoch (odd months of 2022); < 1 in the top row = the dif ensemble beats the det model of the same framework")
    save(fig, "F01_epoch_curves")
    # ---- F02 overall skill
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True, sharey=True)
    # v2 (2026-11-30): bilinear bar removed from the figure (user found it confusing); its ratio stays in the csv
    # (metric MAE_bilinear_/_MAE_6a) and in the report table. Values printed on the bars.
    metr = [("crps", "mae_det", "CRPS dif / MAE det"), ("rmse_mean", "rmse_det", "RMSE of dif ens. mean / RMSE det"),
            ("mae_mem1", "mae_det", "MAE of 1 dif memb / MAE det")]
    for j, (r, z) in enumerate(Z.items()):
        x = np.arange(6); w = 0.26
        for k, (a_, b_, lab) in enumerate(metr):
            vals = [scores(z, v)[a_] / scores(z, v)[b_] for v in VARS]
            bars = ax[j].bar(x + (k - 1) * w, vals, w, label=lab, color=["tab:green", "tab:purple", "0.6"][k])
            ax[j].bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
            for v, val in zip(VARS, vals):
                rows(r, "even", v, "all", {"crps": "CRPS_6b_/_MAE_6a", "rmse_mean": "RMSE_ens._mean_/_RMSE_6a", "mae_mem1": "MAE_1_member_/_MAE_6a"}[a_], val)   # v5: csv names unchanged
        for v in VARS:
            rows(r, "even", v, "all", "MAE_bilinear_/_MAE_6a", scores(z, v)["mae_bil"] / scores(z, v)["mae_det"])
        ax[j].axhline(1, color="k", lw=0.8); ax[j].set_xticks(x); ax[j].set_xticklabels([f"{v}\n[{DUNIT[v]}]" for v in VARS])
        ax[j].set_title(f"{RUNS[r]['lab']} (even months 2022, {len(z['dates'])} h, {int(z['members'])} members)"); ax[j].grid(axis="y", alpha=0.3)
        ax[j].set_ylabel("ratio to the det model of the same framework [-]"); ax[j].set_ylim(0, 1.65); ax[j].legend(fontsize=8, ncol=3, loc="upper center")
        for v in VARS:
            s = scores(z, v)
            for k_, val in s.items():
                rows(r, "even", v, "all", k_, val)
    fig.suptitle("F02  Overall skill relative to the det model of the same framework, same hours (< 1 = dif better than det)")
    save(fig, "F02_skill_summary")
    # ---- F03 regions (CRPS ratio + spread-skill), incl. edge bands
    fig, ax = plt.subplots(2, 2, figsize=(15, 7.5), constrained_layout=True)
    cols = REG + EDGE
    for j, (r, z) in enumerate(Z.items()):
        A1 = np.array([[scores(z, v, reg_index(z, c))["crps"] / scores(z, v, reg_index(z, c))["mae_det"] for c in cols] for v in VARS])
        A2 = np.array([[scores(z, v, reg_index(z, c))["ss"] for c in cols] for v in VARS])
        for A, a_, ttl, nrm, cm in ((A1, ax[0, j], "CRPS dif / MAE det", TwoSlopeNorm(1.0, 0.4, 1.6), "RdBu_r"),
                                     (A2, ax[1, j], "spread-skill ratio", TwoSlopeNorm(1.0, 0.4, 1.6), "PuOr_r")):
            im = a_.imshow(A, cmap=cm, norm=nrm, aspect="auto")
            for (i, k), val in np.ndenumerate(A):
                a_.text(k, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5)
            a_.set_xticks(range(len(cols))); a_.set_xticklabels([c.replace("edge_", "edge ").replace("-infkm", "+ km") for c in cols], rotation=35, ha="right")
            a_.set_yticks(range(6)); a_.set_yticklabels(VARS); a_.set_title(f"{RUNS[r]['lab']}: {ttl}\nregions (left 7 columns), distance from the domain edge (right 5)")
            fig.colorbar(im, ax=a_, label=f"{ttl} [-]", shrink=0.9)
        for vi, v in enumerate(VARS):
            for ci, c in enumerate(cols):
                rows(r, "even", v, c, "crps_over_mae6a", A1[vi, ci]); rows(r, "even", v, c, "spread_skill", A2[vi, ci])
    fig.suptitle("F03  Regional skill and calibration (even months). Regions overlap (a coastal city is city AND coast)")
    save(fig, "F03_regions")
    # ---- F04 seasons and hour of day
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    for j, (r, z) in enumerate(Z.items()):
        mon = np.array([int(d[5:7]) for d in z["dates"]]); hod = np.array([int(d[11:13]) for d in z["dates"]])
        for k_, (key, groups) in enumerate((("season", ["DJF", "MAM", "JJA", "SON"]), ("hour (UTC)", sorted(set(hod.tolist()))))):
            x = np.arange(len(groups)); w = 0.13
            for vi, v in enumerate(VARS):
                sel = [(np.array([SEAS[m] for m in mon]) == gg) if key == "season" else (hod == gg) for gg in groups]
                cr = [scores(z, v, hsel=s_)["crps"] / scores(z, v, hsel=s_)["mae_det"] for s_ in sel]
                ss = [scores(z, v, hsel=s_)["ss"] for s_ in sel]
                ax[k_, j].bar(x + (vi - 2.5) * w, cr, w, label=v)
                ax[k_, j].plot(x + (vi - 2.5) * w, ss, "k.", ms=5, label="spread-skill" if vi == 0 else None)
                for gg, c_, s_ in zip(groups, cr, ss):
                    rows(r, "even", v, f"{key}={gg}", "crps_over_mae6a", c_); rows(r, "even", v, f"{key}={gg}", "spread_skill", s_)
            ax[k_, j].axhline(1, color="k", lw=0.8); ax[k_, j].set_xticks(x); ax[k_, j].set_xticklabels([str(gg) for gg in groups])
            ax[k_, j].set_xlabel(key); ax[k_, j].set_ylabel("CRPS dif / MAE det (bars), spread-skill (dots) [-]")
            ax[k_, j].set_title(f"{RUNS[r]['lab']}: by {key}"); ax[k_, j].grid(axis="y", alpha=0.3); ax[k_, j].legend(ncol=4, fontsize=7.5)
    fig.suptitle("F04  Skill and calibration by season and by hour of the day (even months; only 00/06/12/18 UTC were sampled)")
    save(fig, "F04_seasons_hours")
    # ---- F05 rank histograms
    fig, ax = plt.subplots(2, 6, figsize=(18, 6), constrained_layout=True, sharey=True)
    for j, (r, z) in enumerate(Z.items()):
        M = int(z["members"])
        for vi, v in enumerate(VARS):
            for c_, rn in (("tab:gray", "all"), ("tab:red", "city"), ("tab:green", "mountain"), ("tab:blue", "sea")):
                h_ = g(z, v, "rank")[reg_index(z, rn)]; f_ = h_ / h_.sum() * (M + 1)
                ax[j, vi].plot(np.arange(M + 1) + 1, f_, "o-", color=c_, label=rn, ms=4)
                rows(r, "even", v, rn, "rank_hist_" + "_".join(f"{x_:.3f}" for x_ in f_), 0)
            ax[j, vi].axhline(1, color="k", lw=0.8, ls="--"); ax[j, vi].set_title(f"{RUNS[r]['lab']}: {v}")
            ax[j, vi].set_xlabel(f"rank of the target among {M} memb"); ax[j, vi].set_xticks(np.arange(M + 1) + 1)
        ax[j, 0].set_ylabel("relative frequency x (M+1) [-]\n(1 = flat = calibrated)"); ax[j, 0].legend()
    fig.suptitle("F05  Rank histograms: U-shape = too little spread (truth often outside the ensemble), hump = too much, slope = bias")
    save(fig, "F05_rank_histograms")
    # ---- F06 spread-error reliability
    fig, ax = plt.subplots(1, 6, figsize=(19, 3.8), constrained_layout=True)
    for vi, v in enumerate(VARS):
        mx = 0
        for r, z in Z.items():
            M = int(z["members"]); n = g(z, v, "rel_n"); ok = n > 0
            sp = np.sqrt((M + 1) / M * g(z, v, "rel_var")[ok] / n[ok]); er = np.sqrt(g(z, v, "rel_se")[ok] / n[ok])
            ax[vi].plot(sp, er, "o" + RUNS[r]["ls"], color=RUNS[r]["c"], label=RUNS[r]["lab"], ms=4); mx = max(mx, sp.max(), er.max())
        ax[vi].plot([0, mx], [0, mx], "k:", lw=0.8); ax[vi].set_title(f"{v}")
        ax[vi].set_xlabel(f"ensemble spread x sqrt((M+1)/M) [{DUNIT[v]}]"); ax[vi].set_ylabel(f"RMSE of ensemble mean [{DUNIT[v]}]"); ax[vi].grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle("F06  Spread-error reliability (10 spread bins): points on the diagonal = the spread predicts the error; above = over-confident")
    save(fig, "F06_reliability")
    # ---- F07 / F08 maps
    for fname, title, key in (("F07_maps_crps_ratio", "CRPS dif / MAE det per pixel (< 1 blue = dif better)", "crps"),
                              ("F08_maps_spread_skill", "spread-skill per pixel (< 1 = members too alike)", "ss")):
        fig, ax = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
        for j, (r, z) in enumerate(Z.items()):
            M = int(z["members"])
            for k, v in enumerate(["tas", "huss", "pr", "uas"]):
                n = np.maximum(g(z, v, "px_n"), 1)
                if key == "crps":
                    q = g(z, v, "px_crps") / np.maximum(g(z, v, "px_mae_det"), 1e-12)
                else:
                    q = np.sqrt((M + 1) / M) * np.sqrt(g(z, v, "px_var_u") / n) / np.maximum(np.sqrt(g(z, v, "px_se_mean") / n), 1e-12)
                im = ax[j, k].imshow(q.reshape(256, 256), origin="lower", extent=[0, 640, 0, 640], cmap="RdBu_r" if key == "crps" else "PuOr_r",
                                     norm=TwoSlopeNorm(1.0, 0.3, 1.7))
                coast(ax[j, k], z); kmaxes(ax[j, k]); ax[j, k].set_title(f"{RUNS[r]['lab']}: {v}")
                fig.colorbar(im, ax=ax[j, k], shrink=0.8, label=f"{'CRPS dif / MAE det' if key == 'crps' else 'spread-skill'} [-]")
        fig.suptitle(f"{fname[:3]}  {title}; even months 2022; black line = coast")
        save(fig, fname)
    # ---- F09 spectra
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    wl = 640.0 / np.arange(1, 128)
    for vi, v in enumerate(VARS):
        a_ = ax.flat[vi]
        for r, z in Z.items():
            tgt = g(z, v, "psd_target")[1:]
            for k, c_, lab in (("mem", RUNS[r]["c"], "6b member"), ("det", "0.35", "6a"), ("bil", "0.7", "bilinear")):
                ratio = g(z, v, f"psd_{k}")[1:] / tgt
                a_.semilogx(wl, ratio, RUNS[r]["ls"], color=c_, lw=1.4 if k == "mem" else 1.0, label=NM(r, k))
                bad = np.where(ratio < 0.5)[0]; er = wl[-1] if not len(bad) else (wl[bad[0] - 1] if bad[0] > 0 else np.inf)
                rows(r, "even", v, "all", f"effective_resolution_km_{k}", er)
                for lo_, hi_ in ((5, 10), (10, 25), (25, 50), (50, 100)):
                    sel = (wl >= lo_) & (wl < hi_)
                    rows(r, "even", v, "all", f"variance_ratio_{lo_}-{hi_}km_{k}", g(z, v, f"psd_{k}")[1:][sel].sum() / tgt[sel].sum())
        a_.axhline(1, color="k", lw=0.8); a_.axhline(0.5, color="k", lw=0.6, ls=":")
        a_.invert_xaxis(); a_.set_ylim(0, 1.6); a_.set_xlabel("wavelength [km]"); a_.set_ylabel("power / target power [-]")
        # v4 (2026-12-01, user request): readable km ticks below, feature size (= wavelength / 2) as a second axis on top
        from matplotlib.ticker import NullFormatter
        tk = [5, 10, 20, 50, 100, 200, 500]; a_.set_xticks(tk); a_.set_xticklabels([str(t) for t in tk]); a_.xaxis.set_minor_formatter(NullFormatter())
        sec = a_.secondary_xaxis("top", functions=(lambda w: w / 2.0, lambda d: d * 2.0))
        ts = [2.5, 5, 10, 25, 50, 100, 250]; sec.set_xticks(ts); sec.set_xticklabels([f"{t:g}" for t in ts]); sec.xaxis.set_minor_formatter(NullFormatter())
        sec.set_xlabel("feature size = wavelength / 2 [km]", fontsize=8.5)
        a_.set_title(f"{LONG[v]} ({v})"); a_.grid(alpha=0.3, which="both")
    ax.flat[0].legend(fontsize=7, ncol=2)
    fig.suptitle("F09  Spectral ratio field / target (1 = right amount of variance at that scale; < 0.5 dotted = 'not resolved'); even months")
    save(fig, "F09_spectra")
    # ---- F10 pr distribution
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    lo, hi, nb = [float(x) for x in Z[next(iter(Z))]["hb"][1]]
    cen = np.linspace(lo, hi, int(nb) + 1); cen = 0.5 * (cen[1:] + cen[:-1])
    qs = np.array([0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999])
    def qof(hh, q):
        c = np.cumsum(hh) / hh.sum(); return np.interp(q, c, cen)
    for r, z in Z.items():
        qt = qof(g(z, "pr", "hist_target"), qs)
        for k, mk, lab in (("mem", "o", "6b member"), ("det", "s", "6a"), ("bil", "^", "bilinear")):
            qf = qof(g(z, "pr", f"hist_{k}"), qs)
            ax[0].plot(qt, qf, mk + RUNS[r]["ls"], color=RUNS[r]["c"] if k == "mem" else ("0.35" if k == "det" else "0.7"), label=NM(r, k), ms=4)
            for q_, a_, b_ in zip(qs, qt, qf):
                rows(r, "even", "pr", "all", f"q{q_}_{k}", b_); rows(r, "even", "pr", "all", f"q{q_}_target", a_)
    m_ = ax[0].get_xlim()[1]; ax[0].plot([0, m_], [0, m_], "k:", lw=0.8); ax[0].set_xscale("symlog", linthresh=0.1); ax[0].set_yscale("symlog", linthresh=0.1)
    ax[0].set_xlabel("target quantile [mm/h]"); ax[0].set_ylabel("model quantile [mm/h]"); ax[0].set_title("quantile-quantile, pixel-hours (q50 ... q99.99)\nsolid = pmf, dashed = imf"); ax[0].legend(fontsize=7, handlelength=4.5)  # v4: long handles show the dashes
    x = np.arange(len(REG)); w = 0.18
    for k_, (r, z) in enumerate(Z.items()):
        for i_, (k, c_) in enumerate((("target", "k"), ("det", "0.5"), ("mem", RUNS[r]["c"]))):
            fq = [g(z, "pr", f"wet_n_{k}")[reg_index(z, rn)] / g(z, "pr", "hr_n")[:, reg_index(z, rn)].sum() * 100 for rn in REG]
            it = [g(z, "pr", f"wet_sum_{k}")[reg_index(z, rn)] / max(g(z, "pr", f"wet_n_{k}")[reg_index(z, rn)], 1) for rn in REG]
            off = (k_ * 3 + i_ - 2.5) * w / 1.0
            if not (k == "target" and k_ == 1):
                ax[1].bar(x + off * 0.5, fq, w * 0.5, color=c_, label=NM(r, k) if k != "target" or k_ == 0 else None, hatch=None if k_ == 0 else "//")
                ax[2].bar(x + off * 0.5, it, w * 0.5, color=c_, hatch=None if k_ == 0 else "//")
            for rn, a_, b_ in zip(REG, fq, it):
                rows(r, "even", "pr", rn, f"wet_hour_pct_{k}", a_); rows(r, "even", "pr", rn, f"wet_intensity_mm_h_{k}", b_)
    for a_, yl, ttl in ((ax[1], "wet hours (>= 0.1 mm/h) [% of hours]", "wet-hour frequency"), (ax[2], "mean wet-hour intensity [mm/h]", "wet-hour intensity")):
        a_.set_xticks(x); a_.set_xticklabels(REG, rotation=30); a_.set_ylabel(yl); a_.set_title(f"{ttl} per region\nplain = pmf, hatched = imf"); a_.grid(axis="y", alpha=0.3)
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.5)   # v4: head room so the legend does not cover bars
    ax[1].legend(fontsize=7, handlelength=2.6, handleheight=1.8)  # v4: larger handles so the hatching shows
    fig.suptitle("F10  Precipitation distribution (even months; pr clipped at 0): tails, drizzle (frequency) and intensity")
    save(fig, "F10_pr_distribution")
    # ---- F11 pr structure
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), constrained_layout=True)
    for r, z in Z.items():
        win = np.array(z["fss_win"]) * 2.5; thr = z["fss_thr"]; base = g(z, "pr", "fss_base")
        for ti in range(3):
            for k, c_, lab in (("mem", RUNS[r]["c"], "6b member"), ("det", "0.35", "6a"), ("bil", "0.7", "bilinear")):
                if k == "mem":
                    fss = 0.5 * sum(1 - g(z, "pr", f"fss_num_{m}")[ti] / np.maximum(g(z, "pr", f"fss_den_{m}")[ti], 1e-12) for m in ("mem1", "mem2"))
                else:
                    fss = 1 - g(z, "pr", f"fss_num_{k}")[ti] / np.maximum(g(z, "pr", f"fss_den_{k}")[ti], 1e-12)
                ax[ti].plot(win, fss, "o" + RUNS[r]["ls"], color=c_, ms=3, label=NM(r, k))
                for w_, f_ in zip(win, fss):
                    rows(r, "even", "pr", "all", f"fss_{thr[ti]}mmh_{w_:.1f}km_{k}", f_)
            ax[ti].axhline(0.5 + base[ti] / 2, color=RUNS[r]["c"], lw=0.6, ls=":")
        cb = list(z["obj_bins"]); nh = len(z["dates"])
        lab_b = ["1", "2-4", "5-16", "17-64", "65-256", ">256"]
        for k, c_, mk in (("target", "k", "o"), ("det", "0.5", "s"), ("mem", RUNS[r]["c"], "^"), ("bil", "0.75", "v")):
            hh = g(z, "pr", f"cells_hist_{k}") / nh
            ax[3].semilogy(range(len(hh)), np.maximum(hh, 1e-3), mk + RUNS[r]["ls"], color=c_, label=NM(r, k), ms=4)
            rows(r, "even", "pr", "all", f"cells_per_hour_{k}", g(z, "pr", f"cells_n_{k}") / nh)
            rows(r, "even", "pr", "all", f"cell_mean_area_km2_{k}", g(z, "pr", f"cells_area_{k}") / max(g(z, "pr", f"cells_n_{k}"), 1) * 6.25)
    for ti in range(3):
        ax[ti].set_xscale("log"); ax[ti].set_xlabel("window size [km]"); ax[ti].set_ylabel("FSS [-]"); ax[ti].set_ylim(0, 1)
        ax[ti].set_title(f"fractions skill score, pr >= {z['fss_thr'][ti]:g} mm/h (dotted = 'useful')"); ax[ti].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=6.5)
    ax[3].set_xticks(range(6)); ax[3].set_xticklabels([f"{l} px" for l in lab_b], rotation=30); ax[3].set_xlabel("rain-cell size (pr >= 1 mm/h, 1 px = 6.25 km²)")
    ax[3].set_ylabel("cells per hour [-]"); ax[3].set_title("rain-cell size distribution"); ax[3].legend(fontsize=6.5); ax[3].grid(alpha=0.3, which="both")
    fig.suptitle("F11  Precipitation structure: where (FSS: position at a given scale) and how organised (cell sizes); even months, every 2nd hour")
    save(fig, "F11_pr_structure")

# =============================================================== PART B (blocks)
def part_b():
    Z = {r: load(r, "blocks") for r in RUNS}; Z = {r: z for r, z in Z.items() if z is not None}
    Z20 = {r: load(r, "jja20") for r in RUNS}
    if not Z:
        print("no Part B results yet"); return
    blocks = json.load(open(f"{RD}/docs/blocks_6b.json")); BN = ["DJF", "MAM", "JJA", "SON"]
    def blocksel(z, s):
        d = np.array(z["dates"]).astype("datetime64[s]")
        return (d >= np.datetime64(blocks[s]["start"])) & (d <= np.datetime64(blocks[s]["end"]))
    # ---- F12 scores per block + 20 vs 40 steps
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6), constrained_layout=True)
    for j, (r, z) in enumerate(Z.items()):
        x = np.arange(6); w = 0.1
        for bi, s in enumerate(BN):
            sel = blocksel(z, s)
            cr = [scores(z, v, hsel=sel)["crps"] / scores(z, v, hsel=sel)["mae_det"] for v in VARS]
            ss = [scores(z, v, hsel=sel)["ss"] for v in VARS]
            ax[j].bar(x + (bi - 1.5) * w * 2, cr, w * 2, label=f"{s} {blocks[s]['start'][5:10]}..{blocks[s]['end'][5:10]}", color=plt.cm.viridis(bi / 3))
            ax[j].plot(x + (bi - 1.5) * w * 2, ss, "k.", ms=6, label="spread-skill" if bi == 0 else None)
            for v, c_, s_ in zip(VARS, cr, ss):
                rows(r, "blocks", v, f"block={s}", "crps_over_mae6a", c_); rows(r, "blocks", v, f"block={s}", "spread_skill", s_)
        for v in VARS:
            s_ = scores(z, v)
            for k_, val in s_.items():
                rows(r, "blocks", v, "all", k_, val)
        ax[j].axhline(1, color="k", lw=0.8); ax[j].set_xticks(x); ax[j].set_xticklabels(VARS); ax[j].grid(axis="y", alpha=0.3)
        ax[j].set_ylabel("CRPS dif / MAE det (bars), spread-skill (dots) [-]"); ax[j].set_title(f"{RUNS[r]['lab']}: four 14-day blocks, 5 memb, every hour"); ax[j].legend(fontsize=7, ncol=2)
    for r, z in Z.items():
        z2 = Z20.get(r)
        if z2 is None:
            continue
        sel = blocksel(z, "JJA")
        rat = [scores(z2, v)["crps"] / scores(z, v, hsel=sel)["crps"] for v in VARS]
        ax[2].bar(np.arange(6) + (0.2 if "parent" in r else -0.2), rat, 0.4, color=RUNS[r]["c"], label=RUNS[r]["lab"])
        for v, q in zip(VARS, rat):
            rows(r, "jja20", v, "all", "crps_20steps_over_40steps", q)
        rows(r, "jja20", "all", "all", "s_per_member_hour_20steps", float(z2["s_per_member_hour"])); rows(r, "blocks", "all", "all", "s_per_member_hour_40steps", float(z["s_per_member_hour"]))
    ax[2].axhline(1, color="k", lw=0.8); ax[2].set_ylim(0.9, 1.15); ax[2].set_xticks(range(6)); ax[2].set_xticklabels(VARS)
    ax[2].set_ylabel("CRPS with 20 steps / CRPS with 40 steps [-]"); ax[2].set_title("20 vs 40 Heun steps (JJA block; 20 steps = half the cost)"); ax[2].legend(); ax[2].grid(axis="y", alpha=0.3)
    fig.suptitle("F12  Skill per evaluation block and sampler-step test")
    save(fig, "F12_blocks_steps")
    # ---- F13 time coherence
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True)
    x = np.arange(6); w = 0.13
    for j, (r, z) in enumerate(Z.items()):
        for k, c_, lab in (("target", "k", "target"), ("det", "0.5", "6a"), ("mem", RUNS[r]["c"], "6b member")):
            if k == "target" and j == 1:
                continue
            lag = [float(np.mean(g(z, v, f"lag1_{k}"))) for v in VARS]
            dc = [float(np.mean(g(z, v, f"dchg_{k}")) / np.mean(g(z, v, "dchg_target"))) for v in VARS]
            off = {("target", 0): -2.5, ("det", 0): -1.5, ("mem", 0): -0.5, ("det", 1): 0.5, ("mem", 1): 1.5}[(k, j)]
            ax[0].bar(x + off * w, lag, w, color=c_, hatch="//" if j == 1 else None, label=NM(r, k))
            ax[1].bar(x + off * w, dc, w, color=c_, hatch="//" if j == 1 else None)
            for v, l_, d_ in zip(VARS, lag, dc):
                rows(r, "blocks", v, "all", f"lag1_autocorr_fine_scale_{k}", l_); rows(r, "blocks", v, "all", f"rms_hourly_change_over_target_{k}", d_)
    ax[0].set_ylabel("lag-1 h autocorrelation of (field - bil) [-]"); ax[0].set_title("persistence of the fine-scale detail from one hour to the next")
    ax[1].axhline(1, color="k", lw=0.8); ax[1].set_ylabel("RMS hour-to-hour change / target [-]"); ax[1].set_title("hour-to-hour change (1 = as jumpy as the target)")
    for a_ in ax:
        a_.set_xticks(x); a_.set_xticklabels(VARS); a_.grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=7.5)
    fig.suptitle("F13  Time coherence (D18) on the four 14-day blocks: dif memb are drawn independently for every hour")
    save(fig, "F13_time_coherence")
    # ---- F14 daily extremes
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6), constrained_layout=True)
    for r, z in Z.items():
        for ai, (nm, lab) in enumerate((("dmax", "daily Tmax"), ("dmin", "daily Tmin"))):
            tg = g(z, "tas", f"{nm}_target")
            em = g(z, "tas", f"{nm}_mem") - tg[:, None]; ed = g(z, "tas", f"{nm}_det") - tg
            bins = np.linspace(-4, 4, 81)
            ax[ai].hist(em.ravel(), bins, density=True, histtype="step", color=RUNS[r]["c"], ls=RUNS[r]["ls"], lw=1.5, label=NM(r, "mem"))
            ax[ai].hist(ed.ravel(), bins, density=True, histtype="step", color="0.4", ls=RUNS[r]["ls"], label=NM(r, "det"))
            for k, e_ in (("mem", em), ("det", ed)):
                rows(r, "blocks", "tas", "all", f"{nm}_bias_K_{k}", e_.mean()); rows(r, "blocks", "tas", "all", f"{nm}_rmse_K_{k}", np.sqrt((e_ ** 2).mean()))
            ax[ai].set_xlabel(f"{lab} error, model - target [K]"); ax[ai].set_ylabel("density [1/K]"); ax[ai].set_title(f"{lab} errors (56 days x 65,536 px)")
        tg = g(z, "pr", "dsum_target").ravel(); qs = np.array([0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999])
        for k, mk, c_ in (("mem", "o", RUNS[r]["c"]), ("det", "s", "0.4"), ("bil", "^", "0.7")):
            f_ = g(z, "pr", f"dsum_{k}").ravel()
            ax[2].plot(np.quantile(tg, qs), np.quantile(f_, qs), mk + RUNS[r]["ls"], color=c_, label=NM(r, k), ms=4)
            for q_, a_, b_ in zip(qs, np.quantile(tg, qs), np.quantile(f_, qs)):
                rows(r, "blocks", "pr", "all", f"daily_total_q{q_}_{k}", b_); rows(r, "blocks", "pr", "all", f"daily_total_q{q_}_target", a_)
        M = int(z["members"])
        for k, c_ in (("target", "k"), ("det", "0.5"), ("mem", RUNS[r]["c"])):
            ns = g(z, "pr", f"spell_n_{k}"); nw = g(z, "pr", f"spell_wethours_{k}")
            ml = nw.sum() / max(ns.sum(), 1)
            ax[3].bar(NM(r, k).replace(" ", "\n"), ml, color=c_, hatch="//" if "parent" in r else None)
            rows(r, "blocks", "pr", "all", f"mean_wet_spell_hours_{k}", ml); rows(r, "blocks", "pr", "all", f"wet_spells_per_pixel_{k}", ns.mean())
    m_ = ax[2].get_xlim()[1]; ax[2].plot([0, m_], [0, m_], "k:", lw=0.8)
    ax[2].set_xlabel("target daily total quantile [mm/day]"); ax[2].set_ylabel("model quantile [mm/day]"); ax[2].set_title("daily pr totals, q50 ... q99.9")
    ax[3].set_ylabel("mean wet-spell length [h] (>= 0.1 mm/h)"); ax[3].set_title("wet-spell length (hourly)")
    for a_ in ax:
        a_.grid(alpha=0.3); a_.legend(fontsize=7)
    fig.suptitle("F14  Daily extremes and spells on the blocks (dif memb are independent per hour: daily max/min and spells test this)")
    save(fig, "F14_daily_extremes")
    # ---- F15 UHI daily cycle (JJA and DJF blocks)
    cities = ["milan", "lyon", "turin", "marseille"]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True, sharex=True)
    for bi, s in enumerate(["JJA", "DJF"]):
        for ci, c in enumerate(cities):
            a_ = ax[bi, ci]
            for r, z in Z.items():
                sel = blocksel(z, s); hod = np.array([int(d[11:13]) for d in z["dates"]])[sel]
                rc, rr = reg_index(z, f"city_{c}"), reg_index(z, f"rural_{c}")
                n = g(z, "tas", "hr_n")
                def uhi(k):
                    a = g(z, "tas", f"regmean_{k}")
                    if k == "mem":
                        return (a[:, :, rc] / n[:, rc][:, None] - a[:, :, rr] / n[:, rr][:, None])[sel]
                    return (a[:, rc] / n[:, rc] - a[:, rr] / n[:, rr])[sel]
                um = uhi("mem"); hh = np.arange(24)
                cyc = lambda u: np.array([u[hod == h_].mean(0) for h_ in hh])
                if r == "diff6b_x_perfect":
                    a_.plot(hh, cyc(uhi("target")), "k-", lw=2, label="target")
                a_.plot(hh, cyc(uhi("det")), RUNS[r]["ls"], color="0.5", label=NM(r, "det"))
                cm = cyc(um); a_.plot(hh, cm.mean(1), RUNS[r]["ls"], color=RUNS[r]["c"], lw=1.6, label=NM(r, "mem") + " mean")
                a_.fill_between(hh, cm.min(1), cm.max(1), color=RUNS[r]["c"], alpha=0.15)
                for h_ in (3, 15):
                    rows(r, f"blocks_{s}", "tas", f"uhi_{c}", f"uhi_K_{h_:02d}UTC_target", cyc(uhi("target"))[h_])
                    rows(r, f"blocks_{s}", "tas", f"uhi_{c}", f"uhi_K_{h_:02d}UTC_det", cyc(uhi("det"))[h_])
                    rows(r, f"blocks_{s}", "tas", f"uhi_{c}", f"uhi_K_{h_:02d}UTC_mem_mean", cm.mean(1)[h_])
            a_.axhline(0, color="k", lw=0.5); a_.set_title(f"{c.capitalize()}, {s} block ({blocks[s]['start'][5:10]}..{blocks[s]['end'][5:10]})")
            a_.set_xlabel("hour of day [UTC]"); a_.set_ylabel("UHI: city - rural tas [K]"); a_.grid(alpha=0.3); a_.set_xticks([0, 6, 12, 18, 23])
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("F15  Urban heat island daily cycle (city sfturf >= 30 % within 12 km; rural ring 15-40 km at similar height); shading = range of the 5 dif memb")
    save(fig, "F15_uhi_cycle")
    # ---- F16 time series at points
    fig, ax = plt.subplots(2, 2, figsize=(18, 7.5), constrained_layout=True)
    for j, (r, z) in enumerate(Z.items()):
        pn = list(map(str, z["point_names"]))
        for i_, (v, s, p) in enumerate((("tas", "JJA", "milan_centre"), ("pr", "SON", "highest_mountain"))):
            sel = blocksel(z, s); k = pn.index(p); sc = 1.0   # v3: point series are already in display units (14_evaluate_6b.py SCALE); was x3600 twice for pr
            tt = np.arange(sel.sum())
            a_ = ax[i_, j]
            for m in range(int(z["members"])):
                a_.plot(tt, g(z, v, "pt_mem")[sel, m, k] * sc, color=RUNS[r]["c"], lw=0.6, alpha=0.7, label=NM(r, "mem") if m == 0 else None)
            a_.plot(tt, g(z, v, "pt_det")[sel, k] * sc, color="0.4", lw=1.2, label=NM(r, "det"))
            a_.plot(tt, g(z, v, "pt_bil")[sel, k] * sc, color="0.75", lw=1.0, label=NM(r, "bil"))
            a_.plot(tt, g(z, v, "pt_target")[sel, k] * sc, "k", lw=1.4, label="target")
            if v == "pr":
                a_.set_ylim(bottom=0)
            a_.set_xlabel(f"hours since {blocks[s]['start']} UTC"); a_.set_ylabel(f"{v} [{DUNIT[v]}]")
            a_.set_title(f"{RUNS[r]['lab']}: {v} at {p.replace('_', ' ')} ({s} block)"); a_.grid(alpha=0.3); a_.legend(fontsize=7, ncol=4)
    fig.suptitle("F16  Hourly time series at one pixel (raw dif memb; pr not clipped in the plot only if negative values remain)")
    save(fig, "F16_timeseries")
    # ---- F17 tropical / frost nights, city vs rural
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), constrained_layout=True)
    for ai, (s, thr, lab, cmp_) in enumerate((("JJA", 293.15, "tropical nights (Tmin > 20 °C)", np.greater), ("DJF", 273.15, "frost nights (Tmin < 0 °C)", np.less))):
        for j, (r, z) in enumerate(Z.items()):
            dn = np.array(list(map(str, z["day_names"]))).astype("datetime64[D]")
            ds_ = (dn >= np.datetime64(blocks[s]["start"][:10])) & (dn <= np.datetime64(blocks[s]["end"][:10]))
            vals = []
            for ci, c in enumerate(["city", "rural_lowland", "mountain"]):
                msk = np.load(f"{RD}/../det_pmf-imf_2018-2022/eval/det6a_x_perfect/inference-last/region_masks.npz")[f"mask_{c}"]
                cnt = {k: cmp_(g(z, "tas", f"dmin_{k}")[ds_][..., msk], thr).sum(0).mean() for k in ("target", "det")}
                cnt["mem"] = cmp_(g(z, "tas", "dmin_mem")[ds_][..., msk], thr).sum(0).mean()   # (members, pixels) -> mean per member and pixel
                for k_i, (k, c_) in enumerate((("target", "k"), ("det", "0.5"), ("mem", RUNS[r]["c"]))):
                    if k == "target" and j == 1:
                        continue
                    xo = ci + {("target", 0): -0.3, ("det", 0): -0.15, ("mem", 0): 0.0, ("det", 1): 0.15, ("mem", 1): 0.3}[(k, j)]
                    ax[ai].bar(xo, cnt[k], 0.14, color=c_, hatch="//" if j == 1 else None, label=NM(r, k) if ci == 0 else None)
                    rows(r, f"blocks_{s}", "tas", c, f"{'tropical' if s == 'JJA' else 'frost'}_nights_{k}", cnt[k])
        ax[ai].set_xticks(range(3)); ax[ai].set_xticklabels(["city", "rural lowland", "mountain"]); ax[ai].set_ylabel("nights per pixel in the 14-day block [-]")
        ax[ai].set_title(f"{lab}, {s} block"); ax[ai].legend(fontsize=7); ax[ai].grid(axis="y", alpha=0.3)
    fig.suptitle("F17  Threshold indices from daily Tmin (UTC days), city vs rural vs mountain pixels")
    save(fig, "F17_threshold_nights")

if PART in ("A", "all"):
    part_a()
if PART in ("B", "all"):
    part_b()
if ROWS:
    p = f"{EB}/baseline_6b_metrics{'' if PART == 'all' else '_part' + PART}.csv"
    with open(p, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["run", "set", "var", "region", "metric", "value"]); w_.writeheader(); w_.writerows(ROWS)
    print("wrote", p, len(ROWS), "rows")
