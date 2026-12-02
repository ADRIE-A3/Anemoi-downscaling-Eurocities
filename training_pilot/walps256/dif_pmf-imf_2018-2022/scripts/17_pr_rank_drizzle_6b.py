#!/usr/bin/env python3
"""
17_pr_rank_drizzle_6b.py (v3, naming pmf/imf/dif/memb) -- why the 6b pr rank histograms peak at rank 1 (trace drizzle), as a figure for the baseline report.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/17_pr_rank_drizzle_6b.py
Run  : login node, ~3-6 min, inside the container with the walps256 squashfs bound (see run line in README):
       ANEMOI_EXTRA_BINDS=<sqsh>:/walps256_sqsh:image-src=/ bash ../../../env/containers/run.sh python scripts/17_pr_rank_drizzle_6b.py
INPUTS inference/<run>/fin_ep20/samples_r*.npy + .json   (even months 2022, 252 h, 4 members, epoch 20; 11_sample_2022.py)
       /walps256_sqsh/eurocities-y-walps256-2018-2022.zarr  (target)
OUTPUT eval/baseline_6b/pr_rank_drizzle.json
       eval/baseline_6b/figures/F18_pr_rank_drizzle.png (+ _preview.jpg)
Method (same conventions as 14_evaluate_6b.py): pr in mm/h, members clipped at 0, rank of the target among the M members
       with ties broken at random (rank 1 = target below all members). Rank histograms are given for
       (a) all pixel-hours, (b) target exactly 0 (dry), (c) target > 0 (wet), and
       (d) all pixel-hours after setting values < THR = 0.05 mm/h to 0 in members AND target (a common 'dry' definition),
       i.e. the remedy proposed for 6c. Also: share of dry target pixel-hours where every member is > 0, and the
       distribution of the largest member value there.
Decision: (d) thresholds the target too. Thresholding only the members would turn every target trace value (0 < t < THR)
       into rank M+1 and create an artificial right-hand peak. Alternative considered: report (d) with members only.
"""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from anemoi.datasets import open_dataset

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
EB = f"{RD}/eval/baseline_6b"; FD = f"{EB}/figures"
RUNS = {"diff6b_x_perfect": dict(lab="dif_pmf memb", c="tab:blue", ls="-"),     # v3: naming convention (pmf/imf, dif, memb)
        "diff6b_x_parent": dict(lab="dif_imf memb", c="tab:orange", ls="--")}
LABEL, THR, IPR = "fin_ep20", 0.05, 1          # pr is variable index 1 in samples and in y
rng = np.random.default_rng(20261130)
y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022.zarr")
assert list(y.variables)[IPR] == "pr", y.variables

def ranks(e, t):
    below = (e < t[None]).sum(0); ties = (e == t[None]).sum(0)
    return below + np.floor(rng.random(below.shape) * (ties + 1)).astype(int)

out = {}
mx_bins = np.r_[0, np.logspace(-4, 1, 26)]
for tag in RUNS:
    files = sorted(glob.glob(f"{RD}/inference/{tag}/{LABEL}/samples_r*.json"))
    M = None; H = {k: None for k in ("all", "dry", "wet", "thr")}; n_dry = n_dry_allpos = n_dry_allpos_lt01 = n_tot = 0
    mxh = np.zeros(len(mx_bins) - 1)
    for jf in files:
        J = json.load(open(jf)); S = np.load(jf.replace(".json", ".npy"), mmap_mode="r")
        M = S.shape[1]
        for k, zi in enumerate(J["zarr_index"]):
            t = np.asarray(y[int(zi)])[IPR, 0, :] * 3600.0
            e = np.maximum(np.asarray(S[k, :, IPR, :], dtype=np.float64) * 3600.0, 0.0)
            rk = ranks(e, t); dry = t == 0
            et = np.where(e < THR, 0.0, e); tt = np.where(t < THR, 0.0, t); rk_t = ranks(et, tt)
            for key, sel, r_ in (("all", slice(None), rk), ("dry", dry, rk), ("wet", ~dry, rk), ("thr", slice(None), rk_t)):
                b = np.bincount(r_[sel], minlength=M + 1)[:M + 1]
                H[key] = b if H[key] is None else H[key] + b
            allpos = dry & (e.min(0) > 0)
            n_tot += t.size; n_dry += dry.sum(); n_dry_allpos += allpos.sum(); n_dry_allpos_lt01 += (allpos & (e.max(0) < 0.1)).sum()
            mxh += np.histogram(e.max(0)[dry], bins=mx_bins)[0]
    rel = {k: (v / v.sum() * (M + 1)).round(3).tolist() for k, v in H.items()}
    out[tag] = dict(hours=int(sum(len(json.load(open(f))["zarr_index"]) for f in files)), members=int(M), rank_rel=rel,
                    dry_share=float(n_dry / n_tot), dry_all_members_pos=float(n_dry_allpos / n_dry),
                    dry_all_members_pos_and_max_lt_0p1=float(n_dry_allpos_lt01 / n_dry),
                    dry_member_max_hist=mxh.tolist(), dry_member_max_bins=mx_bins.tolist(), threshold_mm_h=THR)
    print(tag, json.dumps({k: out[tag][k] for k in ("hours", "dry_share", "dry_all_members_pos", "dry_all_members_pos_and_max_lt_0p1")}), rel)
json.dump(out, open(f"{EB}/pr_rank_drizzle.json", "w"), indent=1)

fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), constrained_layout=True)
x = np.arange(1, M + 2)
for tag, z in out.items():
    st = RUNS[tag]
    ax[0].plot(x, z["rank_rel"]["all"], st["ls"], marker="o", color=st["c"], label=st["lab"])
    ax[1].plot(x, z["rank_rel"]["dry"], st["ls"], marker="v", color=st["c"], label=f"{st['lab']}: target = 0")
    ax[1].plot(x, z["rank_rel"]["wet"], st["ls"], marker="^", color=st["c"], alpha=0.55, label=f"{st['lab']}: target > 0")
    ax[2].plot(x, z["rank_rel"]["thr"], st["ls"], marker="o", color=st["c"], label=st["lab"])
    h = np.array(z["dry_member_max_hist"]); c = np.cumsum(h) / h.sum()
    ax[3].step(np.array(z["dry_member_max_bins"][1:]), c, where="post", color=st["c"], ls=st["ls"], label=st["lab"])
for a_, ttl in zip(ax[:3], ("all pixel-hours", "split by target: dry (= 0) vs wet (> 0)", f"all pixel-hours, values < {THR} mm/h set to 0")):
    a_.axhline(1, color="k", lw=0.8, ls=":"); a_.set_xticks(x); a_.set_xlabel(f"rank of the target among {M} dif memb [-]")
    a_.set_ylabel("relative frequency x (M+1) [-] (1 = flat)"); a_.set_title(ttl); a_.grid(alpha=0.3); a_.legend(fontsize=7)
ax[1].set_ylim(0, None); ax[2].set_ylim(ax[0].get_ylim())   # v2: same y-range as panel 1, so flat looks flat
ax[3].set_xscale("log"); ax[3].axvline(0.1, color="k", lw=0.8, ls=":"); ax[3].axvline(THR, color="0.5", lw=0.8, ls="--")
ax[3].set_xlabel("largest dif memb value where the target is dry [mm/h]"); ax[3].set_ylabel("cumulative share of dry pixel-hours [-]")
ax[3].set_title("dif memb rain where the target is dry"); ax[3].grid(alpha=0.3); ax[3].legend(fontsize=7)
fig.suptitle("F18  pr rank histograms and trace drizzle (even months 2022, 252 h, 4 dif memb clipped at 0, ties broken at random)")
fig.savefig(f"{FD}/F18_pr_rank_drizzle.png", dpi=130)
from PIL import Image
im = Image.open(f"{FD}/F18_pr_rank_drizzle.png").convert("RGB"); w = 1100
im.resize((w, int(im.height * w / im.width))).save(f"{FD}/F18_pr_rank_drizzle_preview.jpg", quality=80)
print("wrote", f"{FD}/F18_pr_rank_drizzle.png")
