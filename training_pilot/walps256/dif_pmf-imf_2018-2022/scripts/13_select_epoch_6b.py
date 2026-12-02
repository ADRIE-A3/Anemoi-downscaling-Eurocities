#!/usr/bin/env python3
"""
13_select_epoch_6b.py -- choose the training length of a 6b run from the CRPS of sampled members per saved epoch (D6b-10).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/13_select_epoch_6b.py
Run  : automatically by slurm/score_6b.sbatch after 12_smoke_check_6b.py --name select, or on a login node:
       bash containers/run.sh python scripts/13_select_epoch_6b.py <run_tag>        (reads eval/<run_tag>/select_metrics.csv)
INPUT  eval/<run_tag>/select_metrics.csv: one row per (label, variable) from 12_smoke_check_6b.py; labels epNN = epoch NN
       (1-based; checkpoint inference-anemoi-by_epoch-epoch_{NN-1:03d}-*.ckpt). All labels use the SAME hours: the
       epoch-selection set = odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members (D6b-10).
RULE (fixed 2026-11-29, before any selection result existed; DECISIONS D6b-10)
  per variable v and epoch e: q_v(e) = CRPS_v(e) / CRPS_v(last epoch)      (fair CRPS, physical units, pr clipped at 0)
  score S(e) = mean over the 6 variables of q_v(e)                         (each variable counts equally)
  best = the epoch with the lowest S (the later one on exact ties).
  chosen = best if S(best) < 0.99 (more than 1 % better than the last epoch), otherwise the LAST epoch.
  Reported as well, but not used for the choice: per-variable best epochs, CRPS / 6a MAE (same hours), spread-skill,
  fine-scale std ratio. The final score of the chosen (and the last) epoch comes from the EVEN months (separate run).
OUTPUT eval/<run_tag>/select_summary.json (chosen epoch, label, checkpoint path, S per epoch, per-variable table),
       select_summary.md, select_vs_epoch.png (3 panels: CRPS / 6a MAE, spread-skill, fine-scale std ratio vs epoch)
"""
import csv, glob, json, os, sys
import numpy as np

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
tag = sys.argv[1]
EV = f"{RD}/eval/{tag}"
rows = list(csv.DictReader(open(f"{EV}/select_metrics.csv")))
eps = sorted({int(r["label"][2:]) for r in rows if r["label"].startswith("ep")})
T = {(int(r["label"][2:]), r["var"]): r for r in rows if r["label"].startswith("ep")}
assert all((e, v) in T for e in eps for v in VARS), "missing (epoch, variable) rows"
last = max(eps)
q = {e: {v: float(T[e, v]["crps"]) / float(T[last, v]["crps"]) for v in VARS} for e in eps}
S = {e: float(np.mean(list(q[e].values()))) for e in eps}
best = sorted(eps, key=lambda e: (round(S[e], 12), -e))[0]
chosen = best if S[best] < 0.99 else last
ck = glob.glob(f"{RD}/output/{tag}/checkpoint/*/inference-anemoi-by_epoch-epoch_{chosen - 1:03d}-step_*.ckpt")
assert len(ck) == 1, ck
pv = {v: dict(best_epoch=min(eps, key=lambda e: (float(T[e, v]["crps"]), -e)),
              crps_over_mae6a_chosen=float(T[chosen, v]["crps"]) / float(T[chosen, v]["mae_det"]),
              crps_over_mae6a_last=float(T[last, v]["crps"]) / float(T[last, v]["mae_det"]),
              spread_skill_chosen=float(T[chosen, v]["spread_skill"]), fine_std_ratio_chosen=float(T[chosen, v]["fine_std_ratio_member"]))
      for v in VARS}
out = dict(tag=tag, epochs=eps, last_epoch=last, best_epoch=best, chosen_epoch=chosen, chosen_label=f"ep{chosen:02d}",
           chosen_checkpoint=ck[0], S=S, rule="mean_v CRPS_v(e)/CRPS_v(last); chosen = best if S(best) < 0.99 else last",
           per_variable=pv)
json.dump(out, open(f"{EV}/select_summary.json", "w"), indent=1)

L = [f"# Epoch selection {tag} (D6b-10)\n", "Selection set: odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members. "
     "S = mean over variables of CRPS(epoch) / CRPS(last epoch); lower is better.\n",
     f"**Chosen epoch: {chosen}** (best {best}, S = {S[best]:.4f}; last {last}; rule: best only if S < 0.99). "
     f"Checkpoint: `{os.path.relpath(ck[0], RD)}`\n",
     "| epoch | S | " + " | ".join(f"CRPS/6a MAE {v}" for v in VARS) + " |", "|---|---|" + "---|" * len(VARS)]
for e in eps:
    L.append(f"| {e} | {S[e]:.4f} | " + " | ".join(f"{float(T[e, v]['crps']) / float(T[e, v]['mae_det']):.3f}" for v in VARS) + " |")
L += ["\n| var | best epoch (own CRPS) | CRPS/6a MAE chosen | CRPS/6a MAE last | spread-skill chosen | fine-std ratio chosen |", "|---|---|---|---|---|---|"]
for v in VARS:
    p = pv[v]
    L.append(f"| {v} | {p['best_epoch']} | {p['crps_over_mae6a_chosen']:.3f} | {p['crps_over_mae6a_last']:.3f} | {p['spread_skill_chosen']:.2f} | {p['fine_std_ratio_chosen']:.2f} |")
L.append("\nCRPS/6a MAE < 1: the ensemble beats the 6a deterministic twin on the same hours (CRPS of one value = MAE).")
open(f"{EV}/select_summary.md", "w").write("\n".join(L) + "\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
cols = dict(huss="tab:green", pr="tab:blue", psl="tab:gray", tas="tab:red", uas="tab:orange", vas="tab:purple")
for v in VARS:
    x = np.array(eps)
    ax[0].plot(x, [float(T[e, v]["crps"]) / float(T[e, v]["mae_det"]) for e in eps], "o-", color=cols[v], label=v)
    ax[1].plot(x, [float(T[e, v]["spread_skill"]) for e in eps], "o-", color=cols[v], label=v)
    ax[2].plot(x, [float(T[e, v]["fine_std_ratio_member"]) for e in eps], "o-", color=cols[v], label=v)
for a_, yl, ref, ti in ((ax[0], "CRPS 6b / MAE 6a deterministic [-]", 1.0, "skill vs the 6a twin (< 1 = 6b better)"),
                        (ax[1], "spread-skill ratio [-]", 1.0, "calibration (1 = calibrated)"),
                        (ax[2], "fine-scale std ratio, member / target [-]", 1.0, "fine-scale detail (1 = as target)")):
    a_.axhline(ref, color="k", lw=0.8, ls="--"); a_.axvline(chosen, color="k", lw=0.8, ls=":")
    a_.set_xlabel("epoch (1 epoch = 4,380 steps = all 2018-2021 hours once)"); a_.set_ylabel(yl); a_.set_title(ti, fontsize=11)
    a_.set_xticks(eps); a_.grid(alpha=0.3)
ax[0].legend(ncol=2, fontsize=9)
fig.suptitle(f"{tag}: per-epoch scores on the selection set (odd months 2022, 256 h, 4 members); dotted = chosen epoch {chosen}", fontsize=12)
fig.savefig(f"{EV}/select_vs_epoch.png", dpi=90); plt.close(fig)
print("\n".join(L))
print(f"CHOSEN {tag} {chosen} {ck[0]}")
