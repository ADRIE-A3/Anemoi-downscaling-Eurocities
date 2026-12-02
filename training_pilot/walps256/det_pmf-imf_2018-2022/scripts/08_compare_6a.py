#!/usr/bin/env python3
"""
08_compare_6a.py -- one summary of step 6a: x_perfect vs x_parent side by side, and the O12 overfit verdict.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/08_compare_6a.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
       bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python scripts/08_compare_6a.py [label]
       (login node, seconds; after slurm/eval_6a.sbatch has run for both tags, and scripts/06_plot_metrics.py for both)
Inputs : eval/<tag>/<label>/eval.json (07_evaluate_6a.py), output/<tag>/metrics_summary.json (06_plot_metrics.py:
         validation RMSE per epoch from the training log, used for the overfit check)
O12 rule (written down before the result is known): x_parent psl OVERFITS if the last-epoch validation RMSE is more than
  5% above the best epoch's, with the best epoch at least 2 epochs before the end; otherwise "not confirmed". The same rule
  is applied to every variable and both inputs.
Output : eval/eval_6a_summary.md (printed too)
"""
import json, os, sys
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
LAB = sys.argv[1] if len(sys.argv) > 1 else "inference-last"
TAGS = ["det6a_x_perfect", "det6a_x_parent"]
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
E, M = {}, {}
for t in TAGS:
    p = f"{RD}/eval/{t}/{LAB}/eval.json"
    if os.path.exists(p): E[t] = json.load(open(p))
    q = f"{RD}/output/{t}/metrics_summary.json"
    if os.path.exists(q): M[t] = json.load(open(q))
L = [f"# Step 6a summary (walps256, train 2018-2021, evaluated on 2022; label {LAB})", ""]
if E:
    L += ["## Held-out 2022 RMSE (corrupt huss pixel-hours masked, D6a-8)", "",
          "| var | bilinear (perfect) | x_perfect | ratio | bilinear (parent) | x_parent | ratio | x_parent / x_perfect RMSE |", "|---|---|---|---|---|---|---|---|"]
    for v in VARS:
        row = [v]
        rr = {}
        for t in TAGS:
            if t in E:
                o = [r for r in E[t]["overall"] if r["var"] == v][0]; rr[t] = o
                row += [f"{o['rmse_bil']:.4g}", f"{o['rmse_emu']:.4g}", f"{o['ratio']:.3f}"]
            else:
                row += ["-", "-", "-"]
        row.append(f"{rr[TAGS[1]]['rmse_emu'] / rr[TAGS[0]]['rmse_emu']:.2f}" if len(rr) == 2 else "-")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## RMSE ratio emulator / bilinear by season and region", "",
          "| var | input | DJF | MAM | JJA | SON | city | suburban | rural_lowland | mountain | coast | sea | edge 0-10 km | edge >=100 km |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARS:
        for t in TAGS:
            if t not in E: continue
            s = {r["group"]: r["ratio"] for r in E[t]["season"] if r["var"] == v}
            g = {r["region"]: r["ratio"] for r in E[t]["region"] + E[t]["edge"] if r["var"] == v}
            L.append(f"| {v} | {t.split('_', 1)[1]} | " + " | ".join(f"{s[k]:.3f}" for k in ("DJF", "MAM", "JJA", "SON")) + " | " +
                     " | ".join(f"{g[k]:.3f}" for k in ("city", "suburban", "rural_lowland", "mountain", "coast", "sea", "edge_0-10km", "edge_100-infkm")) + " |")
    L += ["", "## Checks", ""]
    for t in TAGS:
        if t in E:
            c = E[t]["checks"]
            L.append(f"- {t}: A grid {c['A_grid']['pass_']}, B time {c['B_time']['pass_']}, C beats bilinear (all vars) {c['C_beats_bilinear']['pass_']}, "
                     f"D vs training validation warn={c['D_vs_training_validation']['warn']}; masked pixel-hours {E[t]['masked_pixel_hours']}")
L += ["", "## Overfitting check (O12 rule in the script header) from the per-epoch validation RMSE", ""]
for t in TAGS:
    if t not in M: continue
    steps = M[t]["val_steps"]
    for v in VARS:
        d = M[t]["val_rmse"].get(v)
        if not d: continue
        nep_after = sum(1 for s in steps if s > d["best_step"])
        over = d["last"] > 1.05 * d["best"] and nep_after >= 2
        L.append(f"- {t} {v}: best {d['best']:.4g} at step {int(d['best_step'])}, last {d['last']:.4g} "
                 f"({100 * (d['last'] / d['best'] - 1):+.1f}%), {nep_after} validations after the best -> {'OVERFITS' if over else 'not confirmed'}")
if not E and not M:
    L.append("no results yet")
open(f"{RD}/eval/eval_6a_summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
