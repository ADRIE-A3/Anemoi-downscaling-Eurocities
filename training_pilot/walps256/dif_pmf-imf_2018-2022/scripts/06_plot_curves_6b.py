#!/usr/bin/env python3
"""
06_plot_curves_6b.py -- training curves of the step-6b diffusion runs (preliminary monitoring plot; NOT a skill score).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/06_plot_curves_6b.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
       bash ../../../env/containers/run.sh python scripts/06_plot_curves_6b.py diff6b_x_perfect diff6b_x_parent   (login node, ~10 s)
       Works during training (mlflow files are appended live).
WHY NOT the 6a script (period_2018-2022/scripts/06_plot_metrics.py): it plots validation RMSE per variable against bilinear.
  In diffusion mode those validation numbers come from ONE denoising call at a RANDOM noise level per sample
  (downscaler.py validation_step -> _step(training_mode=True)), so they are not a downscaling error and must not be read
  as skill. Here they are shown only relative to their own first epoch (trend), and the skill comes from sampled members
  (12_smoke_check_6b.py / 13_select_epoch_6b.py).
WHERE THE NUMBERS COME FROM: mlflow offline store diff_2018-2022/mlflow/<experiment>/<run>/metrics/<name>, lines
  "<unix_ms> <value> <step>"; the run is found by run_name == run_tag.
  train_weighted_mse_loss_step (every 10 steps, rank 0), val_weighted_mse_loss_epoch (all 2022, once per epoch),
  val_mse_metric/<var>/1 (per epoch), lr-AdamW (the optimiser's lr = EFFECTIVE lr, 1e-3 peak; v2 label fix 2026-11-29),
  perf_iter_s (s per step); job boundaries from output/<tag>/jobs.tsv.
OUTPUT output/<tag>/curves_6b.png for one tag, or eval/curves_6b_<tag1>_<tag2>.png for several (one row per run).
"""
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
SPE = 4380
tags = sys.argv[1:] or ["diff6b_x_perfect"]

def run_dir(tag):
    c = [os.path.dirname(m) for m in glob.glob(f"{RD}/mlflow/*/*/meta.yaml") if f"run_name: {tag}\n" in open(m).read()]
    assert c, f"no mlflow run named {tag}"
    return sorted(c, key=os.path.getmtime)[-1]

def met(rd, name):
    p = f"{rd}/metrics/{name}"
    if not os.path.exists(p):
        return np.zeros(0), np.zeros(0)
    a = np.loadtxt(p, ndmin=2)
    return a[:, 2], a[:, 1]

fig, ax = plt.subplots(len(tags), 4, figsize=(20, 4.3 * len(tags)), squeeze=False, constrained_layout=True)
for r, tag in enumerate(tags):
    rd = run_dir(tag)
    st, tl = met(rd, "train_weighted_mse_loss_step")
    se, ve = met(rd, "val_weighted_mse_loss_epoch")
    s2, te = met(rd, "train_weighted_mse_loss_epoch")
    a = ax[r, 0]
    a.plot(st / SPE, tl, color="0.8", lw=0.4, label="training loss, every 10 steps")
    if len(tl) > 200:
        k = 200; sm = np.convolve(tl, np.ones(k) / k, mode="valid"); a.plot(st[k - 1:] / SPE, sm, color="k", lw=1.2, label="training loss, mean of 2,000 steps")
    a.plot((s2 + 1) / SPE, te, "s-", color="tab:blue", ms=4, label="training loss, epoch mean")
    a.plot((se + 1) / SPE, ve, "o-", color="tab:red", ms=4, label="validation loss (2022), epoch")
    a.set_ylim(0, max(1.0, float(np.nanmax(ve)) * 1.3) if len(ve) else 1.0)
    a.set_xlabel("epoch"); a.set_ylabel("EDM-weighted denoising loss [-]\n(normalised residual space)")
    a.set_title(f"{tag}: loss (noisy by design: random noise level per sample)", fontsize=10); a.legend(fontsize=8); a.grid(alpha=0.3)
    a = ax[r, 1]
    for v in VARS:
        s_, m_ = met(rd, f"val_mse_metric/{v}/1")
        if len(m_):
            a.plot((s_ + 1) / SPE, np.sqrt(m_ / m_[0]), "o-", ms=3, label=v)
    a.axhline(1, color="k", lw=0.6, ls="--")
    a.set_xlabel("epoch"); a.set_ylabel("validation RMSE / its value after epoch 1 [-]")
    a.set_title("per-variable validation error, TREND ONLY\n(one denoising call at random noise level, not a skill score)", fontsize=10)
    a.legend(ncol=3, fontsize=8); a.grid(alpha=0.3)
    a = ax[r, 2]
    sl, lr = met(rd, "lr-AdamW")
    a.plot(sl / SPE, lr, color="tab:green"); a.set_xlabel("epoch"); a.set_ylabel("learning rate (effective, as used by AdamW) [-]")
    a.set_title("learning rate (warm-up 1,000 steps, cosine to 3e-7)", fontsize=10); a.grid(alpha=0.3)
    a = ax[r, 3]
    sp, it = met(rd, "perf_iter_s")
    a.plot(sp / SPE, it, ".", ms=1.5, color="tab:purple"); a.set_ylim(0, max(1.0, float(np.nanpercentile(it, 99.5)) * 1.2) if len(it) else 1.0)
    a.set_xlabel("epoch"); a.set_ylabel("time per training step [s]"); a.set_title("speed (8 GCDs, 1 sample each)", fontsize=10); a.grid(alpha=0.3)
    jt = f"{RD}/output/{tag}/jobs.tsv"
    if os.path.exists(jt):
        for line in open(jt):
            p = line.split("\t")
            if len(p) > 5 and p[5].startswith("rc=") and p[3].isdigit():
                for a in ax[r]:
                    a.axvline(int(p[3]) / SPE, color="0.6", lw=0.6, ls=":")
    print(f"{tag}: {len(ve)} epochs; validation loss per epoch:", " ".join(f"{x:.3f}" for x in ve))
out = f"{RD}/output/{tags[0]}/curves_6b.png" if len(tags) == 1 else f"{RD}/eval/curves_6b_{'_'.join(t.replace('diff6b_', '') for t in tags)}.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.suptitle("step 6b diffusion training curves (dotted vertical lines = job boundaries)", fontsize=12)
fig.savefig(out, dpi=80); plt.close(fig); print("wrote", out)
