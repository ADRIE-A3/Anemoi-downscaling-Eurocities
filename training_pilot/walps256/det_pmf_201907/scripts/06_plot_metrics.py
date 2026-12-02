#!/usr/bin/env python3
"""
06_plot_metrics.py -- read the training/validation metrics of one run and plot them.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/06_plot_metrics.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 06_plot_metrics.py x_perfect      (login node, seconds)
       Works DURING training too (the files are appended live) -> use it to monitor a run.

WHERE THE NUMBERS COME FROM
  mlflow offline file store (shared): det_201907/mlflow/<experiment_id>/<run_id>/metrics/<name>
    each file = lines "<unix_ms> <value> <step>"; written by the Lightning MLflow logger every
    diagnostics.log.interval (=10) steps for *_step metrics and once per epoch for *_epoch / val_*.
    train_weighted_mse_loss_step   training loss (normalised residual space, weighted MSE) per step
    val_weighted_mse_loss_epoch    same loss on the 145 validation hours, once per validation pass
    val_mse_metric/<var>/1         MSE of <var> on the validation hours in PHYSICAL units
                                   (denormalised residual = full-field error), node-weighted mean
  perf.csv: speed + memory from pyshims/det_callbacks.py
  bilinear baseline RMSE: datasets/.../residual_stats_train201907_summary.json (01_residual_stats.py)
OUTPUT
  output/<tag>/metrics_summary.json, output/<tag>/training_curves.png ; table printed to stdout
"""
import sys, glob, json, os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "x_perfect"
OUT = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/output/" + TAG
SUMM = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/residual_stats_train201907_summary.json"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
UNITS = dict(huss="kg/kg", pr="kg m-2 s-1", psl="Pa", tas="K", uas="m/s", vas="m/s")

# runs live in the shared store det_201907/mlflow/<exp_id>/<run_id>/ (since 2026-11-25, scripts/09_merge_mlflow_stores.sh);
# pick the newest run whose run_name == TAG (diagnostics.log.mlflow.run_name = ${run_tag}). Old per-run stores as fallback.
cands = []
for meta in glob.glob("/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/mlflow/*/*/meta.yaml") + glob.glob(OUT + "/logs/mlflow/*/*/meta.yaml"):
    txt = open(meta).read()
    if "run_name: " + TAG + "\n" in txt:
        cands.append(os.path.dirname(meta))
assert cands, "no mlflow run with run_name " + TAG
mdir = os.path.join(sorted(cands, key=os.path.getmtime)[-1], "metrics")
print("mlflow run:", os.path.dirname(mdir))

def read(name):
    p = os.path.join(mdir, name)
    if not os.path.exists(p):
        return np.zeros((0, 3))
    a = np.loadtxt(p, ndmin=2)
    return a[np.argsort(a[:, 2], kind="stable")]

tr = read("train_weighted_mse_loss_step")
va = read("val_weighted_mse_loss_epoch")
key = "x_parent" if "parent" in TAG else "x_perfect"
bil = json.load(open(SUMM))[key]["valid_rmse_bilinear"]
val_rmse = {v: np.sqrt(read("val_mse_metric/%s/1" % v)[:, 1]) for v in VARS}
val_steps = read("val_mse_metric/tas/1")[:, 2]
perf = [r for r in csv.DictReader(open(OUT + "/perf.csv")) if r["phase"] == "train"]
psf = OUT + "/perf.csv.summary.json"
ps = json.load(open(psf)) if os.path.exists(psf) else {}

print("train loss: first10 mean %.3f  last100 mean %.3f  (n=%d)" % (tr[:10, 1].mean(), tr[-100:, 1].mean(), len(tr)))
print("val loss per validation pass (step: loss):", [(int(s), round(float(v), 4)) for _, v, s in va])
print("%-5s %-11s %14s %15s %14s %10s" % ("var", "unit", "bilinear RMSE", "first val RMSE", "last val RMSE", "last/bilin"))
rows = {}
for v in VARS:
    r = val_rmse[v]
    rows[v] = dict(bilinear=bil[v], first=float(r[0]), last=float(r[-1]), ratio=float(r[-1] / bil[v]))
    print("%-5s %-11s %14.4e %15.4e %14.4e %10.3f" % (v, UNITS[v], bil[v], r[0], r[-1], r[-1] / bil[v]))
print("perf summary:", ps)
json.dump(dict(run=os.path.dirname(mdir), val_rmse=rows, val_loss=va[:, 1].tolist(), val_steps=val_steps.tolist(),
               perf=ps, train_loss_first10=float(tr[:10, 1].mean()), train_loss_last100=float(tr[-100:, 1].mean())),
          open(OUT + "/metrics_summary.json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].plot(tr[:, 2], tr[:, 1], lw=0.5, alpha=0.4, c="tab:blue", label="train loss (every 10 steps)")
k = 20
if len(tr) > k:
    ax[0].plot(tr[k - 1:, 2], np.convolve(tr[:, 1], np.ones(k) / k, "valid"), c="tab:blue", label="train, running mean of %d" % k)
ax[0].plot(va[:, 2], va[:, 1], "o-", c="tab:red", label="validation loss (145 h)")
ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("weighted MSE (normalised residual)")
ax[0].legend(fontsize=8); ax[0].set_title(TAG + ": loss")
for v in VARS:
    ax[1].plot(val_steps, val_rmse[v] / bil[v], "o-", label=v)
ax[1].axhline(1, c="k", ls="--", lw=1, label="bilinear M.x")
ax[1].set_xlabel("step"); ax[1].set_ylabel("validation RMSE / bilinear RMSE"); ax[1].legend(fontsize=8, ncol=2)
ax[1].set_title("validation RMSE relative to bilinear (<1 = better)")
st = np.array([float(r["step"]) for r in perf]); it = np.array([float(r["iter_s"]) for r in perf])
mem = np.array([float(r["max_mem_alloc_GB"]) for r in perf])
ax[2].plot(st, it, c="tab:green"); ax[2].set_xlabel("step"); ax[2].set_ylabel("s / step", color="tab:green")
a2 = ax[2].twinx(); a2.plot(st, mem, c="tab:purple"); a2.set_ylabel("max allocated GPU mem [GB]", color="tab:purple")
ax[2].set_title("speed and memory (1 GCD)")
fig.tight_layout(); fig.savefig(OUT + "/training_curves.png", dpi=120)
print("saved", OUT + "/training_curves.png")
