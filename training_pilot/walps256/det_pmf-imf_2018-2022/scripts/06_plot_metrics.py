#!/usr/bin/env python3
"""
06_plot_metrics.py -- monitor one step-6a run: training loss, validation RMSE per variable vs bilinear, lr, speed, memory.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/06_plot_metrics.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
       bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python scripts/06_plot_metrics.py det6a_x_perfect
       (login node, ~10 s). Works DURING training (the files are appended live) -> use it to monitor a run.
Template: det_201907/scripts/06_plot_metrics.py. Changes: step-6 store and paths; bilinear baseline = 2022 values from
  residual_stats_train2018-2021_summary.json; dashed vertical lines = job boundaries of the chain (output/<tag>/jobs.tsv);
  a learning-rate panel if the run logs one; validation = 8,752 hours of 2022 (all of 2022 minus the sharding remainder).

WHERE THE NUMBERS COME FROM
  mlflow offline file store: period_2018-2022/mlflow/<experiment_id>/<run_id>/metrics/<name>, lines "<unix_ms> <value> <step>"
    train_weighted_mse_loss_step   training loss (normalised residual space), every 10 steps, rank 0
    val_weighted_mse_loss_epoch    same loss on the validation hours, once per epoch (do NOT compare between x_perfect and
                                   x_parent: each run normalises by its own residual std)
    val_mse_metric/<var>/1         validation MSE of <var> in PHYSICAL units (sqrt = RMSE) -> the number to compare
  NOTE huss: 4 corrupt 2022 target pixel-hours (y huss down to -3.76 kg/kg, docs/bad_values_scan_2018-2022.json) are
    inside this validation metric; they add a constant offset (~+25% of the huss MSE). The clean huss score comes from
    the evaluation script (07_evaluate_6a.py masks them).
  perf.csv: speed + memory (pyshims/det_callbacks.py, rank 0, appended across jobs)
OUTPUT  output/<tag>/metrics_summary.json, output/<tag>/training_curves.png ; table printed to stdout
"""
import sys, glob, json, os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
TAG = sys.argv[1] if len(sys.argv) > 1 else "det6a_x_perfect"
OUT = f"{RD}/output/{TAG}"
SUMM = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/residual_stats_train2018-2021_summary.json"
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
UNITS = dict(huss="kg/kg", pr="kg m-2 s-1", psl="Pa", tas="K", uas="m/s", vas="m/s")

cands = [os.path.dirname(m) for m in glob.glob(f"{RD}/mlflow/*/*/meta.yaml") if f"run_name: {TAG}\n" in open(m).read()]
assert cands, "no mlflow run with run_name " + TAG
if len(cands) > 1:
    print("WARNING: %d mlflow runs named %s; using the newest" % (len(cands), TAG))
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
bil = {v: d["year"]["rmse"] for v, d in json.load(open(SUMM))[key]["valid2022_bilinear"].items()}
val_rmse = {v: np.sqrt(read("val_mse_metric/%s/1" % v)[:, 1]) for v in VARS}
val_steps = read("val_mse_metric/tas/1")[:, 2]
lrn = [n for n in os.listdir(mdir) if "lr" in n.lower()] if os.path.isdir(mdir) else []
perf = [r for r in csv.DictReader(open(OUT + "/perf.csv")) if r["phase"] == "train"] if os.path.exists(OUT + "/perf.csv") else []
jobs = [l.rstrip("\n").split("\t") for l in open(OUT + "/jobs.tsv")] if os.path.exists(OUT + "/jobs.tsv") else []
bounds = sorted({int(j[2]) for j in jobs if j[5] == "started" and j[2].isdigit() and int(j[2]) > 0})

if len(tr):
    print("train loss: first10 mean %.3f  last100 mean %.3f  (n=%d, last step %d)" % (tr[:10, 1].mean(), tr[-100:, 1].mean(), len(tr), tr[-1, 2]))
print("val loss per validation pass (step: loss):", [(int(s), round(float(v), 4)) for _, v, s in va])
print("%-5s %-11s %14s %15s %14s %14s %10s" % ("var", "unit", "bilinear RMSE", "first val RMSE", "best val RMSE", "last val RMSE", "last/bilin"))
rows = {}
for v in VARS:
    r = val_rmse[v]
    if not len(r):
        continue
    rows[v] = dict(bilinear=bil[v], first=float(r[0]), best=float(r.min()), best_step=float(val_steps[np.argmin(r)]),
                   last=float(r[-1]), ratio=float(r[-1] / bil[v]))
    print("%-5s %-11s %14.4e %15.4e %14.4e %14.4e %10.3f" % (v, UNITS[v], bil[v], r[0], r.min(), r[-1], r[-1] / bil[v]))
psf = OUT + "/perf.csv.summary.json"
ps = json.load(open(psf)) if os.path.exists(psf) else {}
print("perf summary (last job):", ps)
print("job boundaries (resume steps):", bounds)
json.dump(dict(run=os.path.dirname(mdir), val_rmse=rows, val_loss=va[:, 1].tolist(), val_steps=val_steps.tolist(),
               perf=ps, job_boundaries=bounds, train_loss_first10=float(tr[:10, 1].mean()) if len(tr) else None,
               train_loss_last100=float(tr[-100:, 1].mean()) if len(tr) else None), open(OUT + "/metrics_summary.json", "w"), indent=1)

fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
if len(tr):
    ax[0].plot(tr[:, 2], tr[:, 1], lw=0.5, alpha=0.3, c="tab:blue", label="train loss (every 10 steps)")
    k = 50
    if len(tr) > k:
        ax[0].plot(tr[k - 1:, 2], np.convolve(tr[:, 1], np.ones(k) / k, "valid"), c="tab:blue", label="train, running mean of %d" % k)
ax[0].plot(va[:, 2], va[:, 1], "o-", c="tab:red", label="validation loss (2022)")
ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("weighted MSE (normalised residual)")
ax[0].legend(fontsize=8); ax[0].set_title(TAG + ": loss")
for v in VARS:
    if len(val_rmse[v]):
        ax[1].plot(val_steps, val_rmse[v] / bil[v], "o-", label=v + (" (incl. 4 corrupt px-h)" if v == "huss" else ""))
ax[1].axhline(1, c="k", ls="--", lw=1, label="bilinear M.x")
ax[1].set_xlabel("step"); ax[1].set_ylabel("validation RMSE / bilinear RMSE (2022)"); ax[1].legend(fontsize=7, ncol=2)
ax[1].set_title("validation RMSE relative to bilinear (<1 = better)")
for n in lrn:
    a = read(n); ax[2].plot(a[:, 2], a[:, 1], label=n)
ax[2].set_xlabel("step"); ax[2].set_ylabel("learning rate"); ax[2].set_title("learning rate" if lrn else "no lr metric logged")
if lrn: ax[2].legend(fontsize=7)
if perf:
    st = np.array([float(r["step"]) for r in perf]); it = np.array([float(r["iter_s"]) for r in perf])
    mem = np.array([float(r["max_mem_alloc_GB"]) for r in perf]); dw = np.array([float(r["data_wait_s"]) for r in perf])
    ax[3].plot(st, it, ".", ms=2, c="tab:green", label="s/step"); ax[3].plot(st, dw, ".", ms=2, c="tab:orange", label="data wait s")
    ax[3].set_xlabel("step"); ax[3].set_ylabel("seconds"); ax[3].legend(fontsize=7, loc="upper left")
    a2 = ax[3].twinx(); a2.plot(st, mem, c="tab:purple"); a2.set_ylabel("max allocated GPU mem [GB] (rank 0)", color="tab:purple")
ax[3].set_title("speed and memory (8 GCDs, rank 0)")
for a in ax:
    for b in bounds:
        a.axvline(b, c="grey", ls=":", lw=1)
fig.tight_layout(); fig.savefig(OUT + "/training_curves.png", dpi=110)
print("saved", OUT + "/training_curves.png")
