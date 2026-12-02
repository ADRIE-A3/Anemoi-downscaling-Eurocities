#!/usr/bin/env python3
"""
05_predict_2022.py -- downscale every hour of 2022 with a trained step-6a checkpoint (deterministic), on GPU.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/scripts/05_predict_2022.py
Run  : sbatch slurm/predict_6a.sbatch <run_tag> [inference checkpoint]   (1 node, 8 tasks = 8 GCDs, ~10-20 min)
       Each task (SLURM_PROCID r of SLURM_NTASKS n) handles the months m with (m - 1) % n == r.
WHY NOT anemoi-inference: this calls the model's own predict_step on exactly the inputs the training/validation loop
  sees (x zarr + ALL 14 f channels from the f zarr). anemoi-inference recomputes the 9 time/position forcings with
  earthkit, which in step 4 differed by 1-13% of the RMSE (det_201907 README, --crosscheck). For the 6a scores we want
  the model as trained. The anemoi-inference path (used later for the ensemble production) is checked separately.
WHAT IT DOES
  - loads output/<run_tag>/checkpoint/<run_id>/inference-last.ckpt (or the given inference-*.ckpt) with torch.load
    (pickled model + metadata, written by anemoi diagnostics/callbacks/checkpoint.py), .eval().cuda()
  - for each hour of its months: xl = x[t] (1,1,3249,6), xh = f[t] (1,1,65536,14), raw physical units;
    out = model.predict_step(xl, xh) under torch.autocast(cuda, bfloat16) as in validation (bf16-mixed),
    unless --fp32. Deterministic sampler: 1 Heun step from sigma 5e5 (inference_defaults stored in the checkpoint).
  - writes inference/<run_tag>/<ckpt label>/pred_2022-MM.npy  (float32, shape (hours, 6, 65536), physical units,
    variable order huss pr psl tas uas vas) + pred_2022-MM.json (dates, checkpoint, md5 of the checkpoint, timing)
  The data are read from the squashfs mounted at /walps256_sqsh (staged into RAM by the sbatch).
"""
import argparse, glob, hashlib, json, os, time
import numpy as np
import torch

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022"
SQ = "/walps256_sqsh"
ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--ckpt", default=None); ap.add_argument("--fp32", action="store_true")
ap.add_argument("--months", default="1-12", help="e.g. 1-12 or 7")
a = ap.parse_args()
XZ = "x-parent" if "parent" in a.tag else "x-perfect"
ck = a.ckpt or sorted(glob.glob(f"{RD}/output/{a.tag}/checkpoint/*/inference-last.ckpt"), key=os.path.getmtime)[-1]
label = os.path.basename(ck).replace(".ckpt", "") + ("_fp32" if a.fp32 else "")
OUTD = f"{RD}/inference/{a.tag}/{label}"; os.makedirs(OUTD, exist_ok=True)
rank, ntask = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
lo, hi = (int(a.months.split("-")[0]), int(a.months.split("-")[1])) if "-" in a.months else (int(a.months), int(a.months))
months = [m for m in range(lo, hi + 1) if (m - 1) % ntask == rank]
print(f"rank {rank}/{ntask}: tag {a.tag} ckpt {ck} months {months} fp32={a.fp32}", flush=True)
if not months:
    raise SystemExit(0)

from anemoi.datasets import open_dataset
xd = open_dataset(f"{SQ}/eurocities-{XZ}-walps256-2018-2022.zarr")
fd = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022.zarr")
dates = xd.dates.astype("datetime64[s]")
assert (fd.dates.astype("datetime64[s]") == dates).all()
h = hashlib.md5()
with open(ck, "rb") as fh:
    for b in iter(lambda: fh.read(1 << 24), b""):
        h.update(b)
ckmd5 = h.hexdigest()
model = torch.load(ck, map_location="cpu", weights_only=False).eval().cuda()
dev = torch.device("cuda")
for m in months:
    ym = np.datetime64(f"2022-{m:02d}")
    idx = np.where(dates.astype("datetime64[M]") == ym)[0]
    out = np.lib.format.open_memmap(f"{OUTD}/pred_2022-{m:02d}.npy.part", mode="w+", dtype=np.float32, shape=(len(idx), 6, 65536))
    t0 = time.time()
    for k, i in enumerate(idx):
        xl = torch.from_numpy(np.ascontiguousarray(xd[int(i)][:, 0, :].T, dtype=np.float32))[None, None].to(dev)
        xh = torch.from_numpy(np.ascontiguousarray(fd[int(i)][:, 0, :].T, dtype=np.float32))[None, None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32):
            o = model.predict_step(xl, xh)
        out[k] = o.float().reshape(-1, 6).T.cpu().numpy()
    out.flush(); del out
    os.replace(f"{OUTD}/pred_2022-{m:02d}.npy.part", f"{OUTD}/pred_2022-{m:02d}.npy")
    dt = time.time() - t0
    json.dump(dict(tag=a.tag, checkpoint=ck, checkpoint_md5=ckmd5, fp32=a.fp32, month=f"2022-{m:02d}", n_hours=int(len(idx)),
                   first=str(dates[idx[0]]), last=str(dates[idx[-1]]), seconds=dt, s_per_hour=dt / len(idx),
                   variables=list(xd.variables)), open(f"{OUTD}/pred_2022-{m:02d}.json", "w"), indent=1)
    print(f"rank {rank}: 2022-{m:02d} {len(idx)} h in {dt:.0f} s ({dt / len(idx):.3f} s/h)", flush=True)
print(f"rank {rank}: done", flush=True)
