#!/usr/bin/env python3
"""
11_sample_2022.py -- draw diffusion ensemble members for chosen hours of 2022 with a step-6b checkpoint, on GPU.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022/scripts/11_sample_2022.py
Run  : sbatch slurm/sample_6b.sbatch <run_tag> <label> [options passed on]   (1 node, 8 tasks = 8 GCDs)
       e.g. ... diff6b_smoke smoke40 --days 2022-07-18,2022-08-18 --members 5 --steps 40
WHY NOT anemoi-inference: as in 6a (05_predict_2022.py) we call the model's own predict_step on exactly the inputs the
  training loop sees (x zarr + all 14 f channels from the f zarr), so the scores are those of the model as trained.
WHAT IT DOES
  - loads output/<run_tag>/checkpoint/<run_id>/inference-last.ckpt (or --ckpt), .eval().cuda()
  - selects the hours: --days (whole UTC days, comma list) and/or --blocks (start:end inclusive, ISO hours, comma list)
    and/or --months (comma list of 2022 months, e.g. 1,3,5,7,9,11 for the epoch-selection set), then optional filters
    --day-step K (keep days 1, 1+K, 1+2K, ... of each month), --hours-of-day (comma list of UTC hours) and --every N
    (keep every N-th of the selected hours). Hours are split into contiguous chunks over the 8 ranks.
    v3 (2026-11-29): --months / --day-step / --hours-of-day added for the epoch selection (D6b-10); old options unchanged.
  - per hour and member: xl = x[t] -> (1, 1, 1, 3249, 6); xh = f[t] -> (1, 1, 1, 65536, 14);
    out = model.predict_step(xl, xh, noise_scheduler_params={num_steps}) under bf16 autocast (as in training/validation),
    unless --fp32. Members are drawn ONE AFTER THE OTHER (one sampler call each): a batched call with the inputs repeated
    along the ensemble axis fails in the edge-sharded mapper (khop_edges.drop_unconnected_src_nodes: IndexError, CPU test
    scripts/92_test_sample_cpu.py, 2026-11-28), because the 'edges' path assumes one sample per call (D6b-9).
    The sampler is the one stored in the checkpoint (inference_defaults: karras 88 -> 0.03, rho 7, Heun, churn 2.5);
    --steps overrides only num_steps (20 vs 40 test).
  - reproducible noise: torch.manual_seed((seed * 1_000_003 + zarr index of the hour) * 101 + member) before each call,
    so a given hour/member gets the same draw whatever the rank split.
  - writes inference/<run_tag>/<label>/samples_r<rank>.npy  float32 (hours, M, 6, 65536), physical units, variable order
    huss pr psl tas uas vas, raw (pr NOT clipped; clipping at 0 is done in the evaluation, decision O13/D6b-2)
    + samples_r<rank>.json (dates, zarr indices, checkpoint + md5, steps, members, seconds per call, peak GPU memory).
  The first call of each rank is timed separately (warm-up) and left out of the s/call figure (s per call = s per member-hour).
"""
import argparse, contextlib, glob, hashlib, io, json, os, time, warnings
import numpy as np
import torch

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022"
SQ = "/walps256_sqsh"
ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("label")
ap.add_argument("--ckpt", default=None)
ap.add_argument("--days", default="", help="comma list of UTC days, e.g. 2022-07-18,2022-08-18")
ap.add_argument("--blocks", default="", help="comma list of start:end (inclusive), e.g. 2022-07-11T00:2022-07-24T23")
ap.add_argument("--months", default="", help="comma list of 2022 months, e.g. 1,3,5,7,9,11")
ap.add_argument("--day-step", type=int, default=1, help="keep days 1, 1+K, 1+2K, ... of each month")
ap.add_argument("--hours-of-day", default="", help="comma list of UTC hours to keep, e.g. 0,6,12,18")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--members", type=int, default=5)
ap.add_argument("--steps", type=int, default=None, help="Heun steps (default: the checkpoint's inference_defaults)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--fp32", action="store_true")
a = ap.parse_args()
XZ = "x-parent" if "parent" in a.tag else "x-perfect"
ck = a.ckpt or sorted(glob.glob(f"{RD}/output/{a.tag}/checkpoint/*/inference-last.ckpt"), key=os.path.getmtime)[-1]
OUTD = f"{RD}/inference/{a.tag}/{a.label}"; os.makedirs(OUTD, exist_ok=True)
rank, ntask = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))

from anemoi.datasets import open_dataset
xd = open_dataset(f"{SQ}/eurocities-{XZ}-walps256-2018-2022.zarr")
fd = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022.zarr")
dates = xd.dates.astype("datetime64[s]")
assert (fd.dates.astype("datetime64[s]") == dates).all()
sel = np.zeros(len(dates), bool)
for d in filter(None, a.days.split(",")):
    sel |= dates.astype("datetime64[D]") == np.datetime64(d)
for b in filter(None, a.blocks.split(",")):
    s0, s1 = b.split(":", 1) if b.count(":") == 1 else (b[:13], b[14:])
    sel |= (dates >= np.datetime64(s0)) & (dates <= np.datetime64(s1))
for m in filter(None, a.months.split(",")):
    sel |= dates.astype("datetime64[M]") == np.datetime64(f"2022-{int(m):02d}")
sel &= dates >= np.datetime64("2022-01-01T00")          # 2022 only (held out, D8)
dom = (dates.astype("datetime64[D]") - dates.astype("datetime64[M]")).astype(int) + 1    # day of month 1..31
sel &= (dom - 1) % a.day_step == 0
if a.hours_of_day:
    sel &= np.isin(dates.astype("datetime64[h]").astype(int) % 24, [int(h) for h in a.hours_of_day.split(",")])
idx_all = np.where(sel)[0][::a.every]
assert len(idx_all) > 0, "no hours selected"
idx = np.array_split(idx_all, ntask)[rank]
print(f"rank {rank}/{ntask}: tag {a.tag} ckpt {ck} | {len(idx_all)} hours selected, this rank {len(idx)} "
      f"({str(dates[idx[0]]) if len(idx) else '-'} ..) members {a.members} steps {a.steps or 'ckpt default'} fp32={a.fp32}", flush=True)
if len(idx) == 0:
    raise SystemExit(0)

h = hashlib.md5()
with open(ck, "rb") as fh:
    for b in iter(lambda: fh.read(1 << 24), b""):
        h.update(b)
ckmd5 = h.hexdigest()
model = torch.load(ck, map_location="cpu", weights_only=False).eval().cuda()
dev = torch.device("cuda")
inf = getattr(model.model, "inference_defaults", None)
print("inference_defaults in checkpoint:", inf, flush=True)
nsp = {"num_steps": int(a.steps)} if a.steps else None
M = a.members
out = np.lib.format.open_memmap(f"{OUTD}/samples_r{rank}.npy.part", mode="w+", dtype=np.float32, shape=(len(idx), M, 6, 65536))
secs = []
torch.cuda.reset_peak_memory_stats()
t_all = time.time()
for k, i in enumerate(idx):
    xl = torch.from_numpy(np.ascontiguousarray(xd[int(i)][:, 0, :].T, dtype=np.float32))[None, None, None].to(dev)
    xh = torch.from_numpy(np.ascontiguousarray(fd[int(i)][:, 0, :].T, dtype=np.float32))[None, None, None].to(dev)
    for mm in range(M):
        torch.manual_seed((a.seed * 1_000_003 + int(i)) * 101 + mm)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32), \
             contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o = model.predict_step(xl, xh, noise_scheduler_params=nsp)
        torch.cuda.synchronize(); secs.append(time.time() - t0)
        o = o.float()
        assert o.numel() == 65536 * 6 and tuple(o.shape[-2:]) == (65536, 6), tuple(o.shape)
        out[k, mm] = o.reshape(65536, 6).T.cpu().numpy()
        if k == 0 and mm == 0:
            print(f"rank {rank}: first call (warm-up) {secs[0]:.1f} s, output shape {tuple(o.shape)}", flush=True)
out.flush(); del out
os.replace(f"{OUTD}/samples_r{rank}.npy.part", f"{OUTD}/samples_r{rank}.npy")
spc = float(np.mean(secs[1:])) if len(secs) > 1 else float(secs[0])
info = dict(tag=a.tag, label=a.label, checkpoint=ck, checkpoint_md5=ckmd5, fp32=a.fp32, members=M, steps=a.steps,
            inference_defaults=str(inf), seed=a.seed, rank=rank, ntask=ntask, n_hours=int(len(idx)),
            zarr_index=[int(i) for i in idx], dates=[str(d) for d in dates[idx]], variables=list(xd.variables),
            s_first_call=float(secs[0]), s_per_call=spc, s_per_member_hour=spc,
            gpu_h_per_member_hour=spc / 3600 / 2,   # LUMI bills 1 GPU-h per 2 GCD-h (D26)
            peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9, wall_s=time.time() - t_all)
json.dump(info, open(f"{OUTD}/samples_r{rank}.json", "w"), indent=1)
print(f"rank {rank}: {len(idx)} h x {M} members in {time.time() - t_all:.0f} s; {spc:.2f} s per member-hour (one call), "
      f"peak {info['peak_gpu_mem_gb']:.1f} GB", flush=True)
