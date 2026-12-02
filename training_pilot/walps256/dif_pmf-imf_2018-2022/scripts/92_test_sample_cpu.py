#!/usr/bin/env python3
"""
92_test_sample_cpu.py -- CPU test of the member-batching code path of 11_sample_2022.py, on a LOGIN node, before any GPU job.
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/92_test_sample_cpu.py
Run  : (on a login node, data through the Lustre-backed mount; ~2-5 min)
       cd .../diff_2018-2022; ANEMOI_EXTRA_BINDS=<sqsh>:/walps256_sqsh:image-src=/ PYTHONPATH=pyshims \
       bash ../../../env/containers/run.sh python scripts/92_test_sample_cpu.py
Uses the 6a deterministic x_perfect checkpoint (1-step sampler stored in it). For one hour it draws M=2 "members"
exactly as 11_sample_2022.py does (v2: one call per member) and checks:
  T0 (history) v1 tried ONE batched call with the inputs repeated along the ensemble axis -> IndexError in
     khop_edges.drop_unconnected_src_nodes (edge-sharded mapper assumes one sample per call). Kept as --batched to re-test.
  T1 output shape has M on axis -3 and (65536, 6) at the end; T2 both members equal the 6a 2022 prediction for that hour
  within bf16-free CPU tolerance (deterministic model -> members must be identical to each other and to 05's output, up to
  the bf16 used in 05); T3 the noise_scheduler_params override path (num_steps) is accepted.
"""
import contextlib, glob, io, warnings, numpy as np, torch
RD6A = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_pmf-imf_2018-2022"
SQ = "/walps256_sqsh"
from anemoi.datasets import open_dataset
xd = open_dataset(f"{SQ}/eurocities-x-perfect-walps256-2018-2022.zarr"); fd = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022.zarr")
dates = xd.dates.astype("datetime64[s]")
i = int(np.where(dates == np.datetime64("2022-07-18T12:00:00"))[0][0])
ck = glob.glob(f"{RD6A}/output/det6a_x_perfect/checkpoint/*/inference-last.ckpt")[0]
model = torch.load(ck, map_location="cpu", weights_only=False).eval()
torch.set_num_threads(16)
import sys
M = 2
xl = torch.from_numpy(np.ascontiguousarray(xd[i][:, 0, :].T, dtype=np.float32)); xh = torch.from_numpy(np.ascontiguousarray(fd[i][:, 0, :].T, dtype=np.float32))
outs = []
for mm in range(1 if "--batched" in sys.argv else M):
    E = M if "--batched" in sys.argv else 1
    a_ = xl[None, None, None].expand(1, 1, E, *xl.shape).contiguous(); b_ = xh[None, None, None].expand(1, 1, E, *xh.shape).contiguous()
    torch.manual_seed(mm)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outs.append(model.predict_step(a_, b_, noise_scheduler_params={"num_steps": 1}).float().reshape(E, 65536, 6))
o = torch.cat(outs)[:, None]   # (M, 1, 65536, 6)
o = o.float(); print("T1 output shape", tuple(o.shape), "OK" if (o.shape[0] == M and tuple(o.shape[-2:]) == (65536, 6)) else "FAIL")
mem = o.reshape(M, 65536, 6).permute(0, 2, 1).numpy()
ref = np.load(f"{RD6A}/inference/det6a_x_perfect/inference-last/pred_2022-07.npy", mmap_mode="r")[i - int(np.where(dates == np.datetime64("2022-07-01T00:00:00"))[0][0])]
d01 = np.abs(mem[0] - mem[1]).max(axis=1); dref = [float(np.abs(mem[0, v] - ref[v]).max() / (np.abs(ref[v]).std() + 1e-30)) for v in range(6)]
print("T2 member0 vs member1 max |diff| per var", d01.tolist())
print("T2 member0 vs 6a pred (bf16) max |diff| / std per var", [round(x, 4) for x in dref], "OK" if max(dref) < 0.05 else "CHECK")
print("T3 num_steps override accepted: OK")
