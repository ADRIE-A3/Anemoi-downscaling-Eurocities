#!/usr/bin/env python
"""gpu_smoke.py -- one-GCD GPU smoke test of the anemoi LUMI environment.
Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/gpu_smoke.py
Run via gpu_smoke.sbatch (dev-g, 1 GCD). Checks:
  G1 torch sees exactly one GPU (MI250X GCD, gfx90a), HIP version
  G2 fp32 + bf16 matmul on GPU agrees with CPU
  G3 a hand-written Triton kernel (vector add) compiles and is exact
  G4 torch.compile (inductor -> Triton) of a small function agrees with eager
  G5 RCCL: single-rank process group (backend nccl) all_reduce
  G6 the walps256 zarrs open with anemoi-datasets; one y date and the
     interpolated x date go to the GPU; peak GPU memory reported
  G7 anemoi graphs/models/training/inference import (versions recorded)
Writes tests/reports/gpu_smoke_<jobid>.json; exits 1 on any FAIL.
"""
import json, os, sys, time, traceback
R = {"checks": {}, "env": {k: os.environ.get(k) for k in ["SLURM_JOB_ID", "SLURMD_NODENAME", "ROCR_VISIBLE_DEVICES",
     "HIP_VISIBLE_DEVICES", "PYTORCH_HIP_ALLOC_CONF", "MIOPEN_USER_DB_PATH", "TRITON_CACHE_DIR", "NCCL_SOCKET_IFNAME"]}}
def check(name, fn):
    t = time.time()
    try:
        info = fn(); ok = True
    except Exception as e:
        info = repr(e); ok = False; traceback.print_exc()
    R["checks"][name] = {"ok": ok, "info": info, "s": round(time.time() - t, 2)}
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)

import torch
dev = torch.device("cuda:0")
def g1():
    assert torch.cuda.is_available(), "cuda/hip not available"
    n = torch.cuda.device_count(); p = torch.cuda.get_device_properties(0)
    assert n == 1, f"device_count={n}"
    return dict(torch=torch.__version__, hip=torch.version.hip, n=n, name=p.name,
                arch=getattr(p, "gcnArchName", None), mem_GiB=round(p.total_memory / 2**30, 1))
check("G1 gpu visible", g1)

def g2():
    torch.manual_seed(0); a = torch.randn(2048, 2048); b = torch.randn(2048, 2048)
    ref = a @ b; g = (a.to(dev) @ b.to(dev)).cpu()
    e32 = ((g - ref).abs().max() / ref.abs().max()).item()
    gb = (a.to(dev, torch.bfloat16) @ b.to(dev, torch.bfloat16)).float().cpu()
    eb = ((gb - ref).abs().max() / ref.abs().max()).item()
    torch.cuda.synchronize(); t = time.time()
    x = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    for _ in range(10): y = x @ x
    torch.cuda.synchronize(); tf = 10 * 2 * 8192**3 / (time.time() - t) / 1e12
    assert e32 < 1e-3 and eb < 3e-2, (e32, eb)
    return dict(rel_err_fp32=e32, rel_err_bf16=eb, bf16_TFLOPs=round(tf, 1))
check("G2 matmul", g2)

# Triton resolves names used inside a @triton.jit body (tl) from MODULE globals, so the
# import and the kernel definition must be at module level.
import triton, triton.language as tl
@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); offs = pid * BLOCK + tl.arange(0, BLOCK); m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)
def g3():
    n = 1_000_003; x = torch.rand(n, device=dev); y = torch.rand(n, device=dev); o = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    assert torch.equal(o, x + y)
    return dict(triton=triton.__version__)
check("G3 triton kernel", g3)

def g4():
    f = lambda x: torch.nn.functional.gelu(x) * torch.sigmoid(x) + x.pow(2).mean(-1, keepdim=True)
    x = torch.randn(4096, 512, device=dev)
    cf = torch.compile(f); e = (cf(x) - f(x)).abs().max().item()
    assert e < 1e-4, e
    return dict(max_abs_err=e)
check("G4 torch.compile", g4)

def g5():
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29511")
    dist.init_process_group("nccl", rank=0, world_size=1)
    t = torch.ones(1024, device=dev); dist.all_reduce(t); torch.cuda.synchronize()
    v = torch.cuda.nccl.version() if hasattr(torch.cuda, "nccl") else None
    dist.destroy_process_group(); assert t.sum().item() == 1024
    return dict(rccl_version=str(v))
check("G5 rccl single rank", g5)

def g6():
    import numpy as np, scipy.sparse as sp
    from anemoi.datasets import open_dataset
    W = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256"
    torch.cuda.reset_peak_memory_stats()
    out = {}
    for g in ["y", "x-perfect", "x-parent", "f"]:
        d = open_dataset(f"{W}/data/zarr/eurocities-{g}-walps256-201907.zarr")
        t = time.time(); a = d[600]; out[g] = dict(shape=list(d.shape), read_s=round(time.time() - t, 3))
        if g == "y": y = torch.from_numpy(np.ascontiguousarray(a[:, 0, :])).to(dev)
        if g == "x-perfect": x = a[:, 0, :]
    M = sp.load_npz(f"{W}/data/side/sub_walps256/interp_x_to_y.npz").tocsr().astype(np.float32)
    Mt = torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                 torch.from_numpy(M.data), size=M.shape, device=dev)
    xi = (Mt @ torch.from_numpy(np.ascontiguousarray(x.T)).float().to(dev)).T    # (6, 65536)
    rms = ((y - xi) ** 2).mean(-1).sqrt().cpu().numpy()
    out["rms_y_minus_Mx_perfect_date600"] = dict(zip(["huss", "pr", "psl", "tas", "uas", "vas"], [float(r) for r in rms]))
    out["peak_gpu_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    assert np.isfinite(rms).all()
    return out
check("G6 walps256 zarrs on gpu", g6)

def g7():
    from importlib.metadata import version
    import anemoi.graphs, anemoi.models, anemoi.training, anemoi.inference, torch_geometric
    return {m: version(m) for m in ["anemoi-graphs", "anemoi-models", "anemoi-training", "anemoi-inference",
                                     "anemoi-datasets", "anemoi-utils", "anemoi-transform", "torch-geometric",
                                     "pytorch-lightning", "zarr", "numpy"]}
check("G7 anemoi imports", g7)

R["all_ok"] = all(c["ok"] for c in R["checks"].values())
os.makedirs("/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/reports", exist_ok=True)
fn = f"/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/reports/gpu_smoke_{os.environ.get('SLURM_JOB_ID','nojob')}.json"
json.dump(R, open(fn, "w"), indent=1, default=str)
print("report:", fn); print("ALL OK" if R["all_ok"] else "SOME CHECKS FAILED"); sys.exit(0 if R["all_ok"] else 1)
