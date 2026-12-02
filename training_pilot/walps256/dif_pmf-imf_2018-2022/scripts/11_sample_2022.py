#!/usr/bin/env python3
"""
11_sample_2022.py -- draw diffusion ensemble members for chosen hours of 2022 with a step-6b checkpoint, on GPU.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/11_sample_2022.py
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
  v4 (2026-12-01): TIME-COHERENT SAMPLING options (report_6b_baseline.md 10.2 fix 1; default behaviour unchanged):
    --churn C   overrides the sampler's S_churn (checkpoint value 2.5) via predict_step(sampler_params={"S_churn": C}).
                With C = 0 the Heun sampler adds no fresh noise during the steps, so a member is a fixed smooth function of
                (input, starting noise). anemoi draws the starting noise with ONE torch.randn call
                (downscaler_encoder_processor_decoder.py sample(): y_init = torch.randn(shape) * sigmas[0]).
    --noise independent (default): starting noise from torch.manual_seed as in v3 (so with --churn 0 the starting noise of
                each hour/member is identical to the v3 draw; only the churn differs).
            frozen: every hour of a member uses the same starting noise z_m (drawn once per member).
            ar1   : z_m(t) = rho z_m(t-1) + sqrt(1 - rho^2) eps_m(t), rho = exp(-1/tau), --tau in hours (v5: also per variable,
                    e.g. --tau huss=6,pr=2,psl=6,tas=6,uas=3,vas=3; then rho is a vector over the last (variable) axis of the noise); z_m(first hour of a
                    contiguous run of selected hours) = eps_m(that hour). At every hour z_m(t) is still N(0, I), so each hour
                    remains a valid draw; only the link between consecutive hours changes.
            eps_m(t) comes from a CPU torch.Generator seeded with (seed * 1_000_003 + zarr index) * 101 + member + 7 (frozen:
            zarr index of the first selected hour), float64, shape (1, 1, 1, 65536, 6). Each rank recomputes the AR(1)
            recurrence from the start of the contiguous run that contains its first hour, so the draw does not depend on the
            rank split. For frozen/ar1 the sampler's torch.randn call is replaced during predict_step by a wrapper that
            returns z_m(t) for the one call with the starting-noise shape (asserted to happen exactly once per call); any
            other randn call (churn > 0) passes through unchanged.
    --zarr-suffix S  read eurocities-{x,f}-walps256-2018-2022S.zarr (e.g. -tebfix with DATA_SQSH = the tebfix image);
    --x-zarr P       explicit input zarr (relative to /walps256_sqsh, e.g. ../cityfree_sqsh/<zarr>), overrides the tag rule.
"""
import argparse, contextlib, glob, hashlib, io, json, os, time, warnings
import numpy as np
import torch

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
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
ap.add_argument("--churn", type=float, default=None, help="override S_churn of the checkpoint sampler (v4)")
ap.add_argument("--noise", choices=("independent", "frozen", "ar1"), default="independent", help="starting-noise mode (v4)")
ap.add_argument("--tau", type=str, default=None, help="AR(1) decorrelation time in hours (--noise ar1, v4); v5: one value or var=value list")
ap.add_argument("--zarr-suffix", default="", help="e.g. -tebfix: read eurocities-{x,f}-walps256-2018-2022<suffix>.zarr (v4, 6c)")
ap.add_argument("--x-zarr", default=None, help="input zarr path relative to /walps256_sqsh (or absolute); overrides the tag rule (v4)")
a = ap.parse_args()
assert (a.noise == "ar1") == (a.tau is not None), "--tau is required with --noise ar1 and only allowed there"
XZ = "x-parent" if "parent" in a.tag else "x-perfect"
ck = a.ckpt or sorted(glob.glob(f"{RD}/output/{a.tag}/checkpoint/*/inference-last.ckpt"), key=os.path.getmtime)[-1]
OUTD = f"{RD}/inference/{a.tag}/{a.label}"; os.makedirs(OUTD, exist_ok=True)
rank, ntask = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))

from anemoi.datasets import open_dataset
XP = (a.x_zarr if a.x_zarr.startswith("/") else f"{SQ}/{a.x_zarr}") if a.x_zarr else f"{SQ}/eurocities-{XZ}-walps256-2018-2022{a.zarr_suffix}.zarr"
xd = open_dataset(XP)
fd = open_dataset(f"{SQ}/eurocities-f-walps256-2018-2022{a.zarr_suffix}.zarr")
print("input zarr", XP, "| f zarr suffix", repr(a.zarr_suffix), flush=True)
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
spp = {"S_churn": float(a.churn)} if a.churn is not None else None
M = a.members
SHAPE0 = (1, 1, 1, 65536, 6)
_randn = torch.randn

def eps_draw(key, mm):
    g = torch.Generator(device="cpu"); g.manual_seed((a.seed * 1_000_003 + int(key)) * 101 + mm + 7)
    return torch.randn(SHAPE0, generator=g, dtype=torch.float64)

class StartNoise:
    """Replace torch.randn during one predict_step: the call with the starting-noise shape returns z (once)."""
    def __init__(self, z): self.z, self.used = z, 0
    def __enter__(self):
        def fake(*args, **kw):
            size = tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else tuple(args)
            if size == SHAPE0 and self.used == 0 and "generator" not in kw:
                self.used += 1
                return self.z.to(device=kw.get("device", dev), dtype=kw.get("dtype", torch.float64))
            return _randn(*args, **kw)
        torch.randn = fake; return self
    def __exit__(self, *exc):
        torch.randn = _randn
        if exc[0] is None: assert self.used == 1, f"starting-noise call seen {self.used} times (expected 1)"

NOISE_VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]   # v5: order of the last axis of the starting noise = order of the model output (as stored)
if a.noise == "ar1" and "=" in a.tau:                     # v5: per-variable tau
    _tv = dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in a.tau.split(","))
    assert sorted(_tv) == sorted(NOISE_VARS), f"--tau needs all of {NOISE_VARS}, got {sorted(_tv)}"
    rho = [float(np.exp(-1.0 / _tv[v])) for v in NOISE_VARS]
    RHO = torch.tensor(rho, dtype=torch.float64); SQ = torch.sqrt(1.0 - RHO ** 2)
elif a.noise == "ar1":
    rho = float(np.exp(-1.0 / float(a.tau))); RHO, SQ = rho, float(np.sqrt(1.0 - rho ** 2))
else:
    rho = RHO = SQ = None
run_start = {}          # zarr index -> zarr index of the first hour of its contiguous run within idx_all
r0 = idx_all[0]
for k_, i_ in enumerate(idx_all):
    if k_ > 0 and i_ != idx_all[k_ - 1] + 1: r0 = i_
    run_start[int(i_)] = int(r0)
Z = {}                  # member -> (zarr index, current z)
def start_noise(i, mm):
    if a.noise == "frozen":
        return eps_draw(idx_all[0], mm)
    s0 = run_start[int(i)]
    if mm not in Z or Z[mm][0] != int(i) - 1 or run_start[Z[mm][0]] != s0:
        Z[mm] = (s0, eps_draw(s0, mm))                      # (re)start the recurrence at the run start, spin up to i
    while Z[mm][0] < int(i):
        t_ = Z[mm][0] + 1
        Z[mm] = (t_, RHO * Z[mm][1] + SQ * eps_draw(t_, mm))   # v5: RHO/SQ scalars, or (6,) tensors broadcast over the variable axis
    return Z[mm][1]
print(f"noise mode {a.noise} tau {a.tau} rho {rho} churn override {a.churn}", flush=True)
out = np.lib.format.open_memmap(f"{OUTD}/samples_r{rank}.npy.part", mode="w+", dtype=np.float32, shape=(len(idx), M, 6, 65536))
secs = []
torch.cuda.reset_peak_memory_stats()
t_all = time.time()
for k, i in enumerate(idx):
    xl = torch.from_numpy(np.ascontiguousarray(xd[int(i)][:, 0, :].T, dtype=np.float32))[None, None, None].to(dev)
    xh = torch.from_numpy(np.ascontiguousarray(fd[int(i)][:, 0, :].T, dtype=np.float32))[None, None, None].to(dev)
    for mm in range(M):
        torch.manual_seed((a.seed * 1_000_003 + int(i)) * 101 + mm)
        ctx = StartNoise(start_noise(i, mm)) if a.noise != "independent" else contextlib.nullcontext()
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32), \
             contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), ctx:
            warnings.simplefilter("ignore")
            o = model.predict_step(xl, xh, noise_scheduler_params=nsp, sampler_params=spp)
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
            inference_defaults=str(inf), seed=a.seed, x_zarr=XP, zarr_suffix=a.zarr_suffix, churn_override=a.churn, noise=a.noise, tau_h=a.tau, ar1_rho=rho, noise_vars=NOISE_VARS, script_version=5, rank=rank, ntask=ntask, n_hours=int(len(idx)),
            zarr_index=[int(i) for i in idx], dates=[str(d) for d in dates[idx]], variables=list(xd.variables),
            s_first_call=float(secs[0]), s_per_call=spc, s_per_member_hour=spc,
            gpu_h_per_member_hour=spc / 3600 / 2,   # LUMI bills 1 GPU-h per 2 GCD-h (D26)
            peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9, wall_s=time.time() - t_all)
json.dump(info, open(f"{OUTD}/samples_r{rank}.json", "w"), indent=1)
print(f"rank {rank}: {len(idx)} h x {M} members in {time.time() - t_all:.0f} s; {spc:.2f} s per member-hour (one call), "
      f"peak {info['peak_gpu_mem_gb']:.1f} GB", flush=True)
