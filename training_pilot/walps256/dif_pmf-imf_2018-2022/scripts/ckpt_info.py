#!/usr/bin/env python3
"""
ckpt_info.py -- print where a run stands: run_id, global_step and epoch of its newest last.ckpt (JSON on stdout).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/ckpt_info.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/containers/run.sh python scripts/ckpt_info.py <run_tag> [--shell]
       (login node or inside a job; ~5-20 s, the checkpoint is memory-mapped, not read whole)
Used by slurm/train_6b.sbatch (decides resume or fresh start) and slurm/submit_chain.sh (decides the next target).
--shell: one line "<run_id or -> <global_step> <n_run_dirs>" for bash `read` (the scripts use this, so the host needs no
  python3: smoke job 24075384 stopped silently when the batch script parsed the JSON with the compute node's python3).
Output: {"run_tag":..., "run_id": null | "<mlflow run id>", "ckpt": path | null, "global_step": int, "epoch": int,
         "n_run_dirs": int}
  No checkpoint -> run_id null, global_step 0. More than one run dir with a last.ckpt -> the newest is used and
  n_run_dirs > 1 is reported (train_6b.sbatch then stops, so two lineages are never mixed silently).
"""
import glob, json, os, sys
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
tag = sys.argv[1]
cands = sorted(glob.glob(f"{RD}/output/{tag}/checkpoint/*/last.ckpt"), key=os.path.getmtime)
out = dict(run_tag=tag, run_id=None, ckpt=None, global_step=0, epoch=0, n_run_dirs=len(cands))
if cands:
    import torch
    p = cands[-1]
    try:
        c = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        c = torch.load(p, map_location="cpu", weights_only=False)
    out.update(run_id=os.path.basename(os.path.dirname(p)), ckpt=p, global_step=int(c.get("global_step", -1)),
               epoch=int(c.get("epoch", -1)))
if "--shell" in sys.argv:
    print(out["run_id"] or "-", out["global_step"], out["n_run_dirs"])
else:
    print(json.dumps(out))
