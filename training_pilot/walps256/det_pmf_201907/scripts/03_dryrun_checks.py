#!/usr/bin/env python3
"""
03_dryrun_checks.py -- login-node (CPU) checks of the training config + data pipeline, before any GPU job.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/03_dryrun_checks.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts
       PYTHONPATH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 03_dryrun_checks.py [det_x_perfect]

WHAT IT DOES (each check prints PASS or raises)
  1. Composes the Hydra config exactly like `anemoi-training train --config-dir=../configs
     --config-name=<name>` and resolves it (catches typos / bad interpolations).
  2. Builds AnemoiTrainer(config) -> loads graph .pt, opens the 3 zipped zarrs (training split),
     loads the residual statistics, builds data_indices.   [train.py:49-123]
     Prints #train samples (expect 599) and #valid samples (expect 145), first/last dates.
  3. Prints the statistics the normaliser will use for each dataset:
     input_lres (x zarr stats), input_hres (f zarr stats), output (residual stats for residual_fields).
  4. Draws one training batch from the DownscalingDataset iterator and prints shapes
     [x_lres (1,1,3249,6), x_hres (1,1,65536,14), y (1,1,65536,6)].
  5. Builds the task module (GraphDiffusionDownscaler) and applies the SAME steps as _step():
     interpolate x to fine grid with A_down, residual y - M.x, normalise.
     Prints per-variable mean/std of the normalised target -> should be ~0 / ~1 (pr: mean ~0 too
     since the residual mean is ~0, std ~1). Large values here would mean wrong statistics.
"""
import sys, numpy as np, torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

name = sys.argv[1] if len(sys.argv) > 1 else "det_x_perfect"
CFG = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/configs"
with initialize_config_dir(config_dir=CFG, version_base=None):
    cfg = compose(config_name=name, overrides=["hardware.accelerator=cpu",
                                               f"run_tag=dryrun_checks_{name}",
                                               "diagnostics.log.mlflow.enabled=False"])
OmegaConf.resolve(cfg)
print("CHECK 1 PASS: config composed+resolved:", name, "| x:", cfg.hardware.files.dataset_x,
      "| res stats:", cfg.hardware.files.residual_statistics)

import os; os.environ.setdefault("ANEMOI_TRAINING_CMD", "dryrun")
from anemoi.training.train.train import AnemoiTrainer
tr = AnemoiTrainer(cfg)
dm = tr.datamodule
ntr, nva = len(dm.ds_train.data.dates), len(dm.ds_valid.data.dates)
print(f"CHECK 2: train {ntr} dates {dm.ds_train.data.dates[0]}..{dm.ds_train.data.dates[-1]} | "
      f"valid {nva} dates {dm.ds_valid.data.dates[0]}..{dm.ds_valid.data.dates[-1]}")
assert ntr == 599 and nva == 145
print("CHECK 2 PASS; graph:", {k: tr.graph_data[k].num_nodes for k in ["data", "hidden", "lres"]})
names = [list(d.keys()) for d in dm.ds_train.name_to_index]
st = dm.statistics
for lab, nm, s in zip(["input_lres", "input_hres", "output"], names, st):
    print(f"CHECK 3 stats used for {lab}:")
    for i, v in enumerate(nm):
        print(f"   {v:22s} mean={s['mean'][i]: .5e} std={s['stdev'][i]: .5e}")

# DataLoader workers normally call per_worker_init (utils/worker_init.py); do it by hand here
dm.ds_train.per_worker_init(n_workers=1, worker_id=0)
it = iter(dm.ds_train)
xl, xh, y = next(it)
print("CHECK 4 batch shapes (no batch dim):", tuple(xl.shape), tuple(xh.shape), tuple(y.shape))
assert xl.shape[-2:] == (3249, 6) and xh.shape[-2:] == (65536, 14) and y.shape[-2:] == (65536, 6)

model = tr.model   # GraphDiffusionDownscaler (LightningModule) with normaliser built from the stats above
xl, xh, y = xl[None], xh[None], y[None]     # add batch dim -> (bs, dates, ens, grid, vars)
xi = model.model.model.apply_interpolate_to_high_res(xl[:, 0], grid_shard_shapes=None, model_comm_group=None)[:, None]
yt = model.model.model.compute_residuals(y, xi)
ytn = model.model.pre_processors(yt, dataset="output", in_place=False)
xhn = model.model.pre_processors(xh, dataset="input_hres", in_place=False)
xin = model.model.pre_processors(xi, dataset="input_lres", in_place=False)
print("CHECK 5 normalised tensors (one sample): name  mean  std")
for i, v in enumerate(names[2]):
    print(f"   target residual {v:5s} {ytn[..., i].mean(): .3f} {ytn[..., i].std(): .3f}   raw residual std {yt[..., i].std(): .4e}")
for i, v in enumerate(names[0]):
    print(f"   input M.x       {v:5s} {xin[..., i].mean(): .3f} {xin[..., i].std(): .3f}")
for i, v in enumerate(names[1]):
    print(f"   input hres      {v:22s} {xhn[..., i].mean(): .3f} {xhn[..., i].std(): .3f}")
assert torch.isfinite(ytn).all() and ytn.abs().max() < 1e3
n_par = sum(p.numel() for p in model.parameters())
print(f"CHECK 5 PASS. model parameters: {n_par/1e6:.2f} M")
