#!/usr/bin/env python3
"""
08_show_ckpt_stats.py -- print the normalisation statistics stored INSIDE a checkpoint.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/08_show_ckpt_stats.py
Run  : PYTHONPATH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 08_show_ckpt_stats.py <inference-*.ckpt>
       (login node, CPU, ~30 s)
WHAT IT SHOWS
  The model normalises with buffers _norm_mul (=1/std) and _norm_add (=-mean/std), one pair per dataset
  (input_lres = x, input_hres = f, output = residual target), built by
  anemoi/models/preprocessing/multi_dataset_normalizer.py:159-199 from the statistics the datamodule gave it.
  This script recovers mean/std from those buffers, so you see exactly what the trained model uses.
  It also prints the stored dataset statistics from the checkpoint metadata and a few config items.
"""
import sys, torch, numpy as np
from anemoi.utils.checkpoints import load_metadata
ck = sys.argv[1]
m = torch.load(ck, map_location="cpu", weights_only=False)
meta = load_metadata(ck)
print("checkpoint:", ck)
print("training_approach:", meta["config"]["training"].get("training_approach"),
      "| residual stats file:", meta["config"]["hardware"]["files"]["residual_statistics"],
      "| x:", meta["config"]["hardware"]["files"]["dataset_x"])
# variable order of the 3 zipped datasets as stored in the checkpoint (= order of the normaliser buffers)
zs = meta["dataset"]["specific"]["datasets"]
names = {"input_lres": zs[0]["variables"], "input_hres": zs[1]["variables"], "output": zs[2]["variables"]}
norm = None
for mod in m.pre_processors.modules():
    if hasattr(mod, "normalizers"):
        norm = mod.normalizers; break
assert norm is not None, "TopNormalizer not found in model.pre_processors"
for ds, n in norm.items():
    mul = n._norm_mul.double().numpy(); add = n._norm_add.double().numpy()
    print("\n[%s]  (method none -> mul=1, add=0)" % ds)
    nm = names.get(ds) or [str(i) for i in range(len(mul))]
    for i, v in enumerate(nm):
        std = 1 / mul[i]; mean = -add[i] / mul[i]
        print("  %-22s mean=% .5e  std=% .5e   (_norm_mul=% .4e _norm_add=% .4e)" % (v, mean, std, mul[i], add[i]))
