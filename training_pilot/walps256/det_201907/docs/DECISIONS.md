# DECISIONS — step 4, deterministic walps256 debug run (det_201907)

Path on LUMI: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/docs/DECISIONS.md`. Each decision gives the choice, the alternatives and the reason. **[ask]** marks items worth confirming with you or with Eliott.

## Data and split
1. **Split inside July 2019:** train 07-01T01 → 07-25T23 (599 h); validate and run inference on 07-26T00 → 08-01T00 (145 h), as in the handoff. In this debug run validation = held-out = test. There is no separate test set.
2. **Residual statistics from the training hours only** (`01_residual_stats.py`). The x and f statistics come from the zarr (all of July). The plan accepts this for step 4, but step 6 must use 2018–2021 only (D8).
3. **Interpolation matrix** = the existing `interp_x_to_y.npz` (bilinear, 4 weights per row). It is passed as `hardware.files.truncation`. The model calls it `A_down`, but here it interpolates *up* to 2.5 km. `truncation_inv: null`, because this model class does not use the inverse matrix.

## Normalisation
4. **pr: `std`** (no mean shift). **Trig and insolation fields: `none`**, since they are already O(1). **Statics** (orog, orog_diff, land/sea fraction, sfturf): **`mean-std`**. The example uses `max` for z and slor. Alternative: `max` for orog. mean-std was chosen because orog_diff is signed.
5. **No output bounding** (ReLU) for pr or huss. The network predicts the *residual*, which may be negative, so a bound in residual space would be wrong. Negative values of the full field are counted and clipped only in `07_evaluate.py`. **[ask]** Is there a ds-collab mechanism for bounding *after* M·x is added back?

## Graph
6. **Hidden mesh = every 4th fine point, offset 2** (64×64 = 4,096 nodes, ~10 km). Alternative: the 12.5 km coarse points (3,249). Those extend 2 cells beyond the target domain and are not aligned with it. The chosen mesh lies inside the domain and is regular.
7. **Encoder** CutOffEdges with factor 0.8 (~7.9 km max). Each fine point connects to ≥1 hidden node, which is checked. **Decoder** KNN k=3, as in the example. **Processor** CutOff 1.5 × 10 km, giving 4–9 neighbours. Alternative: multi-scale edges for longer range, which TriNodes provide in the global example. With 8 layers of ~14 km hops the receptive field is ~110 km, which is small for 640 km but enough for a debug run. **[ask]** What does Météo-France use for the LAM processor graph?
8. **Node weights = `UniformWeights`**, not `SphericalAreaWeights`. On a limited area, the spherical Voronoi cells at the domain edge are open, which would give huge loss weights to boundary points.

## Model and training
9. **Deterministic = `training_approach: deterministic`**. The code fixes σ = 5e5 (`downscaler.py:245`), so the network sees pure noise as one input and is trained with plain MSE. This differs slightly from the handoff's "no diffusion noise": the noise channel is there but carries no information.
10. **Inference with 1 Heun step from σ = 5e5 to 0** (manual schedule, S_churn = 0), stored in `model.model.diffusion.inference_defaults`. That returns the network output exactly. The default 80-step Karras schedule would be wrong for a model trained at a single σ.
11. **Model size:** 512 channels as in the example, **8 processor layers** (the example has 16), 34.6 M parameters. This keeps the run short.
12. **Optimiser:** lr 5e-4 (example 1e-3), 200 warm-up steps, cosine decay to 3e-7 over 3000 steps; batch 1; bf16-mixed. The lower lr is a safety margin for a short single-GPU run.
13. **Loss weights:** all 6 variables weight 1, since each is std-normalised. The example's weights are for other variable names (2t, 10u, …) and would not apply.
14. **Checkpoints:** the last 2 per-epoch, 1 time-based and `last`, to stay under the scratch file quota.
15. **Logging:** offline MLflow file store. CSV is not a logger option in this code; wandb and tensorboard are off. `system: False`, because the mlflow GPU monitor targets NVIDIA. Speed and memory come from our `PerfMonitor` callback.
16. **Seed:** `ANEMOI_BASE_SEED=42` for all runs, so they are reproducible.

## Workarounds for the software stack (none changes the venv; all are scoped to det_201907)
17. `pyshims/icecream.py`: ds-collab `cutoff.py:16` imports the undeclared debug-print package `icecream`.
18. `pyshims/apex/__init__.py`: timm imports apex, and the image's apex imports aiter, which tries to JIT-compile and crashes (there is no compiler in the container). The stub raises ImportError, so timm uses its normal fallback.
19. `check_compatibility: false` in the dataloader zip: anemoi-datasets 0.5.50 otherwise requires identical variables in x, f and y.
20. `patches/anemoi_datasets_xy.py`: a 1-line fix of an anemoi-datasets 0.5.50 bug (`ZipBase.clone` drops `options`, so date subsetting of a Zip crashes). It is bind-mounted over the original via `ANEMOI_EXTRA_BINDS`, and `diff` shows exactly 1 changed line.
21. `MLFLOW_ALLOW_FILE_STORE=true`: mlflow 3.x refuses the plain file store otherwise.
22. `scripts/anemoi_inference_compat.py`: anemoi-inference imports `anemoi.transform.variables.variables`, which was renamed to `from_dict` in anemoi-transform 0.5.1. The wrapper adds a module alias.
23. `05_run_inference.sh` keeps `/scratch/...` paths, because `readlink -f` gives `/pfs/...`, which is not bound in the container.

24. **One shared MLflow store** `det_201907/mlflow/` for all runs, so runs can be compared in one dashboard. This was added after the first two runs (2026-11-25), which were *moved* there by `scripts/09_merge_mlflow_stores.sh`. Moved rather than copied because each run is about 555 small files and scratch is near its file-count limit. Notes remain at the old places (`output/<tag>/logs/MLFLOW_MOVED.txt`).
25. **Dashboard tool kept separate from the training venv:** full mlflow 3.18.0 in `/scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv.sqsh`, 1 file of 47 MB, built inside the same pytorch image with `--system-site-packages`. The unpacked version had 8,969 files and was removed after packing. The server listens only on 127.0.0.1 and is reached through your own ssh tunnel.

26. **Training data from squashfs (test b, 2026-11-26).** Keep 1-hour zarr chunks and pack each finished dataset into one squashfs file, mounted read-only in the container. This was preferred over 24-hour chunks, which would multiply the read volume per sample by 24 because the dataloader reads one shuffled hour per step. Measured on walps256: no speed difference (0.235 s/step and 1.4–1.6 ms data wait both ways). `slurm/train_det.sbatch` takes the mount as an optional 2nd argument.

**For the next venv tag (D20):** add icecream, block apex, pin or patch anemoi-datasets (Zip.clone) and fix the anemoi-transform import. Items 17–22 should go on the Eliott list.

27. **Full-domain (1420x1420) memory layout, project-wide (4c memtest, 2026-11-26; details in `training_pilot/full1420/memtest_201907/docs/memtest_summary_all.md`).** For every full-domain training config: `model.encoder.shard_strategy: edges`, `model.decoder.shard_strategy: edges`, `model.encoder/decoder.num_chunks: 4`, `hardware.num_gpus_per_model: 1`, data parallel over all GCDs (8 per LUMI-G node). Reason: with the default `heads` the chunk setting is ignored (anemoi block.py ~733 calls `attention_block(num_chunks=1)`) and one sample needs 4 GCDs (11.6 GCD-s/sample); with `edges` + 4 chunks one sample fits on 1 GCD (31.8 of 64 GB, 6.06 GCD-s/sample), 8 copies per node cost 1.3% extra. Measured for the step-4 model (512 channels, 8 processor layers, 4 heads, deterministic). Re-measure before changing model size. The walps256 configs keep `heads` (1 GCD fits anyway).

28. **Project-wide: GPU budget and learning rate when scaling up (2026-11-26).**
    (a) All GPU-hours are charged to the shared budget of project_465003133 (used by the whole team). `lumi-allocations` on 2026-11-26 18:10: 216,101 / 375,000 GPU-h used (57.6%), so ~158,900 left for everyone. One paper-like full-domain training (~3,750 GPU-h for the step-4 model size, D27) is ~2.4% of what is left; plan large runs with the team. Report job costs from `sacct` run time x allocated GCDs (1 GPU-h = 2 GCD-h), not from time limits.
    (b) anemoi scales the learning rate itself: effective lr = num_nodes x num_gpus_per_node x `training.lr.rate` / num_gpus_per_model (`anemoi/training/train/tasks/base.py` ~234; logged as "Effective learning rate" at start). `lr.rate` is therefore per model copy. walps256 (1 GCD): 5e-4 effective. On 1 node with 8 copies the same config gives 4e-3, on 8 nodes 3.2e-2. When moving to more copies, choose the target effective lr (and with it the effective batch = number of copies) explicitly and set `lr.rate = target / copies`; check the logged value. The paper used 4 GPUs with total batch 4.

27b. **Amendment to D27 (round 5, 2026-11-27):** also set `model.processor.num_chunks` = `model.processor.num_layers` (each processor layer its own checkpoint). For the step-4 model this lowers the peak from 31.8 to 25.7 GB and is 3% faster (5.87 vs 6.06 s/step). It is what lets the paper-size model (16 layers, 8 heads, 62.2M) fit on 1 GCD (8.50 s/step, 27.2 GB, ~5,200 GPU-h for 4.4M samples). 1024 channels fits on 1 GCD only just (62.4 of 64 GB reserved); the 1024/16/16 ds-collab default needs 2 GCDs (~16,000 GPU-h).
