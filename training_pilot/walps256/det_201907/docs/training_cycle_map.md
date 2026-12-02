# The anemoi training cycle, step by step (walps256 debug run)

Path on LUMI: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/docs/training_cycle_map.md`

Code versions: anemoi-core `ds-collab` 8e465e5f and anemoi-inference `feat/downscaling-core-lam` 5b3f9cbb, both installed editable in `containers/anemoi-venv-20261125.sqsh`.
A reference such as `train.py:537` means file:line in that code. To read the code on LUMI:
`bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh less /user-software/src/anemoi-core/training/src/anemoi/training/train/train.py`

Real example used throughout: run **x_perfect**, Slurm job 24027790, run id `8958cdc4756a457e883f3cd3becbe965`.

---

## 0. In one picture

```
sbatch slurm/train_det.sbatch det_x_perfect
  └─ srun bash containers/run.sh  anemoi-training train --config-dir=configs --config-name=det_x_perfect
       └─ commands/train.py:75  Train.run()  -> main()                          (CLI entry point)
            └─ train/train.py:584  @hydra.main  -> composes configs/det_x_perfect.yaml
                 └─ train/train.py:586  AnemoiTrainer(config).train()
                      ├─ .graph_data       (train.py:153)  load graphs/walps256_hidden10km.pt
                      ├─ .datamodule       (train.py:113)  open the 3 zarrs, read the statistics
                      ├─ .truncation_data  (train.py:186)  load interp_x_to_y.npz  (= M, called A_down)
                      ├─ .model            (train.py:210)  GraphDiffusionDownscaler + normaliser
                      ├─ .loggers/.callbacks               mlflow file store, checkpoints, PerfMonitor
                      └─ pl.Trainer(...).fit(model, datamodule)   (train.py:541-576)
                           loop: training_step -> _step()  (tasks/downscaler.py:141)
                           every epoch: validation_step over the 145 held-out hours
```

## 1. What starts the training

| What | File | What it does |
|---|---|---|
| Slurm job | `slurm/train_det.sbatch` | Asks for 1 GCD on dev-g and sets the environment (section 9). Writes `output/<tag>/provenance_<jobid>.txt`, then runs `srun`. |
| Container wrapper | `containers/run.sh` | Starts the LUMI PyTorch image, mounts the venv squashfs at `/user-software`, binds `/scratch`. |
| CLI | `anemoi-training train` → `anemoi/training/commands/train.py:72-91` | Passes the extra arguments (`--config-dir`, `--config-name`, overrides such as `training.max_steps=10`) on to Hydra. |
| Hydra main | `anemoi/training/train/train.py:584-586` | Builds a single config object from the YAML plus the overrides, then calls `AnemoiTrainer(config).train()`. |

The config that was actually used, after Hydra filled in every `${...}`, is saved here: `output/x_perfect/hydra/.hydra/config.yaml`.
A copy is also stored inside every checkpoint (`metadata["config"]`).

## 2. Where each part of the config is used

| Config block | Read by | Used for |
|---|---|---|
| `data.forcing`, `data.diagnostic` | `anemoi/models/data_indices/collection.py:29-72` | Variable index lists for the 3 datasets: input_lres, input_hres and output. |
| `data.residual_fields`, `direct_prediction_fields` | `models/downscaler_encoder_processor_decoder.py:110-198` | Which outputs are learned as y − M·x (all 6 here). |
| `data.normalizer` | `models/preprocessing/multi_dataset_normalizer.py:124-199` | The method per variable name: `mean-std`, `std` (for pr) or `none` (for the trig fields). |
| `dataloader.training/validation` | `data/datamodule/singledatamodule.py:177`, `downscalingdatamodule.py:146` | Passed to `open_dataset(...)`: the zip of x, f and y and the date range. |
| `dataloader.batch_size/num_workers` | `singledatamodule.py:241-256` | The PyTorch DataLoader settings. |
| `dataloader.*grid_indices` | `downscalingdatamodule.py:117-137`, `tasks/downscaler.py:70-82` | Which graph nodes hold the data (all of them, `FullGrid`). |
| `dataloader.select_in_hres` | anemoi-inference only, `runners/downscaling.py:264` | The order of the 14 hres inputs at inference time. |
| `hardware.paths/files.graph` | `train.py:153-183` | Loads the graph `.pt`. If the file is missing, the graph is rebuilt from `graph:`. |
| `hardware.files.truncation` | `train.py:186-207` → `models/encoder_processor_decoder.py:83` | The sparse matrix M (x→y, bilinear), stored on the model as `A_down`. The name is confusing: here it interpolates up to the fine grid. |
| `hardware.files.residual_statistics` | `downscalingdatamodule.py:26-93` | Residual mean, std, min and max for the residual_fields. |
| `model.*` | `models/models/downscaler_encoder_processor_decoder.py` (via `AnemoiModelInterface`) | Encoder, processor and decoder sizes and the diffusion parameters. |
| `model.model.diffusion.inference_defaults` | `downscaler_encoder_processor_decoder.py:835-907` | The sampling schedule at inference. Here it is 1 step at σ = 5e5, i.e. deterministic. |
| `training.model_task` | `train.py:239-240` | The LightningModule class: `GraphDiffusionDownscaler` (`tasks/downscaler.py`). |
| `training.training_approach` | `tasks/downscaler.py:68, 231-253` | How σ is drawn. `deterministic` fixes σ at 5e5. |
| `training.training_loss/scalers` | `tasks/base.py` (loss build) | Weighted MSE, with equal variable weights and uniform node weights. |
| `training.lr`, `optimizer` | `tasks/base.py:702-` (`configure_optimizers`) | AdamW with a cosine schedule from timm: 200 warm-up steps, then decay to 3e-7 at step 3000. |
| `training.max_steps`, `precision` | `train.py:541-568` | Settings passed to `pl.Trainer`. |
| `diagnostics.log.mlflow` | `diagnostics/logger.py:25-98` | Offline MLflow file store in `output/<tag>/logs/mlflow/`. |
| `diagnostics.checkpoint` | `diagnostics/callbacks/__init__.py:61-123`, `callbacks/checkpoint.py` | When checkpoints are written and how many are kept. |
| `diagnostics.callbacks` | `diagnostics/callbacks/__init__.py:227` | Our `PerfMonitor` (`pyshims/det_callbacks.py`). |

## 3. Data: from zarr to a batch

1. `open_dataset(config.dataloader.training)` zips 3 zarrs. They stay in this order everywhere:
   `[0]` x (12.5 km, 3,249 pts, 6 vars), `[1]` f (2.5 km forcings, 65,536 pts, 14 vars), `[2]` y (2.5 km target, 6 vars).
2. `DownscalingDataset.__iter__` (`data/dataset/downscalingdataset.py:50-114`) reads one hour, `self.data[i:i+1]`.
   It reshapes the 3 arrays to `(dates, ensemble, gridpoints, variables)` and yields `(x_lres, x_hres, y)`.
3. With the DataLoader (4 workers) each step gets a batch of shape `x (1,1,1,3249,6)`, `f (1,1,1,65536,14)`, `y (1,1,1,65536,6)`.
   Measured data-loader wait: 1.4 ms per step, which is negligible.
4. Epoch length: the 599 training hours are split over 4 workers, 149 each, so one epoch has 596 steps. 3 hours per epoch are skipped, and they differ from epoch to epoch because of the shuffle.

## 4. Statistics: where they are kept, where they are used, how to look at them

| Statistics | Stored in | Used for |
|---|---|---|
| x stats (mean/std/min/max per variable) | in the x zarr, computed at dataset build time, all of July | normalising the interpolated input M·x (`input_lres`) |
| f stats | in the f zarr | normalising the 14 hres inputs (`input_hres`) |
| y stats | in the y zarr | **not used** here, because all 6 outputs are residual fields |
| residual stats of y − M·x | `datasets/walps256/data/side/sub_walps256/residual_stats_x_perfect_train201907.npy`, made by `scripts/01_residual_stats.py` from the **training hours only** | normalising the training target (`output`) |

The chain:
`AnemoiDatasetsDataModule.statistics` (`singledatamodule.py:61`) gives the zarr stats of the 3 datasets.
`DownscalingAnemoiDatasetsDataModule.statistics` (`downscalingdatamodule.py:26-93`) replaces the y stats with the residual stats for each `residual_fields` variable.
The task passes them to `TopNormalizer` (`multi_dataset_normalizer.py:25-70`), which turns them into two buffers per dataset, `_norm_mul = 1/std` and `_norm_add = -mean/std`.
These buffers are part of the model. They are therefore saved in **every checkpoint**: in `last.ckpt` as state-dict entries, and in `inference-*.ckpt` inside the pickled model.

How to look at them:
- **Before training:** `scripts/03_dryrun_checks.py` prints all three tables (CHECK 3), and `logs/03_dryrun_x_perfect.log` has the output. The residual-stats table is also in `logs/01_residual_stats.log` and in `residual_stats_train201907_summary.json`.
- **From a checkpoint** (the statistics the model really uses): `scripts/08_show_ckpt_stats.py <inference-*.ckpt>`.
  It recovers mean and std from the buffers. The output for x_perfect is in `logs/08_ckpt_stats_x_perfect.log`, and it matches the residual-stats file (tas std 1.766 K, pr add = 0).

Caveat for this debug run: the x and f stats from the zarr also cover the validation hours. The plan accepts this for step 4; step 6 needs stats from 2018–2021 only (D8).

## 5. One training step (`tasks/downscaler.py:141-215`)

1. `apply_interpolate_to_high_res(x)`: M·x, with the same sparse matrix as `01_residual_stats.py`.
2. `compute_residuals(y, M·x)`: the target becomes y − M·x for the 6 residual fields.
3. Normalise the 3 tensors with the statistics from section 4.
4. Draw the noise level σ. With `training_approach: deterministic` (line 245) σ is always 5e5.
5. Add noise, `y_noised = target + 5e5·ε`, and call `fwd_with_preconditioning` (`downscaler_encoder_processor_decoder.py:529-550`).
   The EDM factors at σ = 5e5 are c_in ≈ 2e-6, c_skip ≈ 4e-12 and c_out ≈ 1.
   - **In plain words:** the network receives one extra input that is pure random noise and carries no information, and its output is used directly as the prediction.
   - The loss weight (σ²+1)/σ² ≈ 1, so this is plain MSE regression on the normalised residual.
   - Its best answer is the *mean* residual for the given input. That is why the output is smooth.
6. Loss: `WeightedMSELoss` with `general_variable` (all weights 1) and `node_weights` (uniform). It is logged as `train_weighted_mse_loss_step`.
7. Lightning runs backward, gradient clipping at norm 1, then the AdamW step.

## 6. Validation, and what the numbers mean

`validation_step` (`tasks/downscaler.py:270-307`) runs the same `_step` without gradients on the 145 validation hours (07-26T00 → 08-01T00), at the end of every epoch and once at the start as a sanity check. It logs:
- `val_weighted_mse_loss_epoch`: the training loss on the validation hours (normalised units);
- `val_mse_metric/<var>/1`: the MSE per variable in **physical units**, after denormalising (`calculate_val_metrics`, lines 324-374). The residual error equals the full-field error, so √ of this is the RMSE of tas in K, and so on. `sfc_<var>` is the same number under its group name.

## 7. Checking progress *during* training

1. **Live dashboard (MLflow web UI)**, as in the ECMWF course (`5-Anemoi/configs/README.md`, "Logging"). Tested on LUMI on 2026-11-25.
   - All det_201907 runs log to **one shared store**, `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/mlflow/` (`hardware.paths.logs.mlflow`). The first two runs were moved there with `scripts/09_merge_mlflow_stores.sh`.
   - Step 1, from your PC: `ssh -L 5111:localhost:5111 adriaens@lumi-uan01.csc.fi`. Pick one login node; uan01–uan04 all work.
   - Step 2, on that node: `bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/mlflow_dashboard.sh` (foreground, Ctrl-C stops it). Or `... mlflow_dashboard.sh 5111 bg` for the background; it prints the stop command.
   - Step 3: open http://localhost:5111, then experiment `walps256_det_201907`. Tick runs and press **Compare** to see the curves side by side. Refresh during training: the job appends every 10 steps.
   - The server needs about 20–60 s to start. If port 5111 is taken by another user on that node, use another number in both steps.
   - Why a separate tool: the training venv only has `mlflow-skinny`, the client, which writes logs but has no web UI. The dashboard uses full mlflow 3.18.0 from `/scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv.sqsh`, built by `tools/build_mlflow_ui_venv.sh`.
   - Every training job prints these instructions at its start (`slurm/train_det.sbatch`).
2. **Slurm log:** `tail -f logs/train_det_w256_<jobid>.out` shows the Lightning progress bar: step, it/s and `train_weighted_mse_loss_step`.
3. **Speed and memory:** `output/<tag>/perf.csv` gets one row every 10 steps: compute_s, data_wait_s, iter_s, samples_per_s, mem_alloc_GB, max_mem_alloc_GB, and a `val` row per validation pass.
4. **Raw metric files:** `mlflow/<experiment_id>/<run_id>/metrics/<metric name>` are plain text, with lines `<time_ms> <value> <step>`, so `tail` works on them.
5. **Plot without the dashboard:** `bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python scripts/06_plot_metrics.py <tag>` finds the run by its name in the shared store. It writes `output/<tag>/training_curves.png` and prints validation RMSE against bilinear.

## 8. Checkpoints (`output/<tag>/checkpoint/<run_id>/`)

| File | Contents | Used for |
|---|---|---|
| `last.ckpt`, `anemoi-by_epoch-*.ckpt`, `anemoi-by_time-*.ckpt` | Lightning checkpoint: weights, optimiser and LR-scheduler state, and the anemoi metadata (config, data indices, dataset spec) | resuming or forking training (`training.run_id` / `fork_run_id`) |
| `inference-*.ckpt` | `torch.save` of the whole `AnemoiModelInterface`, including normaliser buffers, graph and A_down, plus the metadata (`callbacks/checkpoint.py:159-197`) | anemoi-inference and `07_evaluate.py --crosscheck` |

Kept for this run: the last 2 per-epoch, 1 time-based and `last`, as set in `diagnostics.checkpoint`.

## 9. Inference and the test-set statistics *after* training

1. `slurm/infer_det.sbatch <tag>` runs `scripts/05_run_inference.sh`. That script writes `inference/<tag>/heldout_201907.yaml` and runs `anemoi-inference run` through `scripts/anemoi_inference_compat.py`.
2. `DownscalingRunner` (`anemoi-inference/runners/downscaling.py`):
   - reads x for each hour from the x zarr;
   - builds the 14 hres inputs: the non-constant static fields from the f zarr, and the time and position fields computed by earthkit;
   - calls `model.predict_step` (`downscaler_encoder_processor_decoder.py:681-799`). That function normalises, samples with `inference_defaults` (1 Heun step from σ = 5e5 to 0, which returns the network output exactly), denormalises and adds M·x;
   - writes NetCDF on the 256×256 grid.
3. `scripts/07_evaluate.py <tag> [--crosscheck]` computes the held-out scores. It checks lat/lon and time against the y zarr and computes RMSE and bias for the emulator and for bilinear M·x. It writes `eval/metrics_<tag>.csv` and `eval/eval_<tag>.json` and draws maps and spectra. These are the test-set statistics. In this debug run the held-out hours are the validation hours, so they must match `val_mse_metric/*` from training.

## 10. Environment fixes needed for this code combination (details in DECISIONS.md)

| Problem | Fix (scoped to det_201907; venv unchanged) |
|---|---|
| `icecream` imported by `graphs/edges/builders/cutoff.py:16`, not installed | `pyshims/icecream.py` |
| `import apex` (via timm) makes `aiter` JIT-compile; there is no compiler in the container, so the run crashes | `pyshims/apex/__init__.py` raises ImportError, and timm falls back |
| anemoi-datasets 0.5.50 Zip demands identical variables | `check_compatibility: false` in the dataloader zip |
| anemoi-datasets 0.5.50 `ZipBase.clone` drops `options` (crash on date subsetting) | `patches/anemoi_datasets_xy.py`, a 1-line fix bind-mounted via `ANEMOI_EXTRA_BINDS` |
| anemoi needs a seed | `ANEMOI_BASE_SEED=42` |
| mlflow 3 refuses the file store | `MLFLOW_ALLOW_FILE_STORE=true` |
| anemoi-inference imports `anemoi.transform.variables.variables` (renamed in anemoi-transform 0.5.1) | `scripts/anemoi_inference_compat.py` (module alias) |
