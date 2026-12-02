# det_201907: deterministic anemoi downscaler, walps256, July 2019 (plan step 4)

Path: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/README.md`. Debug run, not a quality test. Built and run 2026-11-25.

## Layout
| Folder / file | Contents |
|---|---|
| `configs/det_x_perfect.yaml` | Full training config in one flat file; `# CHANGED` marks every change from the ds-collab example |
| `configs/det_x_parent.yaml` | Loads det_x_perfect and changes 3 lines (run_tag, dataset_x, residual stats) |
| `configs/graph_walps256.yaml` | Graph recipe |
| `scripts/01_residual_stats.py` | Residual stats of y − M·x over the training hours → `datasets/walps256/data/side/sub_walps256/residual_stats_*_train201907.npy` (+ summary JSON with the bilinear RMSE) |
| `scripts/02_build_graph.py` | Hidden 64×64 mesh, graph `.pt` and its checks → `../graphs/walps256_hidden10km.{pt,png,_summary.json}` |
| `scripts/03_dryrun_checks.py` | Login-node checks of config, data, statistics and normalised batch |
| `scripts/05_run_inference.sh` + `anemoi_inference_compat.py` | anemoi-inference on the held-out hours → `inference/<tag>/heldout_201907.{yaml,nc,log}` |
| `scripts/06_plot_metrics.py` | Reads the mlflow file store and perf.csv → `output/<tag>/training_curves.png`, `metrics_summary.json` (also works during training) |
| `scripts/07_evaluate.py` | Held-out scores against y and bilinear, maps, spectra, optional direct-checkpoint cross-check → `eval/` |
| `scripts/08_show_ckpt_stats.py` | Prints the normalisation statistics stored in a checkpoint |
| `scripts/02b_plot_graph.py` | Graph picture with the edges of one hidden node → `../graphs/walps256_hidden10km_edges.png` |
| `scripts/09_merge_mlflow_stores.sh` | One-off: moved the first two runs into the shared store `mlflow/` |
| `scripts/10_pack_zarr_squashfs.sh` | Test b: packs the 4 zarrs into one squashfs file (`datasets/walps256/walps256_zarr_201907.sqsh`) and checks it is bit-identical |
| `configs/det_x_perfect_sqsh.yaml` | Test b: det_x_perfect with `hardware.paths.data: /walps256_sqsh` (squashfs mount) |
| `scripts/mlflow_dashboard.sh` | **Live MLflow dashboard** (ssh tunnel + `mlflow ui`); see docs/training_cycle_map.md §7 |
| `mlflow/` | Shared MLflow file store for all runs (experiment `walps256_det_201907`) |
| `slurm/train_det.sbatch`, `slurm/infer_det.sbatch` | GPU jobs (dev-g, 1 GCD) |
| `pyshims/` | `icecream.py` shim, `apex/` stub, `det_callbacks.py` (PerfMonitor) |
| `patches/anemoi_datasets_xy.py` | 1-line fix of anemoi-datasets 0.5.50 `ZipBase.clone` (bind-mounted; `.orig.py` kept next to it) |
| `output/<tag>/` | checkpoints, perf.csv, hydra config actually used, provenance_<job>.txt (mlflow logs: see `mlflow/`) |
| `docs/training_cycle_map.md` | **How a training cycle works, with file:line references** |
| `docs/DECISIONS.md` | All choices and workarounds |
| `logs/` | Outputs of every script and job |

## How to rerun
```bash
cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907
E="PYTHONPATH=$PWD/pyshims ANEMOI_EXTRA_BINDS=$PWD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py ANEMOI_BASE_SEED=42 MLFLOW_ALLOW_FILE_STORE=true"
RUN="bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh"
env $E $RUN python scripts/01_residual_stats.py
env $E $RUN python scripts/02_build_graph.py
env $E $RUN python scripts/03_dryrun_checks.py det_x_perfect
sbatch slurm/train_det.sbatch det_x_perfect          # ~15 min incl. start-up
env $E $RUN python scripts/06_plot_metrics.py x_perfect
sbatch slurm/infer_det.sbatch x_perfect              # ~2 min
env $E $RUN python scripts/07_evaluate.py x_perfect --crosscheck
```

## Runs
| tag | train job | run id | inference job |
|---|---|---|---|
| x_perfect | 24027790 (13.6 min, 3000 steps) | 8958cdc4756a457e883f3cd3becbe965 | 24028749 (145 h in ~1.5 min) |
| x_parent | 24028300 (13.8 min, 3000 steps) | 4762886a81c44fc7949bc6ef95fcdc36 | not run yet |

## Performance (1 GCD MI250X, batch 1, 65,536 fine points, 34.6 M parameters, bf16-mixed)
Median 0.234 s/step (p90 0.247) · data-loader wait 1.4 ms/step · 4.26 samples/s · peak `max_memory_allocated` 3.53 GB (reserved 5.16 GB of 64 GB) · validation over 145 h takes ~10 s.

## Results: x_perfect, held-out 2019-07-26T00 → 08-01T00 (145 h), from `eval/metrics_x_perfect.csv`
| var | RMSE emulator | RMSE bilinear M·x | ratio | bias emulator |
|---|---|---|---|---|
| huss [kg/kg] | 3.318e-4 | 4.581e-4 | 0.724 | -7.5e-7 |
| pr [kg m-2 s-1] | 7.655e-5 | 9.102e-5 | 0.841 | -1.2e-6 |
| psl [Pa] | 14.40 | 54.28 | 0.265 | 0.55 |
| tas [K] | 0.594 | 1.618 | 0.367 | -0.026 |
| uas [m/s] | 0.552 | 0.667 | 0.827 | 2e-4 |
| vas [m/s] | 0.558 | 0.684 | 0.815 | 2e-4 |

- CHECK A (grid) and CHECK B (145 time stamps) pass exactly. CHECK C (emulator better than bilinear for every variable) **passes**.
- The anemoi-inference scores equal the training-time `val_mse_metric` (for example tas 0.5935 against 0.5929 K), so inference and training agree.
- The direct `predict_step` cross-check in fp32 agrees with anemoi-inference to 1–13 % of the RMSE. The remaining difference comes from GPU bf16 autocast and from the earthkit forcings.
- pr: 44 % of emulator values are slightly negative (no bound in residual space). Clipping at 0 changes the RMSE only slightly (7.653e-5).
- Spectra: tas follows the target down to ~7 km; uas and pr have too little power below ~30 km. That is the expected smoothing of a deterministic MSE model.

## x_parent (switch test only; validation, not inference)
The switch works: same scripts and same speed and memory. Validation RMSE / bilinear: tas 0.60, pr 0.90, huss 0.90, uas 0.91, vas 0.97, **psl 1.11 (worse than bilinear; it rises after step 1200, i.e. overfitting)**. The validation loss does not fall (1.04 → 1.10). This fits the data: the x_parent input is a separate free-running simulation, so much of the residual is not predictable from x with only 25 training days. The real perfect-vs-parent comparison is step 6.

## Test b (2026-11-26): data from one squashfs file instead of 3,117 zarr files
- Packed with `scripts/10_pack_zarr_squashfs.sh`: 69 s, 1 file of 1.86 GB, all 4 zarrs bit-identical to the originals.
- Trained with `sbatch slurm/train_det.sbatch det_x_perfect_sqsh <sqsh>:/walps256_sqsh:image-src=/` (job 24041388, run `x_perfect_sqsh`), with the same settings as x_perfect.

| | x_perfect (zarr folder) | x_perfect_sqsh (squashfs) |
|---|---|---|
| median s/step | 0.2345 | 0.2351 |
| median data-loader wait | 1.43 ms | 1.57 ms |
| peak GPU memory | 3.53 GB | 3.53 GB |
| validation pass | ~10.0 s | ~10.2 s |
| final val RMSE tas / psl | 0.593 K / 14.42 Pa | 0.595 K / 14.42 Pa |

**Conclusion:** reading from squashfs costs nothing measurable (+0.14 ms wait per step, 0.06 % of a step). Training results are the same within GPU run-to-run noise. This is the preferred way to keep the full-period datasets under the scratch file-count limit. Caveats: this was a small dataset that fits in the page cache, and a squashfs cannot be edited (any change needs a repack). The full-domain test (4c) checks the read side at full size.
