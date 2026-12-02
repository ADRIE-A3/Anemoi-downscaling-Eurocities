# DECISIONS — step 6a, deterministic walps256 2018–2022 (period_2018-2022)

Path on LUMI: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/docs/DECISIONS.md`.
Each entry gives the choice, the alternatives and the reason. The step-4 decisions in
`training_pilot/walps256/det_201907/docs/DECISIONS.md` (items 1–28, incl. the 7 stack workarounds 17–23) still apply unless
replaced here. Plan decisions D8 (2022 held out), D13 (winds), D21 (squashfs), D22 (graph), D23/D24 (memory layout),
D25 (lr scaling), D26 (shared budget) are from research_plan.md v10.

## D6a-1 Model size and parallel layout (user decision, 2026-11-27)
- **Paper size** (Anemoi-D2): 512 channels, 16 processor layers, 8 heads in processor/encoder/decoder, 62.2M parameters
  (memtest variant p16_pc16, job 24070078). *Alternative:* the step-4 size (35M, 8 layers, 4 heads), which is cheaper and
  directly comparable to the July 2019 runs. *Reason:* 6a is then the deterministic baseline of 6b at the same capacity,
  so deterministic vs diffusion is a clean comparison. Extra cost ~1.45× per sample (~22 vs ~15 GPU-h per run).
- **1 full LUMI-G node per run, 8 data-parallel copies (1 GCD each), batch 1 per GCD → effective batch 8.**
  *Alternatives:* 1 GCD on small-g with batch 1 (as step 4; long queue, no data-parallel test) or 2 runs × 4 GCDs on one
  node (batch 4 as in the paper; more complex). *Reason:* fast starts on dev-g, a run finishes in ~1 day, and it tests the
  8-GCD layout that the full-domain training will use.
- **Effective lr 1.0e-3 → `training.lr.rate: 1.25e-4`** (anemoi multiplies by 8 copies, D25). *Alternatives:* keep
  lr.rate 5e-4 (effective 4e-3: too high for batch 8 without evidence) or 5e-4 effective (= step 4 per-sample lr). *Reason:*
  1e-3 is the ds-collab example value and sits in the middle of the 6c tuning range (1e-4–1e-3); 6c tunes it properly.
- **Memory layout from 4c** even though walps256 fits easily: `shard_strategy: edges`, encoder/decoder `num_chunks: 4`,
  `processor.num_chunks = num_layers = 16`, bf16. *Alternative:* `heads` without checkpointing (faster on walps256).
  *Reason:* same code path as production, so walps256 timings and behaviour carry over; cost of recomputation is small.

## D6a-2 Split and validation
- Train 2018-01-01T01 → 2021-12-31T23 (35,063 h); validate on **all of 2022 hourly** (2022-01-01T00 → 2022-12-31T22,
  8,759 h; 8,752 are used per pass because the validation hours are split evenly over 8 GCDs × 2 workers) every epoch.
  2022-12-31T23 is not in the zarrs. *Alternatives:* a 6-hourly 2022 subset (cheaper; but `frequency` on a dataset
  interacts with `data.timestep` and was not tested) or `limit_batches.validation` (would only cover January: validation
  is not shuffled and each GCD gets a contiguous block). *Reason:* all seasons at every validation, ~3 min per epoch.
- **Residual statistics recomputed on 2018–2021** (`scripts/01_residual_stats.py`, job 24073162), written next to the
  July-only files (which stay untouched): `residual_stats_{x_perfect,x_parent}_train2018-2021.npy` + summary JSON.
  The zarr statistics of y/x/f were already 2018-01-01T01..2021-12-31T23 (checked by CHECK 3 and by the pre-flight P2).

## D6a-3 Training length, epochs and per-job targets
- One epoch = **4,380 steps** = ((35,063 // 8 GCDs) // 4 workers) × 4 (anemoi `singledataset.py` per_worker_init: every
  rank and worker takes a disjoint slice of one shared permutation; 23 hours per epoch are dropped by the integer division).
- Total **10 epochs = 43,800 steps = 350k samples**; cosine schedule with `lr.iterations: 43800` fixed in the config and
  1,000 warm-up steps. `training.max_steps` is set **per job** by the launcher. *Reason:* the scheduler is stepped with
  `scheduler.step(epoch=global_step)` and `t_initial = lr.iterations` (`train/tasks/base.py` ~646 and ~725), so the lr
  curve is continuous across resumed jobs only if `lr.iterations` is the total and not `${training.max_steps}`.
- **Each job ends on an epoch boundary** (target = next multiple of 4,380 × EPOCHS_PER_JOB). *Reason:* the sample order is
  drawn by a numpy RNG that lives in the persistent dataloader workers; a resumed job starts new workers, so a job that
  stopped mid-epoch would resume with a new permutation and repeat or skip hours within that epoch. At an epoch boundary
  nothing is lost. The 30-min time checkpoint is only a safety net for the 3 h limit.

## D6a-4 Resume mechanism (verified in the code, anemoi-core ds-collab 8e465e5f)
- `training.run_id=<id>` → `start_from_checkpoint` (train.py:87-91) → `last_checkpoint` = `<checkpoints>/<run_id>/last.ckpt`
  (train.py:340-366) → `trainer.fit(..., ckpt_path=last.ckpt)` (train.py:575): Lightning restores weights, optimiser
  state, lr scheduler, global_step and epoch.
- `last.ckpt` exists because every anemoi checkpoint callback has `save_last=True` (diagnostics/callbacks/__init__.py:107-111)
  and `on_train_end` writes it when max_steps is reached (diagnostics/callbacks/checkpoint.py:89-102).
- `slurm/train_6a.sbatch` finds the run_id itself (`scripts/ckpt_info.py`: the folder name of the newest last.ckpt) and
  refuses to run if two run folders exist.
- `diagnostics.log.mlflow.on_resume_create_child: False` → a resumed job keeps logging into the **same** mlflow run
  (diagnostics/mlflow/logger.py:425-432), so each run is one curve. *Alternative:* the default `True` (one child run per job;
  the curves are split over runs).
- To be confirmed by the smoke test (README "Smoke test"): step and lr continuity, same mlflow run, validation at the
  last step of a job.

## D6a-5 Data staged into node RAM at the start of every job (measured 2026-11-27)
- Reading zarr chunk files through the **Lustre-backed squashfs mount** (kernel squashfs on a loop device, /scratch, 8 stripes)
  gives **18 MB/s with 1 reader, 14.5 MB/s with 8 and 11.9 MB/s with 32** (`slurm/02_readtest.sbatch`, job 24073055):
  ~60 ms per 1.1 MB file, no parallel scaling. A sequential `dd` of the same image reaches ~500 MB/s. One walps256 training
  sample (x + f + y ≈ 5 MB uncompressed) would then cost ~0.2–0.3 s of reading, which is about one training step per GCD,
  for all 8 GCDs sharing one mount → the GPUs would wait for data.
- **Fix:** each job copies the 66 GB image into node RAM (`/tmp` or `/dev/shm`, tmpfs) first and mounts that copy:
  copy 52 s (1.27 GB/s), then reads at 1.3 GB/s (1 reader) to 2.9 GB/s (8–32 readers). The copy is deleted at job end.
  Costs ~1 min of each job and 66 GB of the node's RAM (counted in `--mem`).
- *Alternatives:* the zarr folders on Lustre (175k files, against the shared file quota, D21), /flash (NVMe Lustre; not
  tested; billed per TB-hour). **Consequence for the full domain (step 9):** the full-domain y alone is 1.4 TB and cannot be
  copied into RAM. Test b and the 4c memtest did not show the problem (small, cached July sets or 6 s steps). This needs a
  separate solution (e.g. /flash, or per-node subsets) → reported to the plan thread.
- The first residual-stats job (24072659, Lustre-backed mount) was cancelled after 4 min at ~21 MB/s for this reason.

## D6a-6 Seed per job
- `ANEMOI_BASE_SEED = 42 + number of earlier jobs of this run` (counted from `output/<run_tag>/provenance_*.txt`).
  *Reason:* with a fixed seed every resumed job would replay the permutation of epoch 1. *Alternative:* fixed 42 (each
  resumed job repeats the same epoch order). The seed only sets the data order (and torch/random in the workers); weights
  come from the checkpoint. Recorded in `provenance_<jobid>.txt` and `jobs.tsv`.

## D6a-7 Checkpoints and files
- Keep **all 10 per-epoch checkpoints** (`num_models_saved: 10`, ~0.75 GB each + inference copies), so the overfit check
  (O12) can evaluate the best epoch, not only the last; 1 time-based (every 30 min) + `last.ckpt`. ~40 files per run.

## D6a-8 Corrupt target huss values (user decision, 2026-11-27)
- `scripts/03_scan_bad_values.py` (job 24073751, `docs/bad_values_scan_2018-2022.json`): **y huss has 6 negative pixel-hours**
  at 2 valley-floor pixels near Bolzano/Brixen (pt 48612: 46.505N 11.483E, 638 m; pt 50408: 46.660N 11.619E, 825 m),
  all at 05 UTC in late Oct / early Nov: 2021-10-21 (−0.155), 2021-10-22 (−0.233), 2022-10-22 (**−3.76** kg/kg),
  2022-10-30 (−0.548), 2022-10-31 (−0.131), 2022-11-03 (−0.303); neighbours ~0.004–0.006 kg/kg. x_perfect inherits 7 small
  negatives (coarse cells containing them); x_parent is clean; pr, psl, tas, uas, vas are all within physical limits.
- **Decision:** train 6a on the current data; **mask these 6 (date, pixel) pairs in every 6a evaluation score**. The 2
  training hours are bounded by gradient clipping (norm 1). The training-time `val_mse_metric/huss/1` contains the 4 bad
  2022 pixel-hours (the −3.76 value alone adds ~25% to the huss validation MSE): a constant offset, convergence can still
  be judged. *Alternative:* fix the data first (neighbour median or clip at 0; rebuild, repack, re-transfer: ~½ day).
- The data fix (and a full-domain scan on Hortense) belongs in the dataset-generation thread, before 6b.

## Measured inputs for these decisions (2018–2021 residual std vs the July-2019-only std of step 4)
| var | x_perfect 2018–21 | July 2019 | ratio | x_parent 2018–21 | July 2019 | ratio |
|---|---|---|---|---|---|---|
| huss [kg/kg] | 3.056e-4 | 4.827e-4 | 0.63 | 1.049e-3 | 1.798e-3 | 0.58 |
| pr [kg m-2 s-1] | 6.386e-5 | 7.040e-5 | 0.91 | 1.819e-4 | 1.396e-4 | 1.30 |
| psl [Pa] | 35.85 | 53.35 | 0.67 | 148.5 | 133.5 | 1.11 |
| tas [K] | 1.494 | 1.766 | 0.85 | 2.371 | 2.587 | 0.92 |
| uas [m/s] | 0.624 | 0.686 | 0.91 | 1.641 | 1.675 | 0.98 |
| vas [m/s] | 0.639 | 0.689 | 0.93 | 1.619 | 1.677 | 0.97 |

## D6a-9 Evaluation path and design
- **Predictions with the model's own `predict_step` on the zarr inputs** (`scripts/05_predict_2022.py`, 8 GCDs, months
  spread over GPUs, bf16 autocast as in validation; `--fp32` option). *Alternative:* anemoi-inference (the production path
  for the future ensemble). *Reason:* it recomputes the 9 time/position forcings with earthkit, which in step 4 changed the
  result by 1–13% of the RMSE; the 6a scores should describe the model as trained. The anemoi-inference path is checked
  separately before the ensemble work.
- **Scores** (`scripts/07_evaluate_6a.py`): overall, per season, per region (sea, coast, city, suburban, mountain,
  rural lowland) and per edge-distance band; tails from fixed-bin histograms; daily Tmax/Tmin; wet-hour frequency and
  intensity; lag-1 h autocorrelation of the fine-scale part and RMS hourly change (the deterministic reference for the
  6b time-coherence metrics, D18); spectra per season. The corrupt huss pixel-hours (D6a-8) are dropped for all variables.
- **Units of the f-zarr statics:** land/sea fraction and sfturf are in **percent** (0–100), orog in m. Region thresholds:
  sea ≥ 50%, city sfturf ≥ 30% (1,049 px), suburban 10–30% (2,831 px), mountain orog ≥ 1000 m (15,026 px), rural lowland
  = land, orog < 500 m, sfturf < 5%, > 10 km from the sea (17,792 px), coast = land within 10 km of sea (2,521 px).
  *Alternative:* the UHI paper's urban/rural definitions; to be aligned for the impact study, not needed for 6a skill.
- **Tested end to end on synthetic predictions with a known answer** (E = (y + M·x)/2 → every RMSE ratio 0.500 and
  bias_emu = bias_bil/2; jobs 24075845/24076188): all ratios 0.500 overall, per season and per region.
- **Map orientation:** grid row 0 is the southern row (42.2°N). The det_201907 `07_evaluate.py` flipped in the wrong case,
  so its maps show the sea at the top; the 6a script flips when row 0 is south and asserts north-up.

## D6a-10 Robustness fixes in the launch kit (2026-11-27)
- No host `python3` in batch scripts (compute nodes): checkpoint state is read with `scripts/ckpt_info.py --shell` in the
  container. `ls … | wc -l` replaced by `find` (under `set -o pipefail` a missing file made the first smoke job exit
  silently, job 24075384). An ERR trap now prints the failing line of `train_6a.sbatch`.
- anemoi-datasets starts a ProcessPoolExecutor for usage analytics at the first `open_dataset` of a process
  (`usage/analytics.py:25,121`); that fails inside a daemonic multiprocessing Pool worker. All CPU scripts therefore open
  a dataset in the main process before creating the Pool (forked workers inherit the started executor).
- **Resume race on the mlflow token file (smoke job 24077831):** on a resumed run every rank calls the mlflow logger's
  `auth.authenticate()`; anemoi-utils `TokenAuth._get_store()` (mlflow/auth.py:233-240) creates
  `~/.config/anemoi/mlflow-token.json` with `{}` if it does not exist, without locking. Two of the 8 ranks read it
  half-written → JSONDecodeError → the job stopped after 2.5 min (0.17 GPU-h). The file holds no token (authentication is
  off; offline store). Fix: `train_6a.sbatch` creates it once, atomically, only if it is missing or empty.
