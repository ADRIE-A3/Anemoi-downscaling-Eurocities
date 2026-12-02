# period_2018-2022: step 6 on walps256, 2018–2022 (6a deterministic → 6b diffusion pilot → 6c tuning)

Path: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/README.md`.
Started 2026-11-27 from the handoff note `handoff_step6_walps256_2018-2022.md`. Template: `../det_201907/` (step 4).
Choices and alternatives: `docs/DECISIONS.md` (D6a-1 … D6a-8). md5 of every script: `docs/MD5SUMS.txt`
(regenerate with `md5sum configs/* scripts/* slurm/* pyshims/*.py pyshims/apex/*.py patches/* > docs/MD5SUMS.txt`).

## Layout
| Folder / file | What it is |
|---|---|
| `configs/det6a_x_perfect.yaml` | Full 6a training config (flat). `# CHANGED (6a)` marks every change vs the step-4 config |
| `configs/det6a_x_parent.yaml` | Loads det6a_x_perfect, changes run_tag, dataset_x, residual stats |
| `configs/det6a_smoke.yaml` | Smoke test: 150-step epochs, 40 validation batches, 600-step schedule |
| `scripts/01_residual_stats.py` + `slurm/01_residual_stats.sbatch` | Residual stats y − M·x on 2018–2021, 2022 bilinear baseline per season (CPU job) |
| `scripts/02_readtest.py` + `slurm/02_readtest.sbatch` | Diagnostic: squashfs read speed, Lustre-backed vs RAM copy (D6a-5) |
| `scripts/03_scan_bad_values.py` + `slurm/03_scan_bad_values.sbatch` | Scan y / x for physically impossible values (D6a-8) |
| `scripts/00_preflight.py` + `scripts/preflight.sh` | Pre-flight checks P1–P11; stops on FAIL (also run inside every training job) |
| `scripts/ckpt_info.py` | run_id / global_step / epoch of a run's newest last.ckpt (JSON) |
| `slurm/train_6a.sbatch` | **One-command launcher**, 1 node / 8 GCDs, data staged into RAM, automatic resume |
| `slurm/submit_chain.sh` | **Chain + submit-retry helper**: runs a training to the end as successive dev-g jobs |
| `scripts/06_plot_metrics.py` | Training/validation curves, val RMSE vs bilinear, lr, speed, memory → `output/<tag>/training_curves.png` |
| `scripts/mlflow_dashboard.sh` | Live MLflow dashboard on the shared store `mlflow/` (experiment `walps256_period_2018-2022`) |
| `pyshims/`, `patches/` | Exact copies of the det_201907 workarounds (md5 checked by pre-flight P10) |
| `output/<run_tag>/` | checkpoints, perf.csv, jobs.tsv, provenance_<job>.txt, preflight_<job>.txt, hydra_<job>/ |
| `docs/` | DECISIONS.md, bad_values_scan_2018-2022.json, preflight reports, MD5SUMS.txt |
| `logs/` | Slurm outputs and chain logs |

## How to run 6a (after the smoke test has passed)
```bash
cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
bash scripts/preflight.sh det6a_x_perfect                 # ~1 min, must end with RESULT PASS
(setsid nohup bash slurm/submit_chain.sh det6a_x_perfect > logs/chain_det6a_x_perfect.log 2>&1 < /dev/null &)
(setsid nohup bash slurm/submit_chain.sh det6a_x_parent  > logs/chain_det6a_x_parent.log  2>&1 < /dev/null &)
```
Each run = 3 dev-g jobs of ~2 h 20 min (4 + 4 + 2 epochs), ~24 GPU-h. Both chains together hold both dev-g slots of the project (limit 2 submitted jobs per account) for ~7 h of running plus queue time; start them one
after the other if colleagues need dev-g. Single job by hand: `sbatch slurm/train_6a.sbatch det6a_x_perfect` (resumes
automatically if a checkpoint exists).

## Monitoring
- `tail -f logs/chain_<cfg>.log` (one line per submission / job end, with GPU-h) and `tail -f logs/train_6a_det6a_<jobid>.out`.
- Queue: `squeue --me`, `squeue --me --start`, `sacct -j <jobid> -X --format=JobID,State,Elapsed,ElapsedRaw,ExitCode`.
  GPU-h of a job = ElapsedRaw / 3600 × 8 GCDs / 2.
- Curves: `bash ../../../containers/run.sh python scripts/06_plot_metrics.py det6a_x_perfect` → `output/det6a_x_perfect/training_curves.png`.
- Dashboard: from your PC `ssh -i C:/Users/leoadria/.ssh/id_rsa_lumi_ssh -L 5111:localhost:5111 adriaens@lumi-uan01.csc.fi`,
  then on that node `bash scripts/mlflow_dashboard.sh 5111` and open http://localhost:5111 → "Model training" →
  experiment `walps256_period_2018-2022`. To catch the start of a run, submit with `SBATCH_EXTRA="--begin=now+10minutes"`.
- Compare x_perfect and x_parent with `val_mse_metric/<var>/1` (physical units), **never** with the loss values.

## Data and baselines (2026-11-27)
- Data: `datasets/walps256/walps256_zarr_2018-2022.sqsh`, 66,337,046,528 bytes, md5 47ad3d257927e8b18f4c94e508a2d9c8
  (recomputed on LUMI 2026-11-27, equal to the Hortense marker; per-file manifest check ALL_FILES_OK).
- Residual statistics 2018–2021 (job 24073162, 3 min): table in `docs/DECISIONS.md`; files
  `datasets/walps256/data/side/sub_walps256/residual_stats_{x_perfect,x_parent}_train2018-2021.npy`
  (md5 82e33f70c476f21d8d13a5be622e27df / 7b0efef98f8cd03c75e6c0ece1150090) + `residual_stats_train2018-2021_summary.json`.
- **Bilinear M·x RMSE on 2022 (the bar to beat; huss includes the 4 corrupt pixel-hours, see D6a-8):**

| var | x_perfect year | DJF | MAM | JJA | SON | x_parent year | DJF | MAM | JJA | SON |
|---|---|---|---|---|---|---|---|---|---|---|
| huss [kg/kg] | 0.0003515 | 0.0002279 | 0.0002753 | 0.0004266 | 0.0004285 | 0.001153 | 0.0006267 | 0.0007741 | 0.001732 | 0.001142 |
| pr [kg m-2 s-1] | 5.889e-05 | 3.048e-05 | 5.51e-05 | 6.52e-05 | 7.499e-05 | 0.0001739 | 9.814e-05 | 0.0001294 | 0.0001857 | 0.0002449 |
| psl [Pa] | 35.83 | 33.71 | 28.93 | 48.78 | 27.83 | 151 | 147.7 | 183.9 | 143.5 | 122.2 |
| tas [K] | 1.502 | 1.547 | 1.574 | 1.566 | 1.301 | 2.419 | 2.421 | 2.428 | 2.758 | 2.005 |
| uas [m/s] | 0.6096 | 0.6012 | 0.5929 | 0.6947 | 0.5385 | 1.61 | 1.579 | 1.632 | 1.748 | 1.465 |
| vas [m/s] | 0.6287 | 0.6301 | 0.6037 | 0.7097 | 0.5616 | 1.582 | 1.567 | 1.565 | 1.703 | 1.483 |

## Smoke test (det6a_smoke)
`SBATCH_EXTRA="--time=00:30:00" bash slurm/submit_chain.sh det6a_smoke 300 450` → job 1 trains steps 0–300 (two 150-step
epochs), job 2 resumes to 450. Pass criteria: (1) the log shows `Effective learning rate` 1.0e-3 and 8 ranks;
(2) job 2 log shows "Resuming training from last checkpoint" and its first logged step is > 300; (3) the lr at the start of
job 2 continues the cosine curve (no warm-up restart); (4) one mlflow run `det6a_smoke` with metrics from both jobs;
(5) validation ran at the end of each epoch (val metrics at steps 150, 300, 450); (6) data wait ≪ step time; (7) peak
memory per GCD < 64 GB.

**Result (2026-11-27): all 7 criteria PASS** (jobs 24077174 + 24081513; 24077831 failed on the token-file race, D6a-10):
(1) 8 ranks, `Effective learning rate: 1.000e-03`; (2) "Resuming training from last checkpoint: …/8b163fcc…/last.ckpt",
training-loss steps continue 299 → 309; (3) lr-AdamW 5.028e-4 at step 299 and 4.766e-4 at 309 = the cosine values for a
600-step schedule (timm counts from step 0, no warm-up restart); (4) one mlflow run `det6a_smoke` (8b163fcc…) holding
both jobs; (5) validation at steps 149, 299, 449; (6) median data wait 2.6 ms vs 0.417 s/step (0.6%); (7) peak 1.9 GB
allocated / 2.7 GB reserved per GCD. Speed 0.42–0.435 s/step on 8 GCDs → EPOCHS_PER_JOB = 4. Already after 450 steps the
validation RMSE / bilinear (320 h of 2022) is < 1 for every variable (tas 0.53, psl 0.60, pr 0.62, huss 0.82, uas 0.91,
vas 0.90) — a sanity check, not a result. Smoke-test cost incl. the 2 failed attempts: ~0.95 GPU-h.

## Run log
| date | what | job | result |
|---|---|---|---|
| 2026-11-27 | md5 recheck of the transferred image on LUMI (uan04) | – | 47ad3d25… OK (2.5 min) |
| 2026-11-27 | residual stats, Lustre-backed mount | 24072659 | cancelled after 4 min: ~21 MB/s read (→ D6a-5) |
| 2026-11-27 | read test Lustre vs RAM | 24073055 | 12–18 MB/s vs 1.3–2.9 GB/s; copy 66 GB in 52 s |
| 2026-11-27 | residual stats with RAM staging | 24073162 | ALL CHECKS PASS, 3 min (16 workers, 21–47 s per month) |
| 2026-11-27 | bad-value scan | 24073751 | 6 negative y-huss pixel-hours (D6a-8); everything else within limits |
| 2026-11-27 | pre-flight det6a_x_perfect (login node) | – | 21 PASS, 0 FAIL; 4,380 steps/epoch, effective lr 1e-3 |
| 2026-11-27 | synthetic evaluation test E = (y+M·x)/2 | 24075761, 24075845, 24076188 | 1st: anemoi-datasets analytics executor cannot start in a Pool worker → open in main first; 2nd: f-zarr fractions are in % → region thresholds fixed; 3rd: PASS, every ratio 0.500, bias_emu = bias_bil/2; masking the 4 bad 2022 pixel-hours lowers bilinear huss RMSE 3.515e-4 → 3.144e-4 |
| 2026-11-27 | map orientation | – | grid row 0 = south (42.2°N); the det_201907 maps were upside down (flip rule reversed); fixed in 07_evaluate_6a.py with an assertion |
| 2026-11-27 | smoke job 1 | 24075384 | FAILED after 66 s (0.07 GPU-h) right after ckpt_info: `NPREV=$(ls … \| wc -l)` fails under pipefail when no provenance file exists yet, and the JSON was parsed with the node's python3. Fixed: `find`, `ckpt_info.py --shell`, ERR trap that prints the failing line |
| 2026-11-27 | smoke job 1 (fresh start, steps 0→300) | 24077174 | COMPLETED 5.5 min, 0.37 GPU-h; effective lr 1.000e-03; 8 ranks; 2.30 it/s = 0.435 s/step (8 samples), validation 8.6 it/s; stopped exactly at step 300 |
| 2026-11-27 | smoke job 2 (resume 300→450) | 24077831 | FAILED after 2.5 min (0.17 GPU-h): race on ~/.config/anemoi/mlflow-token.json when 8 ranks resume at once (D6a-10). Run id and step were found correctly. Fixed in train_6a.sbatch; resubmitted |
| 2026-11-27 | smoke job 2, retry (resume 300→450) | 24081513 | COMPLETED 5.1 min, 0.34 GPU-h; resume, lr, mlflow, validation all as expected → smoke test PASS |
| 2026-11-27 | 6a launch | 24082156 (+chain) | dev-g allows 1 submitted job per user (QoS dev_g MaxSubmitPU=1), so the runs go one after the other: chain det6a_x_perfect started 18:01 (adopted job 24082156); slurm/run_after.sh starts det6a_x_parent when it logs DONE. small-g --test-only: start 2026-12-08 -> not used. |
| 2026-11-28 | predict_step test (login node, CPU, x_perfect inference-last, 2022-07-15T12) | - | OK: shape (1,1,1,65536,6), 1-step sigma 5e5 schedule, tas RMSE 0.41 K, psl 7.4 Pa. slurm/post_6a.sh started: after x_parent DONE -> predict x_perfect, predict x_parent (dev-g, one at a time), eval both (CPU debug), 06_plot_metrics + 08_compare -> eval/eval_6a_summary.md |

## 6a results (2026-11-28; eval/eval_6a_summary.md, eval/<tag>/inference-last/)
Trainings: x_perfect 3 jobs 24.4 GPU-h, x_parent 3 jobs ~26 GPU-h; predict 2 x 4.5 min, eval 2 x 3 min (post_6a.sh, ALL DONE 10:56).
All checks A-D pass for both runs; the 4 corrupt 2022 huss pixel-hours are masked.

| var | x_perfect / bilinear | x_parent / bilinear |
|---|---|---|
| tas | 0.227 | 0.586 |
| psl | 0.262 | 0.840 |
| uas / vas | 0.349 / 0.343 | 0.864 / 0.830 |
| pr | 0.565 | 0.871 |
| huss | 0.479 | 0.860 |

- Done-criterion 2 (x_perfect beats bilinear for all variables): PASS. Converged (val loss 0.304 -> 0.189, flat at the end).
- O12 (pre-registered rule): x_parent huss OVERFITS (best at epoch 3, last +5.4%); psl +2.7%, others +0.7-1.4% -> not confirmed.
  So the July-only psl overfit (step 4) is not confirmed on full years; huss is the variable that overfits with x_parent.
- Deterministic smoothing, as expected: x_parent pr wet-hour frequency 16.7% vs target 8.9%, mean wet intensity
  0.51 vs 1.08 mm/h, p99.9 4.1 vs 8.0 mm/h. x_perfect pr is close to the target (9.0%, 1.06 mm/h, p99.9 7.9 mm/h).
  31-35% of the pr values are slightly negative; clipping at 0 changes the RMSE by < 0.1% (input for O13).
- Daily Tmax RMSE x_perfect 0.32 K (bilinear 1.71); city 0.38 K (bilinear 2.00, bias -1.48 K) -> the urban signal is
  reconstructed from the static fields. x_parent daily Tmax 1.50 K (bilinear 2.58).
- Time coherence (deterministic reference for D18): x_parent RMS hourly change is too small (tas 0.88 vs 0.96 K/h,
  uas 0.38 vs 0.67 m/s/h, pr 31% of the target) -> smooth in time as well as in space.

| 2026-11-28 | evaluation v2 (07_evaluate_6a.py: units on all figures, km axes, PSD in unit^2 km, sharpness: spectral ratio, effective resolution, gradient ratio, pr FSS and rain cells; 09_region_figures.py) | rerun_eval_6a.sh | started; predictions reused |
| 2026-11-28 | evaluation v2 | 24099748, 24099806 | COMPLETED (3.7 + 3.4 min). Sharpness: x_perfect keeps >=0.5 of the target variance down to 5 km for all variables (gradient ratio 0.89-0.97); x_parent pr keeps 6-7% of the target variance below 50 km (eff. res. not reached), uas/vas 80 km, tas/psl 8 km. Region figures in eval/regions_6a/ |
| 2026-11-28 | figure fixes after a visual check (legends off the data, edge-band labels spread, cut title, pr_structure 3rd panel split into two axes, new region_pr_cells.png) | rerun_eval_6a.sh | CPU only |
