# What to look at — step 6a runs (det6a_x_perfect, det6a_x_parent)

Path: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/docs/WHAT_TO_LOOK_AT.md`.
Thresholds are written down before the results exist. "Plan" = research_plan.md (owned by the plan thread).

## While the job runs (first 15 minutes of each job)
| Where | Look for | OK | Not OK → do this |
|---|---|---|---|
| `logs/train_6a_det6a_<job>.out`, top | `staged data into RAM in N s` | N ≈ 40–90 s | > 5 min or "STAGING FAILED": Lustre slow or node RAM short → resubmit; if it repeats, report |
| same, `PRE-FLIGHT` / `output/<tag>/preflight_<job>.txt` | `RESULT PASS` | PASS | job stops by itself; read the FAIL line, fix, resubmit |
| same | `Effective learning rate` | 1.0e-03 | anything else → stop the chain (`touch logs/chain_<cfg>.stop; scancel <job>`), check `lr.rate` and the GCD count |
| same | `Resuming training from last checkpoint` (jobs 2+) | present, with this run's run_id | missing on job 2+ → the run restarted from scratch: stop, check `ckpt_info.py` |
| same | 8 lines `Worker ... global_rank 0..7` | ranks 0–7 | fewer → wrong srun layout |
| `output/<tag>/perf.csv` or `06_plot_metrics.py` | s/step, data wait, memory | ~0.43 s/step (smoke test: 0.435, 2.30 it/s); data wait < 5% of a step; memory < 40 GB | data wait large → staging missing; memory near 64 GB → report (should be ~5–10 GB on walps256) |
| train loss | falls in the first ~2,000 steps (warm-up 1,000) | smooth fall, no NaN | NaN or flat at ~1.0 after 5,000 steps → stop and report (lr too high / data problem) |

## After each epoch (every ~30 min): validation in physical units
Use `val_mse_metric/<var>/1` (dashboard, or `06_plot_metrics.py`). Never compare the loss values of x_perfect and x_parent.
- **x_perfect:** RMSE / bilinear should be < 1 for all 6 variables after epoch 1 and still fall. Step-4 July values for
  orientation (not the bar): tas 0.37, psl 0.27, huss 0.72, uas/vas 0.82, pr 0.84.
- **x_parent:** expected much closer to 1 (phase locking: much of the residual is not predictable from the free-running
  parent). Ratio > 1 for a variable at the end = the model is worse than bilinear there → report, it decides the pr/huss
  route (O10/O13).
- **huss:** the training-time huss metric includes 4 corrupt 2022 pixel-hours (≈ +25% of the MSE); judge the trend, not
  the level. The clean value comes from `07_evaluate_6a.py`.

## Converged? (done-criterion 1)
- Converged = the last 3 validation values of every variable change by < 2% relative to each other, or the run reached
  43,800 steps. Cosine decay makes the last epochs flat by construction; real convergence shows already at epochs 6–8.
- Rising validation RMSE over ≥ 2 epochs while the train loss falls = overfitting (rule in `scripts/08_compare_6a.py`, O12).
  Then the best epoch's checkpoint is used for the evaluation (`predict_6a.sbatch <tag> <inference-...epoch_XXX...ckpt>`).

## After training: evaluation (done-criteria 2–4)
1. `sbatch slurm/predict_6a.sbatch det6a_x_perfect` (and x_parent): 12 files in `inference/<tag>/inference-last/`.
2. `sbatch slurm/eval_6a.sbatch det6a_x_perfect` (and x_parent): `eval/<tag>/inference-last/summary.md`.
3. `scripts/06_plot_metrics.py` for both tags, then `scripts/08_compare_6a.py` → `eval/eval_6a_summary.md`.

| Number | Success | Failure → next |
|---|---|---|
| x_perfect overall RMSE ratio (CHECK C) | < 1 for all 6 variables (done-criterion 2) | ≥ 1 for a variable → check spectra/maps for that variable; likely loss weights or normalisation (6c item 5) |
| CHECK D (eval vs training validation) | within 5% | > 5% → the prediction path differs from training (forcings, precision): run predict with `--fp32`, compare |
| ratio per region / edge band | no band much worse; edge 0–10 km may be worse (missing context) | edge band ≫ interior → note for the full domain (border effect; plan step 9a) |
| x_parent vs x_perfect, psl (O12) | x_parent psl ratio < 1 and "not confirmed" in the overfit check | "OVERFITS" → use the best epoch for 6b, report to the plan thread (O12 confirmed on full years) |
| pr: negative fraction / clip-0 RMSE | report the number (step 4: 44%) | input for O13 (pr bound / transform) before 6b |
| spectra | tas follows the target to small scales; uas/vas/pr lose power below ~20–30 km (expected for MSE) | emulator above the target at small scales → noise/artefacts, look at sample maps |
| daily Tmax/Tmin, wet-hour frequency (extremes.csv) | emulator closer to target than bilinear | worse than bilinear → expected smoothing in the deterministic model; 6b must fix it |
| coherence.csv (lag-1 h, hourly change) | baseline numbers for 6b (D18): deterministic emulator ≈ smoother than target | – (reference only) |

## Costs to report (D26)
`sacct -j <job> -X --format=JobID,State,Elapsed,ElapsedRaw` for every job in `logs/chain_<cfg>.log`; GPU-h = ElapsedRaw/3600 × 8 / 2.
Expected ~24 GPU-h per run (3 jobs) (≈ 0.014% of the 375k project budget each).
