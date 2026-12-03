# Step 6b -- diffusion pilot on walps256, 2018-2022 (train 2018-2021, validate/test 2022)

Folder: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/diff_2018-2022/`
(6a, the deterministic twin, is in `../period_2018-2022/` and is not changed by anything here.)

Goal (research plan step 6b): first real Anemoi-D2 diffusion training. Framework per input (x_perfect / x_parent /
hybrid), 20 vs 40 sampler steps, high-noise fine-tune, first time-coherence metrics on real members (D18), measured
diffusion step and sampling cost (O18). Decisions: `docs/DECISIONS.md` (D6b-*). What to check: `docs/WHAT_TO_LOOK_AT.md`.

## Run sequence (one after the other on dev-g, unless `sbatch --test-only` shows small-g starting earlier)
| run | config | what | status |
|---|---|---|---|
| 6b-0 smoke | `diff6b_smoke` | 1 epoch low-noise x_perfect, then 2 days x 5 members, 40 and 20 Heun steps, scored vs 6a on the same hours | started 2026-11-28 |
| 6b-1 | `diff6b_x_perfect` | low-noise, x_perfect, 20 epochs | started 2026-11-28 18:32 LUMI (17:32 CET) |
| 6b-2 | `diff6b_x_parent` | low-noise, x_parent, 20 epochs | queued behind 6b-1 (run_after.sh) |
| 6b-3 | `diff6b_hybrid_x_parent` | 6b-1 epoch-20 weights, 4 epochs on x_parent, peak lr 2.5e-4 (D6b-11) | started 2026-11-30 |
| 6b-4 | `diff6b_*_hn` | high-noise fine-tune of the best 1-2 runs (+10 % steps) | after 6b-3 |

## Files (all paths relative to this folder)
| file | what it does |
|---|---|
| `configs/diff6b_x_perfect.yaml` | flat training config; = 6a `det6a_x_perfect.yaml` (md5 cd3d872964c4feb202baeea021a7efad) + the `(6b)` lines (diffusion approach, sampler, 20 epochs, folders) |
| `configs/diff6b_x_parent.yaml` | 6b-2: the same 3 overrides as the 6a x_parent twin (x_parent zarr + its residual statistics) |
| `configs/diff6b_hybrid_x_parent.yaml` | 6b-3 hybrid: warm start from 6b-1 epoch 20, x_parent input, 4 epochs, lr 2.5e-4 (D6b-11) |
| `slurm/run_hybrid_6b.sh` | 6b-3 unattended: one training job, then run_select_6b.sh for epochs 1-4 (log logs/run_hybrid_6b.log, logs/run_select_hybrid.log) |
| `scripts/14_evaluate_6b.py` | thorough ensemble evaluation of one sample set (skill, calibration, realism, pr, time coherence, daily extremes, UHI) -> eval/baseline_6b/<run>/<set>/results.npz (D6b-14) |
| `scripts/15_choose_blocks_6b.py` | objective choice of the four 14-day blocks of 2022 -> docs/blocks_6b.json (D6b-12) |
| `scripts/16_baseline_figures_6b.py` | figures F01-F17 + baseline_6b_metrics.csv of the baseline report (login node) |
| `scripts/17_pr_rank_drizzle_6b.py` | pr rank histograms split dry/wet and with a common 0.05 mm/h dry threshold (trace drizzle) -> figures/F18, eval/baseline_6b/pr_rank_drizzle.json (container + sqsh bind, login node) |
| `scripts/18_bias_grid_diagnostics_6b.py` | read-only checks: yearly/monthly mean residual y - M.x_parent, domain-mean biases of bilinear/6a/members, grid-phase pattern of the F07 maps, coarse-node positions -> eval/baseline_6b/diagnostics_bias_grid.json |
| `scripts/19_xperf_on_parent_6b.py` | test D6b-15: 6b-1 applied to EUR-12 vs 6b-2 vs 6b-1 on its own input -> figures/F19, eval/baseline_6b/xperf_on_parent/{table.md,metrics.csv,summary.json} |
| `slurm/eval_6b.sbatch` | CPU job (debug) running 14_evaluate_6b.py for `EVAL_RUNS="tag label set;..."` |
| `slurm/run_baseline_blocks_6b.sh` | Part B unattended: block sampling for 6b-1/6b-2 after the hybrid scoring, then evaluation (log logs/run_baseline_blocks_6b.log) |
| `docs/report_6b_baseline.md` | the compact baseline report of 6b-1/6b-2 with figures |
| `configs/diff6b_smoke.yaml` | smoke test on top of it: 1 epoch, own short cosine schedule, validation cut to 100 batches per GCD |
| `slurm/train_6b.sbatch` | training job (copy of 6a `train_6a.sbatch`; RAM staging, pre-flight, resume, seed per job, provenance) |
| `slurm/submit_chain.sh` | chains dev-g jobs to the end of a run (copy of 6a v3; job name `c6b_<run_tag>`) |
| `slurm/run_after.sh` | starts a chain when another has logged DONE (copy of 6a) |
| `slurm/sample_6b.sbatch` | sampling job: `SAMPLE_RUNS="<label> <options>;..." sbatch slurm/sample_6b.sbatch <run_tag>`, then scoring |
| `slurm/run_smoke_6b.sh` | whole smoke test unattended (training chain -> sampling job), log `logs/run_smoke_6b.log` |
| `scripts/00_preflight.py`, `scripts/preflight.sh` | pre-flight checks P1-P11 (6a) with P7b (diffusion settings) and P8 diff vs the 6a config |
| `scripts/ckpt_info.py` | resume state of a run (copy of 6a, folder changed) |
| `scripts/11_sample_2022.py` | draws M members per hour (one sampler call per member, D6b-9), raw physical units, reproducible seeds, timing |
| `scripts/92_test_sample_cpu.py` | login-node CPU test of the sampling code path with the 6a checkpoint (found the batched-members bug, D6b-9) |
| `scripts/13_select_epoch_6b.py` | epoch choice from the per-epoch CRPS (rule D6b-10) -> eval/<run>/select_summary.{json,md}, select_vs_epoch.png |
| `scripts/06_plot_curves_6b.py` | training curves of 6b runs (loss, per-variable trend, lr, speed); trend only, not skill |
| `slurm/score_6b.sbatch` | CPU scoring job: 12_smoke_check_6b.py --name <name> (+ 13 for name 'select') |
| `slurm/run_select_6b.sh` | unattended epoch selection + even-month final score for 6b-1 and 6b-2, after 6b-2 (log logs/run_select_6b.log) |
| `scripts/12_smoke_check_6b.py` | CRPS / MAE / spread-skill / fine-scale and pr checks + maps vs target, bilinear and 6a on the same hours |
| `scripts/mlflow_dashboard.sh` | live MLflow dashboard on `mlflow/` (experiment `walps256_diff_2018-2022`) |
| `pyshims/`, `patches/` | the step-4 workarounds (O14), copied unchanged from 6a (md5 checked by pre-flight P10) |

## 6b-0 smoke test
Start (done for you on 2026-11-28): `(setsid nohup bash slurm/run_smoke_6b.sh > logs/run_smoke_6b.log 2>&1 < /dev/null &)`
Checks:
1. diffusion training runs on 8 GCDs; s/step and memory vs 6a (0.435 s/step, 1.9 GB/GCD) -> O18; validation loss falls.
2. sampling works through `predict_step` (5 members, one call each); s per member-hour for 40 and 20 steps -> cost of 6b selection,
   final scoring and the whole ensemble.
3. members differ from each other, carry fine-scale detail (fine-std / gradient ratio near 1, unlike 6a), pr negatives fraction.
4. first CRPS vs 6a MAE on the same 48 hours (only indicative after 1 epoch).
5. pr transform option (O13): moved to 6c by user decision (DECISIONS D6b-2); not part of 6b.
Results: `eval/diff6b_smoke/smoke_check.md`, `smoke_maps_smoke40.png`, `smoke_maps_smoke20.png`, `smoke_metrics.csv`.

## Run log
- 2026-11-28 16:55: folder created (kit md5s in docs/MD5SUMS_upload_20261128.txt); pre-flight diff6b_smoke: first FAIL on P8
  (3 changed lines whose (6b) marker was > 3 lines above), inline markers added -> 22 PASS, 0 FAIL.
- 2026-11-28 17:04: smoke test 6b-0 started on uan02 (`logs/run_smoke_6b.log`); training job 24102157 queued on dev-g.
- 2026-11-28 17:10-17:35: CPU test `scripts/92_test_sample_cpu.py` (6a checkpoint, 2 members). v1 (batched members) FAILED in the
  edge-sharded mapper (log `logs/92_test_sample_cpu_v1_batched.log`) -> 11_sample_2022.py v2 draws members one call each (D6b-9).
  v2: T1 shape OK, T3 step override OK. T2 'CHECK' is a too strict test (max pixel difference / field std; pr is ~0 everywhere at
  2022-07-18T12, so its std is tiny); the two deterministic draws differ by <= 0.59 Pa psl, 0.06 K tas because the 6a model still
  sees a random pure-noise input channel. No action.
- 2026-11-28 18:21 (LUMI time; 17:21 CET): smoke test 6b-0 PASSED. Training job 24102157 (1 epoch, 35 min, 2.37 GPU-h, 0.415 s/step,
  1.9 GB/GCD; val loss 0.480 at the end), sampling job 24103544 (48 h x 5 members x 40 + 20 steps, 0.55 GPU-h; 7.5 s per member-hour
  at 40 steps, 3.8 s at 20). Result eval/diff6b_smoke/smoke_check.md: spread-skill 0.99-1.19; member fine-scale std ratio
  1.01-1.10 and gradient ratio 1.02-1.18 (6a det 0.87-0.99); CRPS < 6a MAE only for pr after 1 epoch (expected; 6a had 10);
  pr wet-hour frequency / intensity / p99.9 of a member close to the target; 20 vs 40 steps: CRPS within 1 %.
- 2026-11-28 18:32 LUMI (17:32 CET): user go for 6b-1 + 6b-2. Pre-flight diff6b_x_perfect and diff6b_x_parent: 22 PASS each.
  Chain diff6b_x_perfect started on uan04 (`logs/chain_diff6b_x_perfect.log`, first job 24103935, 5 jobs of 4 epochs);
  `slurm/run_after.sh diff6b_x_perfect diff6b_x_parent` waits on uan04 (`logs/run_after_diff6b_x_parent.log`) and starts the
  x_parent chain when 6b-1 logs DONE. Expected: 6b-1 done ~13 h of node time after its start, 6b-2 ~13 h after that.
- 2026-11-29 10:10 CET: 6b-1 finished at 06:31 CET (20 epochs, 5 jobs, ~48 GPU-h; validation loss 0.516 -> lowest 0.230 at epoch 18,
  0.266 at epoch 20, noisy by design). 6b-2 started 06:33 CET via run_after.sh. User go: epoch selection after 6b-2 (D6b-10).
  Added 11_sample_2022.py v3 (--months/--day-step/--hours-of-day), 12_smoke_check_6b.py v2 (--name/--no-maps/--maps, cache),
  13_select_epoch_6b.py, 06_plot_curves_6b.py, slurm/score_6b.sbatch, slurm/run_select_6b.sh.
- 2026-11-29 10:30 CET: tests: kit md5 + bash -n OK; 12_smoke_check_6b.py v2 on the smoke samples (--name test12v2) reproduces the
  v1 tables exactly; 06_plot_curves_6b.py -> eval/curves_6b_x_perfect_x_parent.png (v2: lr axis label fixed, lr-AdamW is the
  effective lr). run_select_6b.sh started on uan02 (logs/run_select_6b.log), waiting for the 6b-2 chain.
- 2026-11-30 (CET): run_select_6b.sh ALL DONE 01:33. Chosen epoch 20 for both runs (still improving). Even months, CRPS / 6a MAE:
  x_perfect 0.61-0.74, x_parent 0.64-0.78; x_parent under-dispersive (spread-skill 0.61-0.87); x_parent pr wet freq 9.8 %
  (target 9.1, 6a 18.1), p99.9 6.69 (8.45, 6a 4.12) mm/h. Bad intermediate checkpoints (x_parent epochs 6, 8, 12).
- 2026-11-30: user go for 6b-3 hybrid. New: configs/diff6b_hybrid_x_parent.yaml, slurm/run_hybrid_6b.sh; train_6b.sbatch v2
  (no resume of warm-started runs), 00_preflight.py v2 (P12, fine-tune lr), run_select_6b.sh v2 (settings via environment).
- 2026-11-30: baseline analysis of 6b-1/6b-2 (plan approved): 14_evaluate_6b.py, 15_choose_blocks_6b.py (blocks D6b-12),
  16_baseline_figures_6b.py, eval_6b.sbatch, run_baseline_blocks_6b.sh. Part A (even months) evaluated in job 24153220 (debug,
  ~1 min per set), figures F01-F11. Part B driver waits on uan01 for the hybrid scoring.
- 2026-11-30/12-01 (CET): follow-ups on the report annotations: 16_baseline_figures_6b.py v3 (F02 without bilinear bar; F16 pr
  unit fix), 17_pr_rank_drizzle_6b.py (F18), 18_bias_grid_diagnostics_6b.py v2 (v1 printed region sums instead of means).
  Report docs/report_6b_baseline.md v6 (older versions docs/archive_report_6b_baseline_v*.md).
- 2026-12-01 (CET): test D6b-15 (6b-1 on EUR-12 input), user go: sampling job 24183179 (dev-g; NODE_FAIL at the first start,
  requeued by Slurm), then score 24183213 and eval 24183298 (debug, afterok); analysis 19_xperf_on_parent_6b.py.
- 2026-12-01 13:05 CET: test D6b-15 done (sampling 24183179 32 min, score 24183213, eval 24183298); 19_xperf_on_parent_6b.py v2
  -> figures/F19_xperf_on_parent.png, eval/baseline_6b/xperf_on_parent/table.md. Result in report section 9 (v7): option A
  comes for free (time-coherent, no own bias), but the EUR-12 12.5 km city signal and biases are copied (night UHI 0.6-0.8 K
  too weak in Lyon/Turin/Marseille); 16_baseline_figures_6b.py v4 (F09 feature-size axis, F10 legend).


### 2026-12-02 additions (fine-tune round comparison)
- `scripts/23_coherent_summary_6c.py` v2 (md5 f4193973): now MERGES into `eval/baseline_6b/coherent_summary_<tag>.json` instead of overwriting; used to add set `jja20_tf` (TEB-fixed target) for all 9 models. v1 copy kept as `scripts/.23_v1_backup.py`.
- `scripts/28_compare_6c.py` v1 (md5 fe0b0298): plain python3, reads existing summary/coherent/UHI jsons and writes `eval/baseline_6b/compare_6c.md` + `.json` (A hour-by-hour even months vs drift-free and raw target; B jja20 time statistics; C 15-city night UHI). Recomputes nothing.
- `logs/25_uhi_cities_imf_df.log`: 15-city UHI for diff6c_imf_df_x_parent/jja20 (added to uhi_cities_6c.json).

### 2026-12-02 reorganisation (folder renamed diff_2018-2022 -> dif_pmf-imf_2018-2022)
- Map, run-tag -> model-name table and eval set glossary: ../../../README.md. Log: ../../../docs/reorg_20261202.log.
- eval/<model name>/<set>/ holds the scores (was eval/baseline_6b/<run tag>/); eval/<model name>/epoch_selection/ the epoch-selection outputs
  (was eval/<run tag>/); eval/summary/ the shared tables, json and figures. eval/baseline_6b/ now contains ONLY symlinks, so all scripts
  that still use eval/baseline_6b/<run tag> keep working (a script writing a NEW tag there would create a real folder: add the model
  folder + symlink first, or switch the script to eval/<model name>).
- pyshims/ and patches/ are symlinks to ../common/ (one copy for all experiments); the graph is in ../common/graphs/.
- scripts/, slurm/, configs/ were rewritten to the new paths by env/tools/rewrite_paths_20261202.py (162 lines in 40 files, diff in
  docs/rewrite_paths_20261202.diff at the project root). Tests after the move: 00_preflight.py 23 PASS + P12 FAIL (expected: the run already
  trained), 23_coherent_summary_6c.py and 25_uhi_cities_6c.py reproduce the earlier values.
- scripts/00_preflight.py v4 (md5 1585f15c): P8 maps the two folder moves (graphs -> common/graphs, data/side/sub_walps256 -> side) in the
  6a template before the diff (otherwise the relocated graph path counted as an unmarked setting change). After v4: P8 PASS with
  10 changed setting lines, the same count as before the move. v3 copy kept as scripts/.00_preflight_v3_backup.py.

### 2026-12-02 evening: AR(1) sampling of dif_imf_driftfree + member saturation check
- slurm/sample_6b.sbatch job 24221049 (dev-g): diff6c_imf_df_x_parent, label jja20_ar6 = 2022-07-23..08-05, 5 members, 20 steps, --churn 0 --noise ar1 --tau 6
  (same sampler settings as diff6b_x_parent/jja20_ar6). Scoring job 24221050 (eval_6b.sbatch, sets jja20_ar6_tf, jja20_ar6_tf_df).
- scripts/29_check_member_saturation.py v1 (md5 63eea674) + slurm/check_saturation.sbatch (md5 9a35ebf9): RH > 1.02 / > 1.10, huss < 0 and dry rain
  of the sampled members, with the TEB-fixed and drift-free targets on the same hours (definitions of script 27) ->
  eval/summary/member_saturation.json. Job 24221051: imf drift-free jja20 + even20, dif_imf jja20 + jja20_ar6 + fin_ep20, pmf control on EUR-12 jja20 + even20.
- slurm/watch_ar6_imf_driftfree.sh: after scoring, saturation check of jja20_ar6, 23_coherent_summary_6c.py (jja20_ar6_tf) and
  25_uhi_cities_6c.py (jja20_ar6); log logs/watch_ar6_imf_driftfree.log.
- scripts/29_check_member_saturation.py v1.1 (md5 f8eb0f29): v1 crashed (member count overwrote the members results); job 24222173 ran all 8 sets.
- Re-scored the earlier AR(1) sets against the TEB-fixed target: eval_6b job 24222279 (diff6b_x_parent and diff6b_xperf_on_x_parent, set jja20_ar6_tf),
  then 23_coherent_summary_6c.py. The old coherent entries jja20_v3/_c0/_frz/_ar6/_ar24 were recomputed (they held the tropical-night value of the
  v1 double-division bug, e.g. dif_imf AR(1) 1.37 -> 6.82).
- scripts/28_compare_6c.py v2 (md5 d094aa4a): AR(1) rows (tables B, C) + table D (member humidity consistency). v1 copy scripts/.28_v1_backup.py.
- scripts/30_figures_finetune.py v1.1 (md5 593bd4ae): figures F20 (15-city night UHI), F21 (time statistics), F22 (hour-by-hour scores vs drift-free
  target), F23 (F16 time series for 6 setups) in eval/summary/figures/, values in eval/summary/figures_finetune_values.csv.

### 2026-12-02 night: imf fine-tune on the drift-free target v2 (user decision)
- Target v2 built on Hortense: GIS/analysis/ANEMOI_downscaling/driftfree_target_v2 (scripts/01_make_ydf_v2_zarr.py + .sbatch, job 14584899;
  watcher scripts/02_watch_transfer.sh copies the image to datasets/walps256/2018-2022_tebfix_y_driftfree_v2/, checks md5 + manifest + open_dataset,
  then starts slurm/run_imf_driftfree_v2.sh here). v2 = v1 for tas/psl/uas/vas; huss = EUROCITIES RH (clipped to [0, 1]) x q_sat at the shifted
  tas and surface pressure (RH <= 1, dry rain as EUROCITIES); pr unchanged. Hortense test (first 144 h): check 1 4e-16, max RH 1.0000001,
  dry rain y = v2 = 2.02 %, large-scale huss residual vs EUR-12 0.51 (y) -> 0.46 g/kg (v2; v1 0).
- configs/dif_imf_driftfree_v2_x_parent.yaml (md5 64aefab1): as diff6c_imf_df_x_parent.yaml, only dataset_y = ../dfv2_sqsh/eurocities-y-dfv2-...zarr and run_tag.
- slurm/run_imf_driftfree_v2.sh (md5 3e16bcfb): pre-flight, chain on dev-g, sampling jja20_ar6 (AR(1) tau 6 h, churn 0) + even20, scoring,
  scripts 29/23/25. Eval folder eval/dif_imf_driftfree_v2 (eval/baseline_6b/dif_imf_driftfree_v2_x_parent -> symlink). Log logs/run_imf_driftfree_v2.log.
- scripts/30_figures_finetune.py v1.2 (md5 cac32ad7): F23 shows member 1 + range of the 5 members, first 7 days (user: overlaid members unclear).
- scripts/31_scorecard_finetune.py v1.1 (md5 471a61e4): F24 scorecard (imf models / pmf models on EUR-12 / best vs best), eval/summary/scorecard_finetune.{md,json};
  errors scaled per row over all models, CRPS rows shown but not ranked. UHI of diff6b_x_parent/jja20_ar6 and diff6b_xperf_on_x_parent/jja20(+_ar6) added (25).
- AR(1) sampling of the urban-aug pmf on EUR-12 (small-g 24225333, eval 24225334); slurm/watch_ua_ar6.sh (md5 f28b9d5e) then runs 23, 25, 29 (pmf sets) and 31.

### 2026-12-03 night: results of drift-free v2; cross test and noise tests (user decisions)
- v2 pipeline ALL DONE 01:09 EET: humidity consistent (RH>1.02 0.02 % summer / 0.11 % even months; dry rain summer 2.3 %, target 3.7 %), other statistics as v1,
  but huss hourly change 1.47 (v1 0.98) and huss large-scale departure from EUR-12 0.78 g/kg (v1 0.09; EUROCITIES 0.87): consistent, not drift-free in humidity.
- scripts/33_target_detail_lag1.py v1 (md5 6d5969d4): target-detail decorrelation per variable -> eval/summary/target_detail_lag1.json.
  Summer block tau = -1/ln(lag-1): huss 8.1, pr 1.3, psl 15.5, tas 6.7, uas 2.9, vas 3.1 h (below 25 km: 1.1-2.6 h).
- scripts/11_sample_2022.py v5 (md5 dfa1e5c1): --tau also per variable (huss=..,pr=..,...); rho vector over the last (variable) axis of the starting noise;
  a single value gives exactly v4. v4 copy scripts/.11_v4_backup.py.
- slurm/run_cross_tau_tests.sh (md5 e9e5285b): dev-g queue (one GPU job at a time): test 1 = imf models on COARSENED EUROCITIES (dif_imf_on_coarsened,
  dif_imf_driftfree_v2_on_coarsened; even20 + jja20_ar6), test 2 = noise settings on v2 (jja20_tauv, jja20_ar6_ch, jja20_tauv_ch). Log logs/run_cross_tau_tests.log.
- Urban-aug AR(1) sampling 24225333 moved from small-g to dev-g in place (scontrol update, 30 min limit); watch_ua_ar6.sh still waits for it.

### 2026-12-03: drift-free target v3 (user decision, prioritised over the future-run conversion)
- Built on Hortense: GIS/analysis/ANEMOI_downscaling/driftfree_target_v3 (01_make_ydf_v3_zarr.py md5 7449cbe7, 01_make_ydf_v3.sbatch, job 14585138 on cpu_milan_rhel9;
  watcher 02_watch_transfer.sh on login57 -> datasets/walps256/2018-2022_tebfix_y_driftfree_v3/, mount /dfv3_sqsh, then starts slurm/run_imf_driftfree_v3.sh).
  v3 = v1/v2 for tas/psl/uas/vas; humidity: clip(RH_y - LP_100km(RH_y - RH_x), 0, 1) x q_sat at the shifted tas and p_s (RH_x = EUR-12 bilinear RH on the fine grid).
- configs/dif_imf_driftfree_v3_x_parent.yaml (md5 40f1f509): as v2, dataset_y = ../dfv3_sqsh/eurocities-y-dfv3-...zarr.
- slurm/run_imf_driftfree_v3.sh (md5 8435e149): as v2 + sampling set jja20_tauv (per-variable tau huss=8,pr=1.3,psl=15,tas=7,uas=3,vas=3, churn 0), sampling on dev-g.


### 2026-12-03 morning: results of the cross test, noise tests and drift-free v3 (collected; no new code)
- Table: eval/summary/results_20261203_noise_v3_cross.md (extracted from coherent_summary_*.json, member_saturation.json, uhi_cities_6c.json, even_tf*/summary.json).
- Churn 2.5 destroys temporal coherence (lag-1 tas/huss 0.38/0.39, target 0.86/0.88; huss hourly change x3.3): rejected.
- Per-variable tau vs AR(1) tau 6 h: hourly change of pr/uas closer to the target (pr 0.81 -> 1.03 for v3), but pr daily q99.9 drops 31.9 -> 23.9
  (target 30.6) and wet spells 2.56 -> 1.79 h (target 2.25). CRPS unchanged.
- v3: huss follows EUR-12 at large scale (sc100 huss 0.10 g/kg, v2 0.78, v1 0.09), huss hourly change 1.06 (v2 1.47), RH>1.02 0.09 % / 0.36 %
  (summer / even), dry rain 10.4 % summer (v2 2.3 %, target 3.7 %), UHI 0.28 / -0.09.
- Cross test on coarsened EUROCITIES: dif_imf over-corrects (Tmin -1.55 K, CRPS tas 0.81); drift-free v2 transfers (Tmin -0.02, CRPS 0.31,
  spread/skill 0.83, UHI 0.19/+0.12); dif_pmf on its own input CRPS 0.12.


### 2026-12-03: DRY TRAINING (rehearsal of the final recipe, before the future years exist); user decisions
- User: "launch an optimal imf and optimal pmf dry training", efficiently (few credits). Scope chosen: proven parts only. Optimal pmf = urban-aug.
  Default sampler from now on: AR(1) tau 6 h for all variables, churn 0 (per-variable tau and churn rejected, see results_20261203_noise_v3_cross.md).
- configs/dif_imf_dfv3_scratch_x_parent.yaml (eval name dif_imf_driftfree_v3_scratch): imf FROM SCRATCH, x = EUR-12, y = drift-free target v3.
- configs/dif_pmf_urbaug_scratch.yaml (eval names dif_pmf_urbaug_scratch = own input, dif_pmf_urbaug_scratch_on_parent = EUR-12 input):
  pmf FROM SCRATCH, x = urban-augmented coarsened EUROCITIES, y = TEB-fixed EUROCITIES.
- Both = the 6b base recipe (20 epochs = 87,600 steps, warm-up 1000, peak effective lr 1e-3, cosine), only the data changed; last 4 epoch
  checkpoints kept.
- Decisions (alternatives):
  - 20 epochs, not 24. The current fine-tuned models had 20 + 4 epochs. 20 is the tested base schedule and ~17 % cheaper, but it is not
    equal-compute with those models.
  - Residual statistics unchanged: the 6b x_parent / x_perfect files, as in every tested fine-tune. Recomputing them for y_dfv3 - x would
    better match the smaller drift-free residual, but it is a new, untested change.
  - No EMA during training (not built in). Instead scripts/34_average_checkpoints.py averages the weights of epochs 17-20 after training
    (CPU, no GPU cost). Both the average and the last epoch are scored on the even months to decide whether averaging helps.
- scripts/34_average_checkpoints.py v1.1 (md5 2b8befaa): v1 had an aliasing bug (state_dict views), caught by its own check; no output kept.
  Tested on the 4 checkpoints of dif_imf_driftfree_v3_x_parent: checks exact, average vs last epoch 0.11 % RMS relative difference;
  output/dif_imf_driftfree_v3_x_parent/checkpoint/c8ccc0962da6405385e4a864f76bc532/inference-avg-epoch_000-003.ckpt (not sampled yet).
- slurm/run_dry_training.sh v1 (md5 db7ad378), log logs/run_dry_training.log, STOP logs/run_dry_training.stop. Order:
  1. md5 + pre-flight of both configs;
  2. imf chain (dev-g, 5 jobs);
  3. pmf chain, alternating on dev-g with the imf post-processing (average, sampling, scoring, scripts 29/23/25);
  4. pmf post-processing.
  Estimate: ~110 GPU-h in total, ~30 h if dev-g is free.


### 2026-12-03 midday: sqrt-rain twins + full-year 2022 evaluation; pipeline until Monday (user away until Mon 2026-12-08 morning)
- User: "make sure the evaluation is large enough (include all unseen months)" and "add two runs with sqrt rain (one pmf and one imf),
  identical to the dry runs but with the sqrt rain transform", sampled and scored automatically.
- slurm/run_dry_and_sqrt.sh v1 (log logs/run_dry_and_sqrt.log, STOP logs/run_dry_and_sqrt.stop) replaces slurm/run_dry_training.sh.
  - The old pipeline stops via logs/run_dry_training.stop once its imf chain (job 24233627 onwards) has ended. The chain itself is untouched.
  - Order and sets are in the script header.
  - GPU work is strictly sequential on dev-g: imf dry chain -> sqrt smoke -> pmf dry chain -> imf dry post -> imf sqrt chain -> pmf dry post
    -> pmf sqrt chain -> sqrt posts -> pmf own-input full years.
  - CPU scoring runs in the background (one step at a time, lock logs/.cpu_post.lock).
- Full year 2022: every model gets y2022_p1/p2/p3 (all hours Jan-Apr / May-Aug / Sep-Dec, 4 members, AR(1) tau 6 h) on its application
  input (EUR-12).
  - Samples are kept in inference/<tag>/y2022_p*/ (float32, ~18 GB per part) for extra scores later.
  - Scored as year_tf_p1..3 (imf also year_tf_df_p*) on the 'small' CPU partition; scripts 23 and 25 run on every part.
  - The pmf models also get a full year on their own input (lowest priority, last).
- Sqrt rain (design 2026-11-28):
  - common/pyshims/pr_transform.py v1 (md5 855c5d5b): TopNormalizerSqrtPr, a subclass of anemoi TopNormalizer under the same key.
    It applies s = sqrt(max(pr,0)/c) to pr before the normaliser (input_lres and output) and pr = c*max(s,0)^2 after it.
  - pr is a direct prediction field, normalizer 'none' for pr.
  - scripts/35_pr_sqrt_scale.py v1 (md5 ec4674bb): c = var(sqrt(pr)) of the TEB-fixed y, every 7th hour 2018-2021 = 3.156604e-05 kg m-2 s-1
    (datasets/walps256/side/pr_sqrt_scale_train2018-2021.json). 1 mm/h -> s ~ 3.0; max 2018-2021 (94 mm/h) -> s ~ 28.8; wet (>= 0.1 mm/h) 10.8 %.
  - scripts/36_test_pr_transform.py v1.1 (md5 9e407625): CPU unit test, 12/12 PASS (round trip, dry = 0, negative s -> 0, data_index,
    torch.save/load, refusal without pr in normalizer.none). v1 had a test bug: data_index passed to forward.
  - configs/dif_imf_dfv3_sqrtpr_x_parent.yaml (eval dif_imf_driftfree_v3_sqrtpr) and configs/dif_pmf_urbaug_sqrtpr.yaml
    (eval dif_pmf_urbaug_sqrtpr, dif_pmf_urbaug_sqrtpr_on_parent): identical to the dry configs except the rain lines.
  - configs/dif_imf_dfv3_sqrtpr_smoke_x_parent.yaml: 1-epoch smoke. scripts/37_check_sqrt_smoke.py v1 (md5 3f999073) is the go/no-go
    for the two full sqrt trainings: finite, pr >= 0, mean pr and wet fraction within x2 of the target, and RMSE within x2 (pr x2.5)
    of the drift-free v3 fine-tune on the same 48 h. Output eval/sqrt_smoke_check.json.
  - scripts/00_preflight.py v5 (md5 b0980c79, backup .00_preflight_v4_backup.py): P2 accepts direct_prediction_fields; unchanged for
    the other configs. Pre-flight of the 3 sqrt configs: 23 PASS each.
- Estimate: ~86 h on dev-g in total, ~350 GPU-h. Expected end: Sunday 2026-12-07 if dev-g has no long queues.
