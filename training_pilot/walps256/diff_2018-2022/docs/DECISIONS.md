# Step 6b decisions (D6b-*)

Folder `training_pilot/walps256/diff_2018-2022/`. Plan decisions D8, D13, D18, D21-D26 and 6a decisions D6a-* apply unless changed here.

- **D6b-1 Same everything as 6a except the diffusion settings.** `configs/diff6b_x_perfect.yaml` is the 6a config
  (`period_2018-2022/configs/det6a_x_perfect.yaml`, md5 cd3d872964c4feb202baeea021a7efad) with only the `(6b)` lines changed: same paper-size model
  (512 ch, 16 layers, 8 heads, 62.2M), graph, data, residual statistics (2018-2021), 8 GCDs, effective lr 1e-3, warm-up 1000,
  RAM staging, seeds. Why: 6a is then the deterministic twin, so any difference is due to the diffusion objective/sampling.
  Alternative (tune lr etc. now) rejected: that is 6c. Pre-flight P8 enforces it.
- **D6b-2 pr below zero (O13; user decision 2026-11-28).** Main 6b runs keep pr as a residual without bound; the evaluation
  clips pr at 0 (and reports the raw negative fraction). What a transformed pr would need (code read 2026-11-28, venv
  anemoi-venv-20261125):
  1. anemoi-models has remappers (`preprocessing/remapper.py`, `ds_remapper.py` TopRemapper with separate input_lres /
     input_hres / output remappers; methods log1p, sqrt, boxcox, power, asinh, ...).
  2. The downscaler de-normalises the predicted RESIDUAL and adds it to M.x (`add_interp_to_state`); log/sqrt of a residual
     is undefined for negative values. So pr must become a direct (non-residual) field: `data.direct_prediction_fields: [pr]`,
     pr removed from `data.residual_fields`.
  3. For a direct field the datamodule normalises with the BASE y statistics of pr (`downscalingdatamodule.py` ~l.79), i.e.
     raw-pr mean/std, not statistics of the transformed pr; these must be made consistent (remapper `normalizer` option or our
     own statistics).
  4. pr is stored in kg m-2 s-1 (typical 1e-4), so log1p(pr) is practically the identity; a useful transform needs a scale,
     e.g. sqrt/power, or log1p(pr / c) with c ~ 0.1 mm/h.
  Conclusion: possible, but it changes the prediction target of pr (direct instead of residual) and the statistics.
  **User decision 2026-11-28: the pr transform is tested in 6c (hyperparameter tuning), not in 6b.** All 6b runs keep pr as
  a residual and clip at 0 in the evaluation. Proposed 6c design (not yet built): pr direct, own scaled-power preprocessor
  in pyshims (s = (max(pr,0)/c)^0.5, inverse c*max(s,0)^2, c so that std(s) ~ 1 over 2018-2021), pr normaliser 'none';
  CPU round-trip test, then a 1-epoch run scored against the 6b-0 smoke on the same hours.
- **D6b-3 Length = 20 epochs, chosen afterwards on CRPS (agreed 2026-11-28).** Every epoch checkpoint is kept (20 x ~0.75 GB).
  In diffusion mode the validation loss is the training loss at a RANDOM noise level per sample
  (`downscaler.py` validation_step -> `_step(training_mode=True)`), so it is a noisy convergence monitor only, not a skill
  score. The training length is chosen by sampling members (4 members, ~240 hours in the odd months of 2022) for saved
  epochs and scoring the fair CRPS per variable; even months give the final score.
- **D6b-4 Data: current walps256 data, no waiting for the huss/tas fix (user decision 2026-11-28).** The bad y huss
  pixel-hours (D6a-8) are masked in all scores, as in 6a. Share of affected training pixel-hours is negligible.
- **D6b-5 Sampler = ds-collab low-noise defaults, written into the config** (`inference_defaults`: Karras 88 -> 0.03, rho 7,
  40 Heun steps, churn 2.5 for 0.75 < sigma < 88, S_noise 1.05; Anemoi-D2 uses 40 Heun steps). Stored in the checkpoint,
  so anemoi-inference and `11_sample_2022.py` use the same sampler; `--steps` overrides only the step count.
- **D6b-6 Smoke-test design.** 1 full epoch (4,380 steps, own cosine schedule) so that the samples are recognisable
  fields; validation cut to 100 batches per GCD. Sampling on 2 contrasting days: 2022-07-18 (heatwave day) and 2022-08-18
  (derecho over Corsica / N Italy), 5 members, 40 and 20 steps. Cost ~3-4 GPU-h.
- **D6b-7 Deterministic baseline on the same hours (user rule 2026-11-28).** Every 6b score table includes the 6a
  deterministic twin (det6a_x_perfect or det6a_x_parent, inference-last) and bilinear, evaluated on exactly the same
  hours and pixels (12_smoke_check_6b.py reads the 6a 2022 predictions by date).
- **D6b-8 Hybrid route for ALL variables (user agreement 2026-11-28).** One model for all six variables, so that the variables
  inside one member are consistent (heat index needs tas and huss from the same member). The hybrid run 6b-3 starts from
  the 6b-1 weights and fine-tunes on x_parent.
- **D6b-9 Members one after the other (changed 2026-11-28 after a CPU test).** First design: repeat the inputs M times
  along the ensemble axis and draw all members in one batched call. The CPU test `scripts/92_test_sample_cpu.py`
  (6a checkpoint, M=2) failed in the encoder's edge-sharded mapper (`mapper.py forward_with_edge_sharding` ->
  `khop_edges.drop_unconnected_src_nodes`: IndexError 6649 vs 4096 hidden nodes): the 'edges' path assumes one sample per
  call (training and 6a always had batch 1). Alternatives: switch sampling to shard_strategy 'heads' (other code path,
  untested, and the full domain needs 'edges', D23) or patch anemoi (rejected: no stack changes in a pilot). Chosen: one
  sampler call per member. Cost per member-hour is the same order; only the batching speed-up is lost. Seeds:
  `manual_seed((seed*1000003 + zarr index)*101 + member)`, so a draw does not depend on how hours are split over GPUs.
- **D6b-10 Epoch selection rule for 6b-1/6b-2 (fixed 2026-11-29, before any selection result; user go 2026-11-29).**
  Selection set: odd months of 2022, days 1,4,7,... of each month, 00/06/12/18 UTC (256 h), 4 members, 40 Heun steps,
  epochs 2,4,...,20. Score: S(e) = mean over the 6 variables of CRPS_v(e) / CRPS_v(last epoch) (fair CRPS, physical units,
  pr clipped at 0, bad huss pixel-hours masked). Chosen = the epoch with the lowest S if S < 0.99 (more than 1 % better than
  the last epoch), otherwise the last epoch; the later epoch on exact ties. Final score: even months, same days/hours (252 h),
  4 members, for the chosen and the last epoch, with the 6a deterministic twin and bilinear on the same hours.
  Why: CRPS is the agreed 6b criterion; normalising by the last epoch lets each variable count equally; the 1 % margin
  avoids picking an earlier epoch on noise; odd/even months keep selection and final score on different hours with all
  seasons in both. Alternatives: total validation loss (rejected: in diffusion mode it is the loss at a random noise level,
  D6b-3); per-variable choice (rejected for one model: variables must come from the same member, D6b-8; the per-variable best
  epochs are reported). Only 4 hours of the day are sampled to keep the cost at ~1 GPU-h per checkpoint; the diurnal cycle
  is covered in the final 14-day blocks. Scripts: 11_sample_2022.py v3, 12_smoke_check_6b.py v2, 13_select_epoch_6b.py,
  slurm/score_6b.sbatch, slurm/run_select_6b.sh (started after 6b-2, runs unattended).
- **D6b-11 Hybrid run 6b-3 (user go 2026-11-30).** `configs/diff6b_hybrid_x_parent.yaml`: start from the 6b-1 model at epoch 20
  (chosen by D6b-10) and fine-tune on x_parent input. Settings and reasons:
  1. Weights only (`load_weights_only`, `transfer_learning`): new optimiser, new lr schedule, global step 0.
  2. Normalisation stays that of 6b-1 (x_perfect residual statistics). Not a free choice: the normaliser statistics are
     persistent buffers (`multi_dataset_normalizer.py` `_norm_mul/_norm_add`) and are overwritten by the loaded weights, so
     the config states the x_perfect residual statistics to match what the model really uses. Consequence: x_parent residuals
     (std 2-3x larger) appear as larger normalised values; the fine-tune has to learn that. Alternative (x_parent statistics
     with the pretrained weights) would need code changes and would change the meaning of every pretrained output at once.
  3. 4 epochs (17,520 steps) in ONE dev-g job, peak effective lr 2.5e-4 (a quarter of 6b-1), warm-up 500, cosine to 3e-7.
     Why: a fine-tune should adapt, not overwrite, the pretrained model; 6b-2 needed > 10 epochs from scratch, so 4 epochs
     from a pretrained model is a fair, cheap test (~9.7 GPU-h). Alternatives: the full 1e-3 schedule (risk of erasing the
     pretrained fine-scale skill), freezing parts of the network (plan option, kept for 6c).
  4. Never resume a warm-started run: anemoi gives the warm-start path priority over the run's own last.ckpt
     (`train.py` `last_checkpoint`), so a second job would reload the 6b-1 weights and restart at step 0. Guards:
     `slurm/train_6b.sbatch` v2 stops a warm-started config that already has a run dir; pre-flight P12 checks one-job length.
  5. run_tag contains `x_parent`, so sampling/scoring use the x_parent zarr and the 6a x_parent twin. Scoring: epochs 1-4 on
     the selection set and the D6b-10 rule, then even months; compare with 6b-2 (`eval/diff6b_x_parent/even_check.md`, same hours).
- **D6b-12 Baseline evaluation blocks (2026-11-30, rule fixed before any block score).** Four continuous 14-day blocks of
  2022, chosen objectively from the target by `scripts/15_choose_blocks_6b.py` (domain-mean tas and pr from 00/06/12/18 UTC,
  14-day running means inside one season): DJF lowest tas -> 6-19 Jan (274.7 K vs season 277.1 K); MAM highest pr ->
  20 Mar-2 Apr (5.4 vs 2.7 mm/day); JJA highest tas -> 23 Jul-5 Aug (297.9 vs 294.3 K); SON highest pr -> 9-22 Nov
  (6.9 vs 3.1 mm/day). Every hour, 5 members, 40 Heun steps; the JJA block also with 20 steps. The blocks overlap the
  odd-month selection hours only marginally, and the selection chose the last epoch anyway, so they are not selection-biased.
  Deliberately "interesting" (cold pools, heatwave, wet spells) rather than average weeks: they stress tails and time coherence.
- **D6b-13 City/rural definition for the UHI diagnostics.** City = sfturf >= 30 % within 12 km of the centre; rural =
  sfturf < 5 %, land > 50 %, 15-40 km from the centre and within 150 m of the city's median orography (relaxed only if fewer
  than 50 pixels). Pixel counts: Milan 49/324, Turin 26/417, Lyon 52/303, Marseille 26/97 (city/rural). A simple, transparent
  definition for model-vs-model comparison; not the definition of the UHI paper (urclimask), which can be swapped in later.
- **D6b-14 Baseline evaluation design (`14_evaluate_6b.py` compute + `16_baseline_figures_6b.py` figures).** Computation and
  figures are separated so figures can be redone on a login node. Conventions identical to 6a (07_evaluate_6a.py): same
  region masks, Hann-windowed radial spectra, effective-resolution definition, FSS thresholds/windows, rain-cell definition,
  bad huss pixel-hours masked, pr clipped at 0. Verified: on the smoke samples it reproduces 12_smoke_check_6b.py exactly
  (CRPS huss 0.1558, pr 0.03718, psl 7.81, tas 0.2806, uas 0.3212, vas 0.3293) and on the even months the 6b-1 numbers of
  eval/diff6b_x_perfect/even_check.md (CRPS huss 0.06467, pr 0.01535, psl 3.799, tas 0.1163, uas 0.09489, vas 0.09621). Sets: Part A = even months (252 h, 4 members, already sampled), Part B = the D6b-12 blocks.
- **D6b-15 Test: the x_perfect-trained model on real EUR-12 input (user go 2026-12-01).** Run tag `diff6b_xperf_on_x_parent` =
  the 6b-1 epoch-20 checkpoint (output/diff6b_x_perfect/checkpoint/e37220f88c564eebaf2df4c332c400f9/
  inference-anemoi-by_epoch-epoch_019-step_087600.ckpt) sampled with x_parent input. Implemented through the existing tag
  convention (11/12/14 pick the input zarr and the 6a twin from 'parent' in the tag), so no validated script changed;
  alternative: an explicit --x-input option in three scripts (rejected: more changes for the same result). Sets as for 6b-2:
  even months (fin_ep20, 252 h, 4 members, 40 steps) and the JJA block (jja20, 5 members, 20 steps), with the same seeds per
  hour and member, so the comparison with 6b-2 is paired. The model keeps its own x_perfect normaliser and residual statistics,
  as in a real application. Question: does option A (members share the input's large scale) come for free, and at what cost
  in skill and realism on a real parent? Compared in scripts/19_xperf_on_parent_6b.py.

