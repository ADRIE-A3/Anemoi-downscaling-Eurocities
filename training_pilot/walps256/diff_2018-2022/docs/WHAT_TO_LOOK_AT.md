# What to look at (step 6b)

## While the smoke test runs
- `logs/run_smoke_6b.log`: the driver; last line `ALL DONE` when everything finished.
- `logs/chain_diff6b_smoke.log`: training chain (job id, state, GPU-h); `logs/train_6b_c6b_diff6b_smoke_<jobid>.out`: the job.
- `output/diff6b_smoke/preflight_<jobid>.txt`: pre-flight; all PASS, P7b shows the diffusion settings.
- `output/diff6b_smoke/perf.csv`: s/step and memory every 10 steps (compare with 6a: 0.435 s/step, 1.9 GB per GCD).
- `logs/sample_6b_<jobid>.out`: sampling; per rank "s per call" and "s per member-hour".

## Smoke-test result: `eval/diff6b_smoke/smoke_check.md`
- **Training works** if the validation loss is finite and lower at the end than at the start (it is noisy by design, D6b-3).
- **Sampling works** if the member maps look like weather (not noise) and two members differ in the details but agree on
  the large scale (fronts, sea breeze, mountain-valley contrasts). Map file: `smoke_maps_smoke40.png`.
- **Fine detail**: fine-std ratio and gradient ratio of a member should be near 1 (6a deterministic: below 1 = too smooth).
- **CRPS vs MAE 6a**: after only 1 epoch the CRPS can still be worse than the 6a MAE; this is a plumbing test, not the verdict.
- **Spread-skill**: far below 1 = members too similar; far above 1 = too noisy.
- **pr**: wet-hour frequency and p99.9 of a member compared with the target and with the 6a drizzle problem.
- **Cost**: GPU-h per member-hour for 40 and 20 steps, and the extrapolated selection / final-scoring cost.
