#!/bin/bash
# watch_coherent_pmf_6c.sh -- wait for the dev-g resubmission 24208235 of the time-coherent sampling of dif_pmf_on_parent
# (replaces small-g job 24189483, cancelled after ~16 h in the queue), then score the 4 sets with 14_evaluate_6b.py (raw, then
# drift-free target) and update the compact table (23_coherent_summary_6c.py).  Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/watch_coherent_pmf_6c.sh
cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
while squeue -h -j 24208235 2>/dev/null | grep -q .; do sleep 120; done
echo "sampling job ended $(date -Is): $(sacct -j 24208235 -X -n -o State | head -1)"
for RUNS in "diff6b_xperf_on_x_parent jja20_c0 jja20_c0;diff6b_xperf_on_x_parent jja20_frz jja20_frz;diff6b_xperf_on_x_parent jja20_ar6 jja20_ar6;diff6b_xperf_on_x_parent jja20_ar24 jja20_ar24" "diff6b_xperf_on_x_parent jja20_c0 jja20_c0_df --target df;diff6b_xperf_on_x_parent jja20_frz jja20_frz_df --target df;diff6b_xperf_on_x_parent jja20_ar6 jja20_ar6_df --target df;diff6b_xperf_on_x_parent jja20_ar24 jja20_ar24_df --target df"; do
  until J=$(EVAL_RUNS="$RUNS" sbatch --parsable slurm/eval_6b.sbatch 2>/dev/null); do sleep 60; done
  echo "submitted eval $J $(date -Is)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  echo "eval $J ended: $(sacct -j $J -X -n -o State | head -1)"
done
bash ../../../env/containers/run.sh python scripts/23_coherent_summary_6c.py diff6b_xperf_on_x_parent jja20_v3,jja20_c0,jja20_frz,jja20_ar6,jja20_ar24 2>&1 | grep -v '^ic|'
echo DONE
