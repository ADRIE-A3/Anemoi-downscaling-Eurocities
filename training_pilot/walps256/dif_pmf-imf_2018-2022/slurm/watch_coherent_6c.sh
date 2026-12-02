#!/bin/bash
# watch_coherent_6c.sh -- wait for the two time-coherent sampling jobs (24189480, 24189483), then score the 8 sets with
# 14_evaluate_6b.py v3 (raw, then drift-free target). Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/watch_coherent_6c.sh ; log logs/watch_coherent_6c.log
cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
while squeue -h -j 24189480,24189483 2>/dev/null | grep -q .; do sleep 120; done
echo "sampling jobs ended $(date -Is): $(sacct -j 24189480,24189483 -X -n -o JobID,State | tr -s ' ')"
for RUNS in "diff6b_x_parent jja20_c0 jja20_c0;diff6b_x_parent jja20_frz jja20_frz;diff6b_x_parent jja20_ar6 jja20_ar6;diff6b_x_parent jja20_ar24 jja20_ar24;diff6b_xperf_on_x_parent jja20_c0 jja20_c0;diff6b_xperf_on_x_parent jja20_frz jja20_frz;diff6b_xperf_on_x_parent jja20_ar6 jja20_ar6;diff6b_xperf_on_x_parent jja20_ar24 jja20_ar24" "diff6b_x_parent jja20_c0 jja20_c0_df --target df;diff6b_x_parent jja20_frz jja20_frz_df --target df;diff6b_x_parent jja20_ar6 jja20_ar6_df --target df;diff6b_x_parent jja20_ar24 jja20_ar24_df --target df;diff6b_xperf_on_x_parent jja20_c0 jja20_c0_df --target df;diff6b_xperf_on_x_parent jja20_frz jja20_frz_df --target df;diff6b_xperf_on_x_parent jja20_ar6 jja20_ar6_df --target df;diff6b_xperf_on_x_parent jja20_ar24 jja20_ar24_df --target df"; do
  until J=$(EVAL_RUNS="$RUNS" sbatch --parsable slurm/eval_6b.sbatch 2>/dev/null); do sleep 60; done
  echo "submitted eval $J $(date -Is)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  echo "eval $J ended: $(sacct -j $J -X -n -o State | head -1)"
done
echo DONE
