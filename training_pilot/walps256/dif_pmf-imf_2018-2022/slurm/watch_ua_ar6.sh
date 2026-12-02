#!/bin/bash
# watch_ua_ar6.sh -- after the AR(1) sampling (24225333) + scoring (24225334) of the urban-aug pmf on EUR-12: time statistics (23), 15-city UHI
# (25), humidity check (29, debug) of the pmf sets, then the scorecard (31). 2026-12-02.
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/watch_ua_ar6.sh ; log logs/watch_ua_ar6.log
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022; cd $RD
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/env/containers; TEB=$R/datasets/walps256/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
log() { echo "[$(date '+%F %T %Z')] $*"; }
while squeue -h -j 24225333,24225334 2>/dev/null | grep -q .; do sleep 120; done
log "ended: $(sacct -j 24225333,24225334 -X -n -o JobID,State | tr -s ' ' | tr '\n' ';')"
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py diff6c_pmf_urbaug_on_x_parent jja20_ar6_tf 2>&1 | grep -v '^ic|' | cut -c1-150
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py diff6c_pmf_urbaug_on_x_parent/jja20_ar6=eurocities-x-parent-walps256-2018-2022-tebfix.zarr 2>&1 | grep -v '^ic|' | tail -3
until J=$(sbatch --parsable slurm/check_saturation.sbatch "diff6b_xperf_on_x_parent/jja20 diff6b_xperf_on_x_parent/jja20_ar6 diff6c_pmf_cityfree_on_x_parent/jja20 diff6c_pmf_urbaug_on_x_parent/jja20 diff6c_pmf_urbaug_on_x_parent/jja20_ar6" 2>/dev/null); do sleep 120; done
log "saturation job $J"; while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done; log "saturation: $(sacct -j $J -X -n -o State | head -1)"
bash $C/run.sh python scripts/31_scorecard_finetune.py 2>&1 | grep -v '^ic|'
log DONE
