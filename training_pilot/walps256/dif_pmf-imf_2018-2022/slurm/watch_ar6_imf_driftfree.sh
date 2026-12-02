#!/bin/bash
# watch_ar6_imf_driftfree.sh -- follow-up of the AR(1) (tau 6 h) sampling of dif_imf_driftfree (run tag diff6c_imf_df_x_parent), 2026-12-02
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/watch_ar6_imf_driftfree.sh
# Start (login node): setsid -f bash slurm/watch_ar6_imf_driftfree.sh > logs/watch_ar6_imf_driftfree.log 2>&1 < /dev/null
# Steps: 1. wait for sampling job J1 and scoring job J2 (ids in logs/ar6_imf_driftfree_jobs.txt: J1 J2 J3)
#        2. submit the saturation check of the new set (debug allows only a few jobs per user -> retry every 2 min), wait for it
#        3. 23_coherent_summary_6c.py diff6c_imf_df_x_parent jja20_ar6_tf (time statistics, merged into the coherent json)
#        4. 25_uhi_cities_6c.py diff6c_imf_df_x_parent/jja20_ar6 (15-city night UHI, merged into uhi_cities_6c.json)
set -u
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022; cd $RD
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/env/containers
TEB=$R/datasets/walps256/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
read J1 J2 J3 < logs/ar6_imf_driftfree_jobs.txt
log() { echo "[$(date '+%F %T %Z')] $*"; }
log "waiting for sampling $J1 and scoring $J2"
while squeue -h -j $J1,$J2 2>/dev/null | grep -q .; do sleep 120; done
log "ended: $(sacct -j $J1,$J2 -X -n -o JobID,State | tr -s ' ' | tr '\n' ';')"
[ "$(sacct -j $J2 -X -n -o State | head -1 | tr -d ' ')" = COMPLETED ] || { log "scoring not COMPLETED -> stop"; exit 1; }
until J4=$(sbatch --parsable slurm/check_saturation.sbatch "diff6c_imf_df_x_parent/jja20_ar6" 2>/dev/null); do sleep 120; done
log "saturation check of jja20_ar6: job $J4"
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py diff6c_imf_df_x_parent jja20_ar6_tf 2>&1 | grep -v '^ic|'
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py \
  diff6c_imf_df_x_parent/jja20_ar6=eurocities-x-parent-walps256-2018-2022-tebfix.zarr 2>&1 | grep -v '^ic|'
while squeue -h -j $J4 2>/dev/null | grep -q .; do sleep 60; done
log "saturation check $J4: $(sacct -j $J4 -X -n -o State | head -1)"
log DONE
