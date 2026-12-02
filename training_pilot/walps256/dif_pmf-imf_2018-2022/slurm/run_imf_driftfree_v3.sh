#!/bin/bash
# =====================================================================================
# run_imf_driftfree_v3.sh -- unattended pipeline for the imf fine-tune on the drift-free target v3 (started by the Hortense watcher
#   GIS/analysis/ANEMOI_downscaling/driftfree_target_v3/scripts/02_watch_transfer.sh after the image passed its checks on LUMI)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_imf_driftfree_v3.sh
# Start by hand if needed (login node): setsid -f bash slurm/run_imf_driftfree_v3.sh > logs/run_imf_driftfree_v3.log 2>&1 < /dev/null
# STOP: touch logs/run_imf_driftfree_v3.stop
# Steps (helpers copied from slurm/run_6c.sh v4):
#   1. pre-flight scripts/00_preflight.py dif_imf_driftfree_v3_x_parent (TEB-fixed image + v3 target image at /dfv3_sqsh)
#   2. training chain on dev-g: slurm/submit_chain.sh dif_imf_driftfree_v3_x_parent 17520 (4 epochs, ~10 GPU-h)
#   3. sampling (sample_6b.sbatch, dev-g) with the epoch-4 checkpoint:
#        jja20_ar6 = 2022-07-23..08-05, 5 members, AR(1) noise tau 6 h, churn 0 (default sampler since 2026-12-02)
#        even20    = even months (252 h, 4 members), independent noise (hour-by-hour scores; comparable with all earlier rows)
#   4. scoring (eval_6b.sbatch, debug): jja20_ar6_tf, jja20_ar6_tf_df, even_tf, even_tf_df (TEB-fixed target, raw and drift-free v1;
#      the drift-free v1 and v3 targets differ only in huss)
#   5. humidity check (check_saturation.sbatch: script 29) of jja20_ar6 and even20; time statistics (script 23, jja20_ar6_tf);
#      15-city night UHI (script 25, jja20_ar6); comparison table (script 28) is extended by hand afterwards.
#   eval/dif_imf_driftfree_v3 is the real folder; eval/baseline_6b/<run tag> is a symlink to it (layout of 2026-12-02).
# v1 2026-12-03 (copy of run_imf_driftfree_v2.sh; v3 target; sampling adds jja20_tauv = per-variable tau from scripts/33, needs 11_sample v5)
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256; C=$R/env/containers
TEB=$D/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
DV3=$D/2018-2022_tebfix_y_driftfree_v3/walps256_y_dfv3_2018-2022-tebfix.sqsh
TAG=dif_imf_driftfree_v3_x_parent; NAME=dif_imf_driftfree_v3
STOP=$RD/logs/run_imf_driftfree_v3.stop; rm -f $STOP
BLK=2022-07-23T00:2022-08-05T23
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 20"
cd $RD
log() { echo "[run_imf_driftfree_v3 $(date '+%F %T %Z')] $*"; }
stopped() { [ -f $STOP ]; }
submit_wait() {   # submit_wait <sbatch args...> (env exported); retries refused submissions every 60 s; waits; true if COMPLETED
  local J="" t=0
  until J=$(sbatch --parsable "$@" 2>/tmp/run_dfv3_err_$$); do t=$((t+1)); [ $t -gt 1440 ] && { log "submission refused 24 h: $(cat /tmp/run_dfv3_err_$$)"; return 1; }; stopped && return 1; sleep 60; done
  J=${J%%;*}; log "submitted $J ($*)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  local st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' '); log "job $J ended: $st"; [ "$st" = COMPLETED ]
}
log "start (pid $$, host $(hostname))"
(cd $(dirname $DV3) && md5sum -c --quiet $(basename $DV3).md5) || { log "md5 of the v3 image FAILED -> stop"; exit 1; }
mkdir -p eval/$NAME; [ -e eval/baseline_6b/$TAG ] || ln -s ../$NAME eval/baseline_6b/$TAG
[ -e eval/baseline_6b/coherent_summary_$TAG.json ] || ln -s ../summary/coherent_summary_$TAG.json eval/baseline_6b/coherent_summary_$TAG.json
export DATA_SQSH=$TEB EXTRA_SQSH=$DV3:/dfv3_sqsh
ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$TEB:/walps256_sqsh:image-src=/,$DV3:/dfv3_sqsh:image-src=/ \
  PYTHONPATH=$RD/pyshims bash $C/run.sh python scripts/00_preflight.py $TAG > logs/preflight_${TAG}_login.txt 2>&1
grep -q "RESULT PASS" logs/preflight_${TAG}_login.txt || { log "PRE-FLIGHT FAILED (logs/preflight_${TAG}_login.txt) -> stop"; exit 1; }
log "pre-flight PASS -> training chain on dev-g"
SBATCH_EXTRA="" bash slurm/submit_chain.sh $TAG 17520 > logs/chain_$TAG.log 2>&1
log "chain ended: $(tail -1 logs/chain_$TAG.log)"
CK=$(ls $RD/output/$TAG/checkpoint/*/inference-anemoi-by_epoch-epoch_003-step_017520.ckpt 2>/dev/null | head -1)
[ -n "$CK" ] || { log "no epoch-4 checkpoint -> stop"; exit 1; }
log "checkpoint $CK"
base="--ckpt $CK --zarr-suffix=-tebfix"
export EXTRA_SQSH=""      # sampling/scoring need only the TEB-fixed image (14_evaluate_6b.py builds the drift-free scoring target itself)
export CHECK=0 SAMPLE_RUNS="jja20_ar6 $base --blocks $BLK --members 5 --steps 20 --churn 0 --noise ar1 --tau 6;jja20_tauv $base --blocks $BLK --members 5 --steps 20 --churn 0 --noise ar1 --tau huss=8,pr=1.3,psl=15,tas=7,uas=3,vas=3;even20 $base $EVEN"
submit_wait -p dev-g --time=01:30:00 slurm/sample_6b.sbatch $TAG || { log "sampling failed -> stop"; exit 1; }
export EVAL_RUNS="$TAG jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix;$TAG jja20_tauv jja20_tauv_tf --zarr-suffix=-tebfix;$TAG jja20_ar6 jja20_ar6_tf_df --zarr-suffix=-tebfix --target df;$TAG even20 even_tf --zarr-suffix=-tebfix;$TAG even20 even_tf_df --zarr-suffix=-tebfix --target df"
submit_wait slurm/eval_6b.sbatch || { log "scoring failed -> stop"; exit 1; }
submit_wait slurm/check_saturation.sbatch "$TAG/jja20_ar6 $TAG/jja20_tauv $TAG/even20" || log "saturation check failed (continuing)"
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py $TAG jja20_ar6_tf,jja20_tauv_tf 2>&1 | grep -v '^ic|'
ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py \
  $TAG/jja20_ar6=eurocities-x-parent-walps256-2018-2022-tebfix.zarr $TAG/jja20_tauv=eurocities-x-parent-walps256-2018-2022-tebfix.zarr 2>&1 | grep -v '^ic|'
log "ALL DONE -> eval/$NAME/, eval/summary/{coherent_summary_$TAG.json, uhi_cities_6c.json, member_saturation.json}"
