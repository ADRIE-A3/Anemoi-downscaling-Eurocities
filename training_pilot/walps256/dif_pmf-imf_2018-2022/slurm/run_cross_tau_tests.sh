#!/bin/bash
# =====================================================================================
# run_cross_tau_tests.sh -- two tests on dev-g, one GPU job at a time (user rule: GPU jobs on dev-g; dev-g allows 1 job per user), 2026-12-03
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_cross_tau_tests.sh
# Start: setsid -f bash slurm/run_cross_tau_tests.sh > logs/run_cross_tau_tests.log 2>&1 < /dev/null      STOP: touch logs/run_cross_tau_tests.stop
# TEST 1 symmetric cross test: imf models applied to COARSENED EUROCITIES (x-perfect, an input type they never saw; mirror of pmf on EUR-12)
#   tags dif_imf_on_coarsened (dif_imf, epoch 20) and dif_imf_driftfree_v2_on_coarsened (drift-free v2, epoch 4); no 'parent' in the tag ->
#   11/14 use the x-perfect zarr. Labels even20 (even months, independent noise) and jja20_ar6 (AR(1) tau 6 h, churn 0).
#   Scored vs the TEB-fixed target: even_tf, even_tf_df, jja20_ar6_tf.
# TEST 2 noise settings on drift-free v2 (EUR-12 input, tag dif_imf_driftfree_v2_x_parent), 2022-07-23..08-05, 5 members:
#   jja20_tauv    per-variable tau = measured target-detail decorrelation (scripts/33_target_detail_lag1.py, block):
#                 huss 8, pr 1.3, psl 15, tas 7, uas 3, vas 3 h; churn 0
#   jja20_ar6_ch  tau 6 h for all, churn 2.5 (checkpoint value; churn noise independent per hour)
#   jja20_tauv_ch per-variable tau, churn 2.5
#   Scored jja20_*_tf. Built-in check of the noise-axis order: with per-variable tau the pr/uas lag-1 must drop relative to jja20_ar6.
# POST: 23_coherent_summary_6c.py and 25_uhi_cities_6c.py for every new set. Uses scripts/11_sample_2022.py v5 (md5 dfa1e5c1).
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022; cd $RD
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/env/containers
TEB=$R/datasets/walps256/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
STOP=$RD/logs/run_cross_tau_tests.stop; rm -f $STOP
BLK=2022-07-23T00:2022-08-05T23
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 20"
AR6="--blocks $BLK --members 5 --steps 20 --churn 0 --noise ar1 --tau 6"
TAUV="huss=8,pr=1.3,psl=15,tas=7,uas=3,vas=3"
CK_IMF=$RD/output/diff6b_x_parent/checkpoint/fd23399c0f324572a8981529ffd97cee/inference-anemoi-by_epoch-epoch_019-step_087600.ckpt
CK_V2=$RD/output/dif_imf_driftfree_v2_x_parent/checkpoint/b5dd8513e0b44ff4b97800b4316489c4/inference-anemoi-by_epoch-epoch_003-step_017520.ckpt
log() { echo "[cross_tau $(date '+%F %T %Z')] $*"; }
stopped() { [ -f $STOP ]; }
submit_wait() {   # retries refused submissions every 60 s (dev-g: 1 job per user), waits; true if COMPLETED
  local J="" t=0
  until J=$(sbatch --parsable "$@" 2>/tmp/cross_tau_err_$$); do t=$((t+1)); [ $t -gt 1440 ] && { log "refused 24 h: $(cat /tmp/cross_tau_err_$$)"; return 1; }; stopped && return 1; sleep 60; done
  J=${J%%;*}; log "submitted $J ($*)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  local st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' '); log "job $J ended: $st"; [ "$st" = COMPLETED ]
}
post() {          # post <tag> <coherent sets comma list> <x zarr for 25> <uhi labels space list>
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py $1 $2 2>&1 | grep -v '^ic|' | cut -c1-160
  local a=""; for l in $4; do a="$a $1/$l=$3"; done
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py $a 2>&1 | grep -v '^ic|' | grep -v '^ ' 
}
log "start (pid $$, host $(hostname))"
export DATA_SQSH=$TEB EXTRA_SQSH= CHECK=0
for T in dif_imf_on_coarsened dif_imf_driftfree_v2_on_coarsened; do
  mkdir -p eval/$T; [ -e eval/baseline_6b/$T ] || ln -s ../$T eval/baseline_6b/$T
  [ -e eval/baseline_6b/coherent_summary_$T.json ] || ln -s ../summary/coherent_summary_$T.json eval/baseline_6b/coherent_summary_$T.json
done
# ---- test 1
for T in dif_imf_on_coarsened dif_imf_driftfree_v2_on_coarsened; do
  stopped && exit 1
  CK=$CK_IMF; [ $T = dif_imf_driftfree_v2_on_coarsened ] && CK=$CK_V2
  base="--ckpt $CK --zarr-suffix=-tebfix"
  SAMPLE_RUNS="even20 $base $EVEN;jja20_ar6 $base $AR6" submit_wait -p dev-g --time=00:50:00 slurm/sample_6b.sbatch $T || { log "$T sampling failed"; continue; }
  EVAL_RUNS="$T even20 even_tf --zarr-suffix=-tebfix;$T even20 even_tf_df --zarr-suffix=-tebfix --target df;$T jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix" \
    submit_wait slurm/eval_6b.sbatch || { log "$T scoring failed"; continue; }
  post $T jja20_ar6_tf eurocities-x-perfect-walps256-2018-2022-tebfix.zarr "jja20_ar6"
done
# ---- test 2
T=dif_imf_driftfree_v2_x_parent; base="--ckpt $CK_V2 --zarr-suffix=-tebfix --blocks $BLK --members 5 --steps 20 --noise ar1"
stopped && exit 1
SAMPLE_RUNS="jja20_tauv $base --churn 0 --tau $TAUV;jja20_ar6_ch $base --churn 2.5 --tau 6;jja20_tauv_ch $base --churn 2.5 --tau $TAUV" \
  submit_wait -p dev-g --time=01:10:00 slurm/sample_6b.sbatch $T || { log "test 2 sampling failed"; exit 1; }
EVAL_RUNS="$T jja20_tauv jja20_tauv_tf --zarr-suffix=-tebfix;$T jja20_ar6_ch jja20_ar6_ch_tf --zarr-suffix=-tebfix;$T jja20_tauv_ch jja20_tauv_ch_tf --zarr-suffix=-tebfix" \
  submit_wait slurm/eval_6b.sbatch || { log "test 2 scoring failed"; exit 1; }
post $T jja20_tauv_tf,jja20_ar6_ch_tf,jja20_tauv_ch_tf eurocities-x-parent-walps256-2018-2022-tebfix.zarr "jja20_tauv jja20_ar6_ch jja20_tauv_ch"
log "ALL DONE"
