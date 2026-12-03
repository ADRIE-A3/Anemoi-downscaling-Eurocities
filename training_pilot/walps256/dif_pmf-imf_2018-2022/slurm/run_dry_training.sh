#!/bin/bash
# =====================================================================================
# run_dry_training.sh -- unattended pipeline of the DRY TRAINING (rehearsal of the final recipe before the future years exist):
#   imf from scratch on the drift-free target v3 + pmf from scratch with the urban-augmented input (user decisions 2026-12-03)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_dry_training.sh
# Start (login node): setsid -f bash slurm/run_dry_training.sh > logs/run_dry_training.log 2>&1 < /dev/null
# STOP after the current job: touch logs/run_dry_training.stop  (and logs/chain_<cfg>.stop for a running chain)
# Steps:
#   1. md5 of the 3 data images; pre-flight scripts/00_preflight.py for both configs (login node, before any GPU job)
#   2. imf training chain on dev-g: slurm/submit_chain.sh dif_imf_dfv3_scratch_x_parent (20 epochs, 5 jobs, ~12 node-h = ~48 GPU-h)
#   3. pmf training chain (dif_pmf_urbaug_scratch, same size) starts when the imf chain ends; at the same time the imf post-processing
#      runs (dev-g allows one job per user, so the two alternate through the retry loops)
#   4. post-processing per model (default sampler since 2026-12-03: AR(1) tau 6 h, churn 0, 20 steps):
#      a. weight average of epochs 17-20 (scripts/34_average_checkpoints.py, CPU, login node) -> inference-avg-epoch_016-019.ckpt
#      b. sampling (sample_6b.sbatch, dev-g):
#           imf : AVERAGE jja20_ar6 (2022-07-23..08-05, 5 members) + even20 (even months, 252 h, 4 members, independent noise);
#                 LAST epoch even20_last (only to decide whether the average helps)
#           pmf : AVERAGE on EUR-12 (tag ..._on_x_parent) jja20_ar6 + even20; on its own input (coarsened EUROCITIES) even20;
#                 LAST epoch own input even20_last
#      c. scoring (eval_6b.sbatch): *_tf = vs TEB-fixed target, *_tf_df = vs drift-free target (imf only)
#      d. humidity check (29), time statistics (23), 15-city night UHI (25)
#   Comparison tables (28/31) are extended by hand afterwards.
# Cost estimate: 2 x ~48 GPU-h training + ~16 GPU-h sampling/scoring = ~110 GPU-h (1 dev-g node-hour = 4 GPU-h).
# v1 2026-12-03 (helpers copied from run_imf_driftfree_v3.sh)
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256; C=$R/env/containers
TEB=$D/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
DV3=$D/2018-2022_tebfix_y_driftfree_v3/walps256_y_dfv3_2018-2022-tebfix.sqsh
UAI=$D/2018-2022_tebfix_x_urbaug/walps256_x_urbaug_2018-2022-tebfix.sqsh
TI=dif_imf_dfv3_scratch_x_parent; NI=dif_imf_driftfree_v3_scratch
TP=dif_pmf_urbaug_scratch;        NP=dif_pmf_urbaug_scratch
TPP=${TP}_on_x_parent;            NPP=dif_pmf_urbaug_scratch_on_parent
STOP=$RD/logs/run_dry_training.stop; rm -f $STOP
BLK=2022-07-23T00:2022-08-05T23
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 20"
AR6="--blocks $BLK --members 5 --steps 20 --churn 0 --noise ar1 --tau 6"
XPAR=eurocities-x-parent-walps256-2018-2022-tebfix.zarr
cd $RD
log() { echo "[run_dry_training $(date '+%F %T %Z')] $*"; }
stopped() { [ -f $STOP ]; }
submit_wait() {   # submit_wait <sbatch args...> (env exported); retries refused submissions every 60 s; waits; true if COMPLETED
  local J="" t=0
  until J=$(sbatch --parsable "$@" 2>/tmp/run_dry_err_$$); do t=$((t+1)); [ $t -gt 2880 ] && { log "submission refused 48 h: $(cat /tmp/run_dry_err_$$)"; return 1; }; stopped && return 1; sleep 60; done
  J=${J%%;*}; log "submitted $J ($*)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  local st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' '); log "job $J ended: $st"; [ "$st" = COMPLETED ]
}
links() {   # links <tag> <name>: eval/<name> is the real folder, eval/baseline_6b/<tag> a symlink (layout of 2026-12-02)
  mkdir -p eval/$2; [ -e eval/baseline_6b/$1 ] || ln -s ../$2 eval/baseline_6b/$1
  [ -e eval/baseline_6b/coherent_summary_$1.json ] || ln -s ../summary/coherent_summary_$1.json eval/baseline_6b/coherent_summary_$1.json
}
preflight() {   # preflight <cfg> <extra binds>
  ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$TEB:/walps256_sqsh:image-src=/$2 \
    PYTHONPATH=$RD/pyshims bash $C/run.sh python scripts/00_preflight.py $1 > logs/preflight_${1}_login.txt 2>&1
  grep -q "RESULT PASS" logs/preflight_${1}_login.txt
}
average() {   # average <tag> -> prints ONLY the averaged checkpoint path on stdout (empty on failure; messages to stderr = the log)
  local CD=$(ls -d $RD/output/$1/checkpoint/*/ | head -1); local IN=$(ls ${CD}inference-anemoi-by_epoch-epoch_01[6-9]-step_*.ckpt 2>/dev/null)
  [ $(echo "$IN" | grep -c ckpt) = 4 ] || { log "$1: expected 4 epoch checkpoints 17-20, found: $IN" >&2; return 1; }
  bash $C/run.sh python scripts/34_average_checkpoints.py ${CD}inference-avg-epoch_016-019.ckpt $IN > logs/average_$1.log 2>&1 || { log "$1: averaging FAILED (logs/average_$1.log)" >&2; return 1; }
  echo ${CD}inference-avg-epoch_016-019.ckpt
}
last_ckpt() { ls $RD/output/$1/checkpoint/*/inference-anemoi-by_epoch-epoch_019-step_087600.ckpt 2>/dev/null | head -1; }

post_imf() {
  local CA=$(average $TI) CL=$(last_ckpt $TI)
  [ -n "$CA" ] && [ -n "$CL" ] || { log "imf: no checkpoints -> no post-processing"; return 1; }
  log "imf post: average $CA, last $CL"
  export DATA_SQSH=$TEB EXTRA_SQSH="" CHECK=0
  export SAMPLE_RUNS="jja20_ar6 --ckpt $CA --zarr-suffix=-tebfix $AR6;even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN;even20_last --ckpt $CL --zarr-suffix=-tebfix $EVEN"
  submit_wait -p dev-g --time=01:30:00 slurm/sample_6b.sbatch $TI || { log "imf sampling failed"; return 1; }
  export EVAL_RUNS="$TI jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix;$TI jja20_ar6 jja20_ar6_tf_df --zarr-suffix=-tebfix --target df;$TI even20 even_tf --zarr-suffix=-tebfix;$TI even20 even_tf_df --zarr-suffix=-tebfix --target df;$TI even20_last even_tf_last --zarr-suffix=-tebfix;$TI even20_last even_tf_df_last --zarr-suffix=-tebfix --target df"
  submit_wait slurm/eval_6b.sbatch || { log "imf scoring failed"; return 1; }
  submit_wait slurm/check_saturation.sbatch "$TI/jja20_ar6 $TI/even20" || log "imf saturation check failed (continuing)"
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py $TI jja20_ar6_tf 2>&1 | grep -v '^ic|'
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py $TI/jja20_ar6=$XPAR 2>&1 | grep -v '^ic|'
  log "imf post DONE -> eval/$NI/"
}
post_pmf() {
  local CA=$(average $TP) CL=$(last_ckpt $TP)
  [ -n "$CA" ] && [ -n "$CL" ] || { log "pmf: no checkpoints -> no post-processing"; return 1; }
  log "pmf post: average $CA, last $CL"
  export DATA_SQSH=$TEB EXTRA_SQSH="" CHECK=0
  export SAMPLE_RUNS="jja20_ar6 --ckpt $CA --zarr-suffix=-tebfix $AR6;even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN"
  submit_wait -p dev-g --time=01:30:00 slurm/sample_6b.sbatch $TPP || { log "pmf sampling on EUR-12 failed"; return 1; }
  export SAMPLE_RUNS="even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN;even20_last --ckpt $CL --zarr-suffix=-tebfix $EVEN"
  submit_wait -p dev-g --time=01:00:00 slurm/sample_6b.sbatch $TP || { log "pmf sampling on own input failed"; return 1; }
  export EVAL_RUNS="$TPP jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix;$TPP even20 even_tf --zarr-suffix=-tebfix;$TP even20 even_tf --zarr-suffix=-tebfix;$TP even20_last even_tf_last --zarr-suffix=-tebfix"
  submit_wait slurm/eval_6b.sbatch || { log "pmf scoring failed"; return 1; }
  submit_wait slurm/check_saturation.sbatch "$TPP/jja20_ar6 $TPP/even20" || log "pmf saturation check failed (continuing)"
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py $TPP jja20_ar6_tf 2>&1 | grep -v '^ic|'
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py $TPP/jja20_ar6=$XPAR 2>&1 | grep -v '^ic|'
  log "pmf post DONE -> eval/$NPP/ and eval/$NP/"
}

log "start (pid $$, host $(hostname))"
for I in $TEB $DV3 $UAI; do (cd $(dirname $I) && md5sum -c --quiet $(basename $I).md5) || { log "md5 FAILED: $I -> stop"; exit 1; }; done
log "md5 of the 3 images OK"
links $TI $NI; links $TP $NP; links $TPP $NPP
preflight $TI ",$DV3:/dfv3_sqsh:image-src=/" || { log "PRE-FLIGHT FAILED $TI (logs/preflight_${TI}_login.txt) -> stop"; exit 1; }
preflight $TP ",$UAI:/urbaug_sqsh:image-src=/" || { log "PRE-FLIGHT FAILED $TP (logs/preflight_${TP}_login.txt) -> stop"; exit 1; }
log "pre-flight PASS (both) -> imf chain on dev-g"
DATA_SQSH=$TEB EXTRA_SQSH=$DV3:/dfv3_sqsh SBATCH_EXTRA="" bash slurm/submit_chain.sh $TI > logs/chain_$TI.log 2>&1
log "imf chain ended: $(tail -1 logs/chain_$TI.log)"
stopped && { log "stop file -> stop"; exit 0; }
( DATA_SQSH=$TEB EXTRA_SQSH=$UAI:/urbaug_sqsh SBATCH_EXTRA="" bash slurm/submit_chain.sh $TP > logs/chain_$TP.log 2>&1 ) &
PCH=$!
log "pmf chain started (pid $PCH); imf post-processing in parallel"
post_imf
wait $PCH; log "pmf chain ended: $(tail -1 logs/chain_$TP.log)"
stopped && { log "stop file -> stop"; exit 0; }
post_pmf
log "ALL DONE -> eval/$NI, eval/$NPP, eval/$NP; eval/summary/{coherent_summary_*, uhi_cities_6c.json, member_saturation.json}"
