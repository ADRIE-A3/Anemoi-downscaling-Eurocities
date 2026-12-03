#!/bin/bash
# =====================================================================================
# run_dry_and_sqrt.sh -- unattended pipeline until Monday 2026-12-08: the two DRY TRAININGS (imf v3 target, pmf urban-aug; from scratch)
#   + two SQRT-RAIN twins + a FULL-YEAR 2022 evaluation of every model (user requests 2026-12-03)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_dry_and_sqrt.sh
# Start (login node): setsid -f bash slurm/run_dry_and_sqrt.sh > logs/run_dry_and_sqrt.log 2>&1 < /dev/null
# STOP after the current step: touch logs/run_dry_and_sqrt.stop   (a running training chain: touch logs/chain_<cfg>.stop)
# Replaces slurm/run_dry_training.sh v1, which is stopped by its stop file once the imf chain it started has ended (that chain keeps
# running untouched; this script waits for it).
#
# GPU sequence on dev-g (1 job per user, so strictly one after the other; priority order in case time runs out):
#   G1 wait for the imf dry chain (dif_imf_dfv3_scratch_x_parent); rerun the chain once if epoch 20 is missing
#   G2 sqrt SMOKE: 1 epoch of dif_imf_dfv3_sqrtpr_smoke_x_parent, 48 h x 2 members, scripts/37_check_sqrt_smoke.py -> SQRT_OK
#   G3 pmf dry chain (dif_pmf_urbaug_scratch)
#   G4 imf dry: weight average (epochs 17-20) -> default sets + full year 2022
#   G5 imf sqrt chain (dif_imf_dfv3_sqrtpr_x_parent)            [only if SQRT_OK]
#   G6 pmf dry: default sets (EUR-12 and own input) + full year on EUR-12
#   G7 pmf sqrt chain (dif_pmf_urbaug_sqrtpr)                   [only if SQRT_OK]
#   G8 imf sqrt: default sets + full year;  G9 pmf sqrt: default sets + full year on EUR-12
#   G10 lowest priority: full year on the pmf models' own input (coarsened EUROCITIES), dry and sqrt
# Sets (sampler AR(1) tau 6 h, churn 0, 20 steps unless said otherwise; averaged checkpoint unless '_last'):
#   jja20_ar6   2022-07-23..08-05, 5 members                       (comparable with all earlier rows)
#   even20      even months, every 3rd day, 00/06/12/18 UTC, 4 members, INDEPENDENT noise (earlier rows; last vs average)
#   even20_last the same with the last epoch (decides whether the weight average helps)
#   y2022_p1/p2/p3  ALL hours of 2022 (Jan-Apr / May-Aug / Sep-Dec, 4 members): the large set for extra scores later.
#                   samples stay in inference/<tag>/y2022_p*/ (float32, ~18 GB per part); 3 jobs because dev-g allows 3 h.
# CPU post-processing runs in the background, one step at a time (lock logs/.cpu_post.lock), so the GPU sequence never waits for it:
#   scoring eval_6b.sbatch: *_tf vs TEB-fixed target (+ *_tf_df vs drift-free target for imf); default sets on debug (30 min),
#   each year part (year_tf_p1..3, ~11,500 member-hours) on 'small' (2 h); humidity check (29) for the default sets only;
#   time statistics (23, reads the scorer's results.npz) and 15-city night UHI (25, all 03 UTC nights) on the login node.
# Estimated dev-g time ~86 h incl. overheads (4 x ~12.2 h training, ~1 h smoke, ~3 h default sets, 6 x ~4.9 h full years);
# cost ~350 GPU-h (1 node-hour = 4 GPU-h). Expected end: Sunday 2026-12-07 if dev-g has no long queues.
# v1 2026-12-03
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256; C=$R/env/containers
TEB=$D/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
DV3=$D/2018-2022_tebfix_y_driftfree_v3/walps256_y_dfv3_2018-2022-tebfix.sqsh
UAI=$D/2018-2022_tebfix_x_urbaug/walps256_x_urbaug_2018-2022-tebfix.sqsh
TI=dif_imf_dfv3_scratch_x_parent;  NI=dif_imf_driftfree_v3_scratch
TP=dif_pmf_urbaug_scratch;         NP=dif_pmf_urbaug_scratch;        NPP=dif_pmf_urbaug_scratch_on_parent
SI=dif_imf_dfv3_sqrtpr_x_parent;   NSI=dif_imf_driftfree_v3_sqrtpr
SP=dif_pmf_urbaug_sqrtpr;          NSP=dif_pmf_urbaug_sqrtpr;        NSPP=dif_pmf_urbaug_sqrtpr_on_parent
SM=dif_imf_dfv3_sqrtpr_smoke_x_parent
STOP=$RD/logs/run_dry_and_sqrt.stop; rm -f $STOP
BLK=2022-07-23T00:2022-08-05T23
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 20"
AR6="--steps 20 --churn 0 --noise ar1 --tau 6"
YB=(2022-01-01T00:2022-04-30T23 2022-05-01T00:2022-08-31T23 2022-09-01T00:2022-12-31T22)
XPAR=eurocities-x-parent-walps256-2018-2022-tebfix.zarr; XPERF=eurocities-x-perfect-walps256-2018-2022-tebfix.zarr
cd $RD
log() { echo "[run_dry_and_sqrt $(date '+%F %T %Z')] $*"; }
stopped() { [ -f $STOP ]; }
submit_wait() {   # submit_wait <sbatch args...> (env exported); retries refused submissions every 60 s; waits; true if COMPLETED
  local J="" t=0
  until J=$(sbatch --parsable "$@" 2>/tmp/run_das_err_$$_$BASHPID); do t=$((t+1)); [ $t -gt 2880 ] && { log "submission refused 48 h: $(cat /tmp/run_das_err_$$_$BASHPID)"; return 1; }; stopped && return 1; sleep 60; done
  J=${J%%;*}; log "submitted $J ($*)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  local st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' '); log "job $J ended: $st"; [ "$st" = COMPLETED ]
}
links() {   # links <tag> <name>: eval/<name> real folder, eval/baseline_6b/<tag> symlink (layout of 2026-12-02)
  mkdir -p eval/$2; [ -e eval/baseline_6b/$1 ] || ln -s ../$2 eval/baseline_6b/$1
  [ -e eval/baseline_6b/coherent_summary_$1.json ] || ln -s ../summary/coherent_summary_$1.json eval/baseline_6b/coherent_summary_$1.json
}
preflight() {   # preflight <cfg> <extra binds>
  ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$TEB:/walps256_sqsh:image-src=/$2 \
    PYTHONPATH=$RD/pyshims bash $C/run.sh python scripts/00_preflight.py $1 > logs/preflight_${1}_login.txt 2>&1
  grep -q "RESULT PASS" logs/preflight_${1}_login.txt
}
average() {   # average <tag> -> prints ONLY the averaged checkpoint path on stdout (messages to stderr = the log)
  local CD=$(ls -d $RD/output/$1/checkpoint/*/ | head -1); local IN=$(ls ${CD}inference-anemoi-by_epoch-epoch_01[6-9]-step_*.ckpt 2>/dev/null)
  [ -e ${CD}inference-avg-epoch_016-019.ckpt ] && { echo ${CD}inference-avg-epoch_016-019.ckpt; return 0; }
  [ $(echo "$IN" | grep -c ckpt) = 4 ] || { log "$1: expected 4 epoch checkpoints 17-20, found: $IN" >&2; return 1; }
  PYTHONPATH=$RD/pyshims bash $C/run.sh python scripts/34_average_checkpoints.py ${CD}inference-avg-epoch_016-019.ckpt $IN > logs/average_$1.log 2>&1 \
    || { log "$1: averaging FAILED (logs/average_$1.log)" >&2; return 1; }
  echo ${CD}inference-avg-epoch_016-019.ckpt
}
last_ckpt() { ls $RD/output/$1/checkpoint/*/inference-anemoi-by_epoch-epoch_019-step_087600.ckpt 2>/dev/null | head -1; }
chain() {   # chain <cfg> <extra image spec>: training chain on dev-g; true if epoch 20 exists afterwards (one automatic retry)
  local k
  for k in 1 2; do
    [ -n "$(last_ckpt $1)" ] && return 0
    stopped && return 1
    log "$1: chain start (attempt $k)"
    DATA_SQSH=$TEB EXTRA_SQSH=$2 SBATCH_EXTRA="" bash slurm/submit_chain.sh $1 >> logs/chain_$1.log 2>&1
    log "$1: chain ended: $(tail -1 logs/chain_$1.log)"
  done
  [ -n "$(last_ckpt $1)" ]
}
cpu_post() {   # cpu_post <name> "<eval sbatch options>" "<EVAL_RUNS>" "<saturation sets or ''>" "<23 tag> <23 sets or ''>" "<25 args or ''>"  (background)
  (
    flock 9
    log "cpu_post $1: start"
    export DATA_SQSH=$TEB EXTRA_SQSH="" EVAL_RUNS="$3"
    submit_wait $2 slurm/eval_6b.sbatch || log "cpu_post $1: scoring failed"
    [ -n "$4" ] && { submit_wait slurm/check_saturation.sbatch "$4" || log "cpu_post $1: saturation check failed"; }
    [ -n "$5" ] && { ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/23_coherent_summary_6c.py $5 > logs/cpu_post_23_$1.log 2>&1 || log "cpu_post $1: script 23 failed"; }
    [ -n "$6" ] && { ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py $6 > logs/cpu_post_25_$1.log 2>&1 || log "cpu_post $1: script 25 failed"; }
    log "cpu_post $1: done"
  ) 9>$RD/logs/.cpu_post.lock &
}
sample() {   # sample <tag> <time> <SAMPLE_RUNS>
  export DATA_SQSH=$TEB EXTRA_SQSH="" CHECK=0 SAMPLE_RUNS="$3"
  submit_wait -p dev-g --time=$2 slurm/sample_6b.sbatch $1
}
year() {   # year <sample tag> <ckpt> <is_imf 0|1> [x-zarr option] [input zarr for script 25]: 3 GPU jobs; each part scored in the background
  local tag=$1 ck=$2 imf=$3 xo=${4:-} ux=${5:-$XPAR} i EV
  for i in 1 2 3; do
    stopped && return 1
    sample $tag 02:15:00 "y2022_p$i --ckpt $ck --zarr-suffix=-tebfix $xo --blocks ${YB[$((i-1))]} --members 4 $AR6" || { log "$tag: year part $i sampling failed"; continue; }
    EV="$tag y2022_p$i year_tf_p$i --zarr-suffix=-tebfix $xo"
    [ $imf = 1 ] && EV="$EV;$tag y2022_p$i year_tf_df_p$i --zarr-suffix=-tebfix --target df"
    cpu_post year_${tag}_p$i "-p small --time=02:00:00" "$EV" "" "$tag year_tf_p$i" "$tag/y2022_p$i=$ux"
  done
}
post_imf() {   # post_imf <tag>: default sets + full year
  local t=$1 CA CL; CA=$(average $t); CL=$(last_ckpt $t)
  [ -n "$CA" ] && [ -n "$CL" ] || { log "$t: no checkpoints -> no post-processing"; return 1; }
  log "$t post: average $CA, last $CL"
  if sample $t 01:00:00 "jja20_ar6 --ckpt $CA --zarr-suffix=-tebfix --blocks $BLK --members 5 $AR6;even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN;even20_last --ckpt $CL --zarr-suffix=-tebfix $EVEN"; then
    cpu_post default_$t "" "$t jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix;$t jja20_ar6 jja20_ar6_tf_df --zarr-suffix=-tebfix --target df;$t even20 even_tf --zarr-suffix=-tebfix;$t even20 even_tf_df --zarr-suffix=-tebfix --target df;$t even20_last even_tf_last --zarr-suffix=-tebfix;$t even20_last even_tf_df_last --zarr-suffix=-tebfix --target df" \
      "$t/jja20_ar6 $t/even20" "$t jja20_ar6_tf" "$t/jja20_ar6=$XPAR"
  else log "$t: default sampling failed"; fi
  year $t $CA 1
}
post_pmf() {   # post_pmf <tag>: default sets on EUR-12 (<tag>_on_x_parent) and own input + full year on EUR-12
  local t=$1 tp=${1}_on_x_parent CA CL; CA=$(average $t); CL=$(last_ckpt $t)
  [ -n "$CA" ] && [ -n "$CL" ] || { log "$t: no checkpoints -> no post-processing"; return 1; }
  log "$t post: average $CA, last $CL"
  if sample $tp 01:00:00 "jja20_ar6 --ckpt $CA --zarr-suffix=-tebfix --blocks $BLK --members 5 $AR6;even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN"; then
    cpu_post default_$tp "" "$tp jja20_ar6 jja20_ar6_tf --zarr-suffix=-tebfix;$tp even20 even_tf --zarr-suffix=-tebfix" "$tp/jja20_ar6 $tp/even20" "$tp jja20_ar6_tf" "$tp/jja20_ar6=$XPAR"
  else log "$tp: default sampling failed"; fi
  if sample $t 01:00:00 "even20 --ckpt $CA --zarr-suffix=-tebfix $EVEN;even20_last --ckpt $CL --zarr-suffix=-tebfix $EVEN"; then
    cpu_post default_$t "" "$t even20 even_tf --zarr-suffix=-tebfix;$t even20_last even_tf_last --zarr-suffix=-tebfix" "" "" ""
  else log "$t: own-input sampling failed"; fi
  year $tp $CA 0
}

log "start (pid $$, host $(hostname))"
for I in $TEB $DV3 $UAI; do (cd $(dirname $I) && md5sum -c --quiet $(basename $I).md5) || { log "md5 FAILED: $I -> stop"; exit 1; }; done
links $TI $NI; links $TP $NP; links ${TP}_on_x_parent $NPP; links $SI $NSI; links $SP $NSP; links ${SP}_on_x_parent $NSPP; links $SM sqrt_smoke
for c in $SM:$DV3:/dfv3_sqsh $SI:$DV3:/dfv3_sqsh $SP:$UAI:/urbaug_sqsh; do
  cfg=${c%%:*}; spec=${c#*:}
  export DATA_SQSH=$TEB EXTRA_SQSH=$spec
  preflight $cfg ",${spec}:image-src=/" || { log "PRE-FLIGHT FAILED $cfg (logs/preflight_${cfg}_login.txt) -> sqrt runs disabled"; SQRT_PRE=0; }
done
SQRT_PRE=${SQRT_PRE:-1}; log "pre-flight of the sqrt configs: $([ $SQRT_PRE = 1 ] && echo PASS || echo FAIL)"

# G1
log "G1: waiting for the imf dry chain (logs/run_dry_training.log)"
until grep -q "imf chain ended" logs/run_dry_training.log; do stopped && exit 0; sleep 120; done
chain $TI "$DV3:/dfv3_sqsh" || log "G1: $TI has no epoch-20 checkpoint"
# G2
SQRT_OK=0
if [ $SQRT_PRE = 1 ] && ! stopped; then
  export DATA_SQSH=$TEB EXTRA_SQSH=$DV3:/dfv3_sqsh
  if submit_wait -J c6b_$SM -p dev-g --time=01:15:00 slurm/train_6b.sbatch $SM 4380; then
    CK=$(ls $RD/output/$SM/checkpoint/*/inference-anemoi-by_epoch-epoch_000-step_004380.ckpt 2>/dev/null | head -1)
    if [ -n "$CK" ] && sample $SM 00:30:00 "smoke48 --ckpt $CK --zarr-suffix=-tebfix --days 2022-07-25,2022-08-02 --members 2 $AR6"; then
      ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/37_check_sqrt_smoke.py $SM smoke48 dif_imf_driftfree_v3_x_parent jja20_ar6 > logs/sqrt_smoke_check.log 2>&1 && SQRT_OK=1
    fi
  fi
fi
log "G2: sqrt smoke $([ $SQRT_OK = 1 ] && echo PASS || echo 'FAIL -> the two sqrt trainings are skipped') (logs/sqrt_smoke_check.log, eval/sqrt_smoke_check.json)"
# G3..G9
stopped || chain $TP "$UAI:/urbaug_sqsh" || log "G3: $TP has no epoch-20 checkpoint"
stopped || post_imf $TI
[ $SQRT_OK = 1 ] && ! stopped && { chain $SI "$DV3:/dfv3_sqsh" || log "G5: $SI has no epoch-20 checkpoint"; }
stopped || post_pmf $TP
[ $SQRT_OK = 1 ] && ! stopped && { chain $SP "$UAI:/urbaug_sqsh" || log "G7: $SP has no epoch-20 checkpoint"; }
[ $SQRT_OK = 1 ] && ! stopped && post_imf $SI
[ $SQRT_OK = 1 ] && ! stopped && post_pmf $SP
# G10
for t in $TP $SP; do
  stopped && break; [ $t = $SP ] && [ $SQRT_OK = 0 ] && continue
  CA=$(average $t) && [ -n "$CA" ] && year $t $CA 0 "" $XPERF
done
log "GPU sequence done; waiting for background CPU post-processing"
wait
log "ALL DONE -> eval/{$NI,$NPP,$NP,$NSI,$NSPP,$NSP}/ ; eval/summary/{coherent_summary_*, uhi_cities_6c.json, member_saturation.json}; samples in inference/<tag>/"
