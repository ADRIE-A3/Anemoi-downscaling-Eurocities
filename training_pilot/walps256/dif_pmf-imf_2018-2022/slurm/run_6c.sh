#!/bin/bash
# =====================================================================================
# run_6c.sh -- unattended driver for the 6c fine-tunes (report_6b_baseline.md section 10.2, fixes 2 and 3) and their scoring
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_6c.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_6c.sh > logs/run_6c.log 2>&1 < /dev/null &)        STOP: touch logs/run_6c.stop
# THREE PIPELINES, run in parallel (each logs to logs/run_6c_<name>.log):
#   pmf_tebfix  (CONTROL) waits for the chain diff6c_pmf_tebfix started by hand (logs/chain_diff6c_pmf_tebfix.log ends), then post
#   imf_df      waits for datasets/walps256/2018-2022_tebfix_y_driftfree/walps256_y_df_2018-2022-tebfix.sqsh.md5 (slurm/make_ydf_zarr.sbatch), pre-flight,
#               chain diff6c_imf_df_x_parent on small-g (SBATCH_EXTRA "-p small-g --time=03:30:00"), then post
#   pmf_cityfree waits for datasets/walps256/2018-2022_tebfix_x_cityfree/walps256_x_cityfree_2018-2022-tebfix.sqsh.md5 (copied from Tier-1 pmf_cityfree
#               04_transfer_to_lumi.sh), checks its md5, pre-flight, chain diff6c_pmf_cityfree on dev-g, then post
#   All training uses DATA_SQSH = the TEB-fixed image (user decision); extra images via EXTRA_SQSH (train_6b.sbatch v3).
# POST (per model; last epoch = epoch 4 checkpoint, no epoch selection for these short fine-tunes):
#   sampling (sample_6b.sbatch, dev-g, CHECK=0), independent noise as the 6b baseline, 20 Heun steps:
#     jja20  = 2022-07-23T00..08-05T23 (336 h, 5 members)     even20 = even months, days 1,4,..., 00/06/12/18 UTC (252 h, 4 members)
#     pmf models: on EUR-12 input (tag <run>_on_x_parent, the headline) AND on their own input (tag <run>, diagnostic; user rule)
#     imf model : on EUR-12 input (its own input)
#   scoring (eval_6b.sbatch, debug CPU): 14_evaluate_6b.py --zarr-suffix=-tebfix (target = TEB-fixed EUROCITIES), raw and
#     --target df, sets jja20_tf, jja20_tf_df, even_tf, even_tf_df.
# BASELINES re-scored against the TEB-fixed target (same samples): diff6b_x_parent and diff6b_xperf_on_x_parent jja20/even.
# v2 2026-12-01: wait_chain reads the chain log instead of the pid (login nodes differ; v1 wrongly saw the control chain as ended);
#   '--zarr-suffix=-tebfix' with '=' (argparse reads a separate '-tebfix' as an option; v1 eval jobs 24190077/24190225 failed).
#   v3 2026-12-02: env IMF_SBATCH_EXTRA (default "-p small-g --time=03:30:00"; empty = dev-g) for the imf chain; the small-g job waited 8 h
#   and was moved to dev-g (user request): PIPES=imf IMF_SBATCH_EXTRA="" bash slurm/run_6c.sh, log logs/run_6c_v3_imf.log.
#   v4 2026-12-02: pipeline 'urbaug' (diff6c_pmf_urbaug: urban-augmented pmf input, scripts/26_make_urbaug_x_zarr.py; post adds the
#   15-city UHI table of scripts/25_uhi_cities_6c.py). Start: PIPES=urbaug bash slurm/run_6c.sh > logs/run_6c_v4_urbaug.log
#   env PIPES (default "baselines control imf cityfree") selects pipelines.
# Cost: training ~9.7 GPU-h per run (3 runs); sampling ~(336x5 + 252x4) member-h x 3.7 s = ~1.4 GPU-h per tag (5 tags).
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256; C=$R/containers
TEB=$D/walps256_zarr_2018-2022-tebfix.sqsh; DFY=$D/walps256_y_df_2018-2022-tebfix.sqsh; CFI=$D/walps256_x_cityfree_2018-2022-tebfix.sqsh
UAI=$D/walps256_x_urbaug_2018-2022-tebfix.sqsh
CFZ=../cityfree_sqsh/eurocities-x-perfect-cityfree-walps256-2018-2022-tebfix.zarr
STOP=$RD/logs/run_6c.stop; rm -f $STOP
BLK=2022-07-23T00:2022-08-05T23
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 20"
cd $RD
log() { echo "[run_6c $1 $(date '+%F %T')] ${*:2}"; }
stopped() { [ -f $STOP ]; }
submit_wait() {   # submit_wait <name> <sbatch args...>  (env already exported); retries refused submissions every 60 s; waits
  local n=$1; shift; local J="" t=0
  until J=$(sbatch --parsable "$@" 2>/tmp/run6c_err_$$); do t=$((t+1)); [ $t -gt 1440 ] && { log $n "submission refused 24 h: $(cat /tmp/run6c_err_$$)"; return 1; }; stopped && return 1; sleep 60; done
  J=${J%%;*}; log $n "submitted $J ($*)"
  while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 60; done
  local st=$(sacct -j $J -X -n -o State | head -1 | tr -d ' '); log $n "job $J ended: $st"; [ "$st" = COMPLETED ]
}
wait_chain() {    # wait until the chain log of cfg shows a terminal line (v2: by log, because the chain may run on another login node)
  local cfg=$1
  until tail -n 1 logs/chain_$cfg.log 2>/dev/null | grep -qE 'DONE: step|-> stop|stop file found'; do stopped && return 1; sleep 120; done
  log $cfg "chain ended: $(tail -n 1 logs/chain_$cfg.log)"
}
preflight() {     # preflight <cfg> <extra binds for the container> ; env DATA_SQSH/EXTRA_SQSH exported
  local cfg=$1 xb=$2
  ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$TEB:/walps256_sqsh:image-src=/$xb \
  PYTHONPATH=$RD/pyshims bash $C/run.sh python scripts/00_preflight.py $cfg > logs/preflight_${cfg}_login.txt 2>&1
  grep -q "RESULT PASS" logs/preflight_${cfg}_login.txt
}
ckpt4() { ls $RD/output/$1/checkpoint/*/inference-anemoi-by_epoch-epoch_003-step_017520.ckpt 2>/dev/null | head -1; }
post() {          # post <run_tag> <pmf|imf> <extra image spec or ''> <own-input --x-zarr option or ''>
  local tag=$1 kind=$2 xs=$3 xo=$4; local CK=$(ckpt4 $tag)
  [ -n "$CK" ] || { log $tag "no epoch-4 checkpoint -> no post-processing"; return 1; }
  log $tag "post: checkpoint $CK"
  local base="--ckpt $CK --zarr-suffix=-tebfix"
  local ST=$tag; [ $kind = pmf ] && ST=${tag}_on_x_parent
  export DATA_SQSH=$TEB EXTRA_SQSH=$xs CHECK=0
  export SAMPLE_RUNS="jja20 $base --blocks $BLK --members 5 --steps 20;even20 $base $EVEN"
  submit_wait $tag --time=01:30:00 slurm/sample_6b.sbatch $ST || return 1
  local EV="$ST jja20 jja20_tf --zarr-suffix=-tebfix;$ST jja20 jja20_tf_df --zarr-suffix=-tebfix --target df;$ST even20 even_tf --zarr-suffix=-tebfix;$ST even20 even_tf_df --zarr-suffix=-tebfix --target df"
  if [ $kind = pmf ]; then       # own input = the diagnostic (user rule: always show both)
    export SAMPLE_RUNS="jja20 $base $xo --blocks $BLK --members 5 --steps 20;even20 $base $xo $EVEN"
    submit_wait $tag --time=01:30:00 slurm/sample_6b.sbatch $tag || return 1
    EV="$EV;$tag jja20 jja20_tf --zarr-suffix=-tebfix $xo;$tag even20 even_tf --zarr-suffix=-tebfix $xo"
  fi
  export EVAL_RUNS="$EV"
  submit_wait $tag slurm/eval_6b.sbatch || return 1
  log $tag "post DONE -> eval/baseline_6b/$ST/ (and $tag/)"
}
pipe_control() {
  log control "waiting for chain diff6c_pmf_tebfix"; wait_chain diff6c_pmf_tebfix || return
  post diff6c_pmf_tebfix pmf "" ""
}
pipe_imf() {
  log imf "waiting for $DFY.md5"; until [ -s $DFY.md5 ]; do stopped && return; sleep 300; done
  export DATA_SQSH=$TEB EXTRA_SQSH=$DFY:/dfy_sqsh
  preflight diff6c_imf_df_x_parent ",$DFY:/dfy_sqsh:image-src=/" || { log imf "PRE-FLIGHT FAILED (logs/preflight_diff6c_imf_df_x_parent_login.txt)"; return; }
  log imf "pre-flight PASS -> chain (SBATCH_EXTRA=${IMF_SBATCH_EXTRA--p small-g --time=03:30:00})"
  SBATCH_EXTRA="${IMF_SBATCH_EXTRA--p small-g --time=03:30:00}" bash slurm/submit_chain.sh diff6c_imf_df_x_parent 17520 > logs/chain_diff6c_imf_df_x_parent.log 2>&1
  log imf "chain ended: $(tail -1 logs/chain_diff6c_imf_df_x_parent.log)"
  post diff6c_imf_df_x_parent imf "$DFY:/dfy_sqsh" ""
}
pipe_cityfree() {
  log cityfree "waiting for $CFI.md5"; until [ -s $CFI.md5 ]; do stopped && return; sleep 300; done
  (cd $D && md5sum -c $(basename $CFI).md5) || { log cityfree "md5 of the copied image FAILED"; return; }
  export DATA_SQSH=$TEB EXTRA_SQSH=$CFI:/cityfree_sqsh
  preflight diff6c_pmf_cityfree ",$CFI:/cityfree_sqsh:image-src=/" || { log cityfree "PRE-FLIGHT FAILED (logs/preflight_diff6c_pmf_cityfree_login.txt)"; return; }
  log cityfree "pre-flight PASS -> chain on dev-g"
  bash slurm/submit_chain.sh diff6c_pmf_cityfree 17520 > logs/chain_diff6c_pmf_cityfree.log 2>&1
  log cityfree "chain ended: $(tail -1 logs/chain_diff6c_pmf_cityfree.log)"
  post diff6c_pmf_cityfree pmf "$CFI:/cityfree_sqsh" "--x-zarr $CFZ"
}
pipe_urbaug() {
  log urbaug "waiting for $UAI.md5"; until [ -s $UAI.md5 ]; do stopped && return; sleep 300; done
  (cd $D && md5sum -c $(basename $UAI).md5) || { log urbaug "md5 of the image FAILED"; return; }
  export DATA_SQSH=$TEB EXTRA_SQSH=$UAI:/urbaug_sqsh
  preflight diff6c_pmf_urbaug ",$UAI:/urbaug_sqsh:image-src=/" || { log urbaug "PRE-FLIGHT FAILED (logs/preflight_diff6c_pmf_urbaug_login.txt)"; return; }
  log urbaug "pre-flight PASS -> chain on dev-g"
  bash slurm/submit_chain.sh diff6c_pmf_urbaug 17520 > logs/chain_diff6c_pmf_urbaug.log 2>&1
  log urbaug "chain ended: $(tail -1 logs/chain_diff6c_pmf_urbaug.log)"
  post diff6c_pmf_urbaug pmf "$UAI:/urbaug_sqsh" "" || return
  ANEMOI_EXTRA_BINDS=$TEB:/walps256_sqsh:image-src=/ bash $C/run.sh python scripts/25_uhi_cities_6c.py \
    diff6c_pmf_urbaug_on_x_parent/jja20=eurocities-x-parent-walps256-2018-2022-tebfix.zarr \
    diff6c_pmf_urbaug/jja20=eurocities-x-perfect-walps256-2018-2022-tebfix.zarr 2>&1 | grep -v '^ic|' > logs/25_uhi_cities_urbaug.log
  log urbaug "15-city UHI table -> logs/25_uhi_cities_urbaug.log, eval/baseline_6b/uhi_cities_6c.json"
}
pipe_baselines() {
  export DATA_SQSH=$TEB EXTRA_SQSH="" EVAL_RUNS="diff6b_xperf_on_x_parent jja20 jja20_tf --zarr-suffix=-tebfix;diff6b_xperf_on_x_parent jja20 jja20_tf_df --zarr-suffix=-tebfix --target df;diff6b_x_parent jja20 jja20_tf --zarr-suffix=-tebfix;diff6b_x_parent jja20 jja20_tf_df --zarr-suffix=-tebfix --target df"
  submit_wait baselines slurm/eval_6b.sbatch
  export EVAL_RUNS="diff6b_xperf_on_x_parent fin_ep20 even_tf --zarr-suffix=-tebfix;diff6b_xperf_on_x_parent fin_ep20 even_tf_df --zarr-suffix=-tebfix --target df;diff6b_x_parent fin_ep20 even_tf --zarr-suffix=-tebfix;diff6b_x_parent fin_ep20 even_tf_df --zarr-suffix=-tebfix --target df"
  submit_wait baselines slurm/eval_6b.sbatch
}
log main "start (pid $$)"
PIPES=${PIPES:-baselines control imf cityfree}
for p in $PIPES; do
  case $p in
    baselines) pipe_baselines > logs/run_6c_baselines.log 2>&1 & ;;
    control) pipe_control > logs/run_6c_control.log 2>&1 & ;;
    imf) pipe_imf > logs/run_6c_imf.log 2>&1 & ;;
    cityfree) pipe_cityfree > logs/run_6c_cityfree.log 2>&1 & ;;
    urbaug) pipe_urbaug > logs/run_6c_urbaug.log 2>&1 & ;;
  esac
done
wait
log main "ALL DONE"
