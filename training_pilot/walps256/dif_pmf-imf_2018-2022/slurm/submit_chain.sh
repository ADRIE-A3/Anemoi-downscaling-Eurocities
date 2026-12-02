#!/bin/bash
# =====================================================================================
# submit_chain.sh -- run one step-6b training to the end as a chain of dev-g jobs (submit, retry, wait, resubmit)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/submit_chain.sh
# Copy of the 6a chain helper (period_2018-2022/slurm/submit_chain.sh v3). Changes: folder RD, job name c6b_<run_tag>,
#   launcher slurm/train_6b.sbatch. Logic unchanged.
#
# START (on a LUMI login node, detached, so it keeps running when your laptop or ssh session closes):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/submit_chain.sh diff6b_x_perfect > logs/chain_diff6b_x_perfect.log 2>&1 < /dev/null &)
#   Optional explicit targets (used by the smoke test):  ... submit_chain.sh diff6b_smoke 4380
#   Optional sbatch flags via env, e.g.  SBATCH_EXTRA="--time=00:30:00"  or  SBATCH_EXTRA="-p small-g --time=12:00:00"
#   EPOCHS_PER_JOB (env, default 4 = ~2 h 20 min per job) is passed on to train_6b.sbatch.
# WATCH:  tail -f logs/chain_<cfg>.log   (job logs: logs/train_6b_c6b_<run_tag>_<jobid>.out)
#               STOP after the current job:  touch logs/chain_<cfg>.stop
#         stop at once: touch the .stop file, then  scancel <jobid in logs/chain_<cfg>.log>
#
# WHAT IT DOES (loop)
#   1. reads the current global_step of the run with scripts/ckpt_info.py (in the container, ~20 s)
#   2. stops if the step has reached the end (training.lr.iterations, or the last explicit target), if the
#      .stop file exists, or if the previous job failed (any state except COMPLETED / TIMEOUT)
#   3. if a job of this run is already queued or running (job name c6b_<run_tag>), it ADOPTS that job instead of
#      submitting a second one (safe to restart a chain); otherwise it submits
#      sbatch -J c6b_<run_tag> $SBATCH_EXTRA slurm/train_6b.sbatch <cfg> [target]. A refused submission is retried every
#      60 s for up to MAX_SUBMIT_TRIES (default 1440 = 24 h). dev-g allows only ONE submitted job per user
#      (QoS dev_g: MaxSubmitPU=1, MaxJobsPU=1, MaxSubmitPA=2; sacctmgr, 2026-11-27), so two chains on dev-g ALTERNATE:
#      while one run's job is queued/running, the other chain waits in this retry loop.
#   4. waits for the job (sacct every 60 s) and logs its state, run time and GPU-h (ElapsedRaw x 8 GCDs / 2)
#   TIMEOUT counts as "continue" (the next job resumes from the 30-min time checkpoint), but 2 TIMEOUTs in a row stop
#   the chain, because then the per-job target is too large for the time limit.
# WHEN TO USE small-g INSTEAD: if dev-g stays full for hours (the log shows repeated refused submissions or long
#   PENDING), stop the chain and restart it with SBATCH_EXTRA="-p small-g --time=12:00:00" EPOCHS_PER_JOB=10.
#   small-g allows 3 days and 4 nodes, but its queue (~1,400 pending jobs on 2026-11-27) can delay the start by days.
# Only one chain per config can run (pid file logs/chain_<cfg>.pid).
# =====================================================================================
set -uo pipefail
CFG=${1:?usage: submit_chain.sh <cfg> [target1 target2 ...]}; shift
TARGETS=("$@")
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/env/containers
TAG=$(grep -E "^run_tag:" $RD/configs/$CFG.yaml | awk '{print $2}')
MAXT=${MAX_SUBMIT_TRIES:-1440}
PIDF=$RD/logs/chain_$CFG.pid; STOPF=$RD/logs/chain_$CFG.stop
log() { echo "[chain $CFG $(date '+%F %T') $(hostname)] $*"; }
if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then log "another chain is running (pid $(cat $PIDF)) -> exit"; exit 1; fi
echo $$ > $PIDF; rm -f $STOPF
trap 'rm -f $PIDF' EXIT
TOTAL=$(bash $C/run.sh python -c "
from hydra import compose, initialize_config_dir
with initialize_config_dir(config_dir='$RD/configs', version_base=None): c = compose(config_name='$CFG')
print(int(c.training.lr.iterations))" 2>/dev/null | tail -1)
[ ${#TARGETS[@]} -gt 0 ] && END=${TARGETS[-1]} || END=$TOTAL
log "start: run_tag $TAG, end step $END (lr.iterations $TOTAL), explicit targets: ${TARGETS[*]:-none}, SBATCH_EXTRA='${SBATCH_EXTRA:-}', EPOCHS_PER_JOB=${EPOCHS_PER_JOB:-4}"
K=0; NTO=0
while true; do
  STEP=$(bash $C/run.sh python $RD/scripts/ckpt_info.py $TAG --shell 2>/dev/null | tail -1 | awk '{print $2}')
  [[ "$STEP" =~ ^[0-9]+$ ]] || { log "could not read the checkpoint step ('$STEP') -> stop"; exit 1; }
  log "current global_step $STEP"
  [ "$STEP" -ge "$END" ] && { log "DONE: step $STEP >= $END"; exit 0; }
  [ -f $STOPF ] && { log "stop file found -> stop"; exit 0; }
  TGT=""
  if [ ${#TARGETS[@]} -gt 0 ]; then for t in "${TARGETS[@]}"; do [ "$t" -gt "$STEP" ] && { TGT=$t; break; }; done; fi
  JID=$(squeue --me -h -n "c6b_$TAG" -o %i 2>/dev/null | head -1)
  [ -n "$JID" ] && log "adopting job $JID of this run that is already queued/running (not submitting a second one)"
  for ((i = 1; i <= MAXT && ${#JID} == 0; i++)); do
    OUTP=$(cd $RD && sbatch --parsable -J "c6b_$TAG" ${SBATCH_EXTRA:-} slurm/train_6b.sbatch $CFG $TGT 2>&1)
    if [[ "$OUTP" =~ ^[0-9]+ ]]; then JID=${OUTP%%;*}; break; fi
    { [ $i -eq 1 ] || [ $((i % 10)) -eq 0 ]; } && log "submission refused (try $i/$MAXT): $OUTP"
    [ -f $STOPF ] && { log "stop file found while retrying -> stop"; exit 0; }
    sleep 60
  done
  [ -n "$JID" ] || { log "could not submit after $MAXT tries -> stop (consider small-g, see header)"; exit 1; }
  K=$((K + 1)); log "job $K: $JID (target ${TGT:-auto})"
  while true; do
    ST=$(sacct -j $JID -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    case "$ST" in PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|"") sleep 60 ;; *) break ;; esac
  done
  ER=$(sacct -j $JID -X -n -o ElapsedRaw | head -1 | tr -d ' ')
  log "job $JID ended: $ST, elapsed $(sacct -j $JID -X -n -o Elapsed | head -1 | tr -d ' '), GPU-h $(awk -v s=${ER:-0} 'BEGIN{printf "%.2f", s/3600*8/2}')"
  case "$ST" in
    COMPLETED) NTO=0 ;;
    TIMEOUT) NTO=$((NTO + 1)); [ $NTO -ge 2 ] && { log "2 TIMEOUTs in a row -> stop (lower EPOCHS_PER_JOB)"; exit 1; } ;;
    *) log "job state $ST -> stop; see logs/train_6b_*_$JID.out"; exit 1 ;;
  esac
done
