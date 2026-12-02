#!/bin/bash
# =====================================================================================
# post_6a.sh -- after both 6a trainings: predict 2022 and evaluate, for x_perfect and x_parent, without supervision
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/post_6a.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
#   (setsid nohup bash slurm/post_6a.sh > logs/post_6a.log 2>&1 < /dev/null &)
# WHAT IT DOES (in this order, each step waits for the previous one):
#   0. waits until logs/chain_det6a_x_parent.log ends with "DONE:" (checks every 5 min; stops if that chain died)
#   1. sbatch slurm/predict_6a.sbatch det6a_x_perfect   (dev-g, 1 node; inference/det6a_x_perfect/inference-last/)
#   2. sbatch slurm/predict_6a.sbatch det6a_x_parent    (dev-g; one at a time: dev-g allows 1 submitted job per user)
#   3. sbatch slurm/eval_6a.sbatch det6a_x_perfect and det6a_x_parent (CPU debug; eval/<tag>/inference-last/)
#   4. scripts/06_plot_metrics.py for both tags and scripts/08_compare_6a.py -> eval/eval_6a_summary.md
#   Refused submissions are retried every 60 s (max 24 h). Any job ending in a state other than COMPLETED stops the
#   script with a message (nothing later is started). Uses the end-of-training checkpoint (inference-last.ckpt);
#   a best-epoch evaluation, if 08_compare_6a.py reports overfitting, is a separate manual step.
# WATCH: tail -f logs/post_6a.log        STOP: touch logs/post_6a.stop (then scancel a running job if needed)
# Cost: 2 x ~1-2 GPU-h (predict) + 2 x ~16 CPU core-h (eval).
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
STOPF=$RD/logs/post_6a.stop; rm -f $STOPF
log() { echo "[post_6a $(date '+%F %T') $(hostname)] $*"; }
stopcheck() { [ -f $STOPF ] && { log "stop file found -> exit"; exit 0; }; }
submit_wait() {   # $1 = label, rest = sbatch arguments
  local lab=$1; shift; local jid="" out
  for ((i = 1; i <= 1440; i++)); do
    stopcheck
    out=$(cd $RD && sbatch --parsable "$@" 2>&1)
    if [[ "$out" =~ ^[0-9]+ ]]; then jid=${out%%;*}; break; fi
    { [ $i -eq 1 ] || [ $((i % 30)) -eq 0 ]; } && log "$lab: submission refused (try $i): $out"
    sleep 60
  done
  [ -n "$jid" ] || { log "$lab: could not submit in 24 h -> stop"; exit 1; }
  log "$lab: job $jid submitted"
  local st
  while true; do
    st=$(sacct -j $jid -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    case "$st" in PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|"") sleep 60 ;; *) break ;; esac
  done
  local er=$(sacct -j $jid -X -n -o ElapsedRaw | head -1 | tr -d ' ')
  log "$lab: job $jid ended $st after $(sacct -j $jid -X -n -o Elapsed | head -1 | tr -d ' ') (${er:-0} s)"
  [ "$st" = COMPLETED ] || { log "$lab: not COMPLETED -> stop; see the job log in logs/"; exit 1; }
}
log "waiting for chain det6a_x_parent to finish"
while true; do
  stopcheck
  LAST=$(tail -1 $RD/logs/chain_det6a_x_parent.log 2>/dev/null)
  [[ "$LAST" == *"DONE:"* ]] && { log "x_parent training finished: $LAST"; break; }
  if [ ! -f $RD/logs/chain_det6a_x_parent.pid ]; then
    sleep 30; LAST=$(tail -1 $RD/logs/chain_det6a_x_parent.log 2>/dev/null)
    [[ "$LAST" == *"DONE:"* ]] || { log "chain det6a_x_parent stopped without DONE ('$LAST') -> stop"; exit 1; }
    continue
  fi
  sleep 300
done
submit_wait "predict x_perfect" -J p6a_x_perfect slurm/predict_6a.sbatch det6a_x_perfect
submit_wait "predict x_parent"  -J p6a_x_parent  slurm/predict_6a.sbatch det6a_x_parent
submit_wait "eval x_perfect"    -J e6a_x_perfect slurm/eval_6a.sbatch det6a_x_perfect
submit_wait "eval x_parent"     -J e6a_x_parent  slurm/eval_6a.sbatch det6a_x_parent
for t in det6a_x_perfect det6a_x_parent; do
  bash $C/run.sh python $RD/scripts/06_plot_metrics.py $t > $RD/logs/post_6a_plot_$t.log 2>&1 || log "06_plot_metrics $t failed (see logs/post_6a_plot_$t.log)"
done
bash $C/run.sh python $RD/scripts/08_compare_6a.py > $RD/logs/post_6a_compare.log 2>&1 && log "summary written: eval/eval_6a_summary.md" || log "08_compare_6a failed (see logs/post_6a_compare.log)"
log "ALL DONE"
