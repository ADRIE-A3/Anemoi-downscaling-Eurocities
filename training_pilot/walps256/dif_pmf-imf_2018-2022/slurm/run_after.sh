#!/bin/bash
# =====================================================================================
# run_after.sh -- start one training chain only after another chain has finished successfully (runs one after the other)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_after.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_after.sh diff6b_x_perfect diff6b_x_parent > logs/run_after_diff6b_x_parent.log 2>&1 < /dev/null &)
# WHAT IT DOES: every 5 min it looks at logs/chain_<first>.log.
#   - last line contains "DONE:"  -> starts  slurm/submit_chain.sh <second>  (log logs/chain_<second>.log) and exits
#   - the first chain stopped without DONE (its pid file is gone and the last line is not DONE) -> does NOT start the
#     second run, writes why, exits (then fix the first run; restart this helper or start the second chain by hand)
# Why: the user wants x_perfect fully trained before x_parent starts (2026-11-27). dev-g allows 1 submitted job per user,
#   so running both chains at once would make them alternate job by job.
# STOP: touch logs/run_after_<second>.stop
# =====================================================================================
set -uo pipefail
FIRST=${1:?usage: run_after.sh <first cfg> <second cfg>}; SECOND=${2:?usage: run_after.sh <first cfg> <second cfg>}
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
L1=$RD/logs/chain_$FIRST.log; P1=$RD/logs/chain_$FIRST.pid; STOPF=$RD/logs/run_after_$SECOND.stop
log() { echo "[run_after $SECOND $(date '+%F %T') $(hostname)] $*"; }
log "waiting for chain $FIRST to finish (log $L1)"
rm -f $STOPF
while true; do
  [ -f $STOPF ] && { log "stop file found -> exit without starting $SECOND"; exit 0; }
  LAST=$(tail -1 $L1 2>/dev/null)
  if [[ "$LAST" == *"DONE:"* ]]; then
    log "chain $FIRST finished: $LAST"
    cd $RD && (setsid nohup bash slurm/submit_chain.sh $SECOND > logs/chain_$SECOND.log 2>&1 < /dev/null &)
    sleep 5; log "started chain $SECOND (log logs/chain_$SECOND.log)"; exit 0
  fi
  if [ ! -f $P1 ]; then
    sleep 30; LAST=$(tail -1 $L1 2>/dev/null)
    [[ "$LAST" == *"DONE:"* ]] && continue
    log "chain $FIRST is no longer running and did not finish: '$LAST' -> NOT starting $SECOND"; exit 1
  fi
  sleep 300
done
