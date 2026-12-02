#!/bin/bash
# =====================================================================================
# run_hybrid_6b.sh -- run 6b-3 unattended: hybrid fine-tune (1 dev-g job), then epoch scoring + even-month final score
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_hybrid_6b.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_hybrid_6b.sh > logs/run_hybrid_6b.log 2>&1 < /dev/null &)
# WHAT IT DOES
#   1. starts slurm/submit_chain.sh diff6b_hybrid_x_parent 17520 (ONE job of 4 epochs, ~2 h 25 min, ~9.7 GPU-h; a warm-started
#      run must not be resumed, D6b-11) -> logs/chain_diff6b_hybrid_x_parent.log
#   2. runs slurm/run_select_6b.sh with WAIT_CHAIN=diff6b_hybrid_x_parent TAGS=diff6b_hybrid_x_parent EPOCH_GROUPS="1 2 3 4":
#      samples epochs 1-4 on the selection set (odd months, 256 h, 4 members), chooses the epoch (D6b-10), samples the chosen
#      and last epoch on the even months (252 h) and scores them with the 6a x_parent twin on the same hours
#      -> eval/diff6b_hybrid_x_parent/{select_summary.md, select_vs_epoch.png, even_check.md, even_maps_fin_epNN.png}
#      Compare with eval/diff6b_x_parent/even_check.md (6b-2, same hours).
#   Cost ~9.7 GPU-h training + ~6 GPU-h sampling. Log of step 2: logs/run_select_hybrid.log
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
cd $RD
log() { echo "[run_hybrid_6b $(date '+%F %T') $(hostname)] $*"; }
log "start: training chain diff6b_hybrid_x_parent (target 17520)"
(setsid nohup bash slurm/submit_chain.sh diff6b_hybrid_x_parent 17520 > logs/chain_diff6b_hybrid_x_parent.log 2>&1 < /dev/null &)
sleep 20
log "start: scoring driver (log logs/run_select_hybrid.log)"
WAIT_CHAIN=diff6b_hybrid_x_parent TAGS=diff6b_hybrid_x_parent EPOCH_GROUPS="1 2 3 4" STOP_FILE=logs/run_select_hybrid.stop \
  bash slurm/run_select_6b.sh > logs/run_select_hybrid.log 2>&1
log "scoring driver ended: $(tail -1 logs/run_select_hybrid.log)"
