#!/bin/bash
# =====================================================================================
# run_baseline_blocks_6b.sh -- Part B of the 6b baseline analysis: sample the four 14-day blocks for 6b-1 and 6b-2, then evaluate
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_baseline_blocks_6b.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_baseline_blocks_6b.sh > logs/run_baseline_blocks_6b.log 2>&1 < /dev/null &)
# WHAT IT DOES (dev-g strictly one job after the other; the CPU evaluations run on 'small' in parallel)
#   0. waits until the hybrid scoring driver (logs/run_select_hybrid.log) has ended (ALL DONE or a stop line), checking every 5 min
#   1. for diff6b_x_perfect, then diff6b_x_parent (epoch-20 checkpoint, chosen by D6b-10):
#      one dev-g job (slurm/sample_6b.sbatch, --time 02:50:00) with two sample runs:
#        blk40  the 4 blocks of docs/blocks_6b.json (DJF 6-19 Jan, MAM 20 Mar-2 Apr, JJA 23 Jul-5 Aug, SON 9-22 Nov 2022),
#               every hour, 5 members, 40 Heun steps (1,344 h; ~1 h 45 min on 8 GCDs)
#        jja20  the JJA block again with 20 Heun steps (20 vs 40 steps test; ~15 min)
#      then submits (does not wait for) slurm/eval_6b.sbatch on CPU: EVAL_RUNS="<tag> blk40 blocks;<tag> jja20 jja20"
#   2. waits for both evaluation jobs and writes ALL DONE.
# Cost ~2 x 4.2 GPU-h (+ CPU). Rule for the blocks: scripts/15_choose_blocks_6b.py (D6b-12).
# STOP: touch logs/run_baseline_blocks_6b.stop
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
cd $RD
STOPF=logs/run_baseline_blocks_6b.stop; rm -f $STOPF
log() { echo "[run_baseline_blocks_6b $(date '+%F %T') $(hostname)] $*"; }
BLK=$(grep -o '"blocks_arg": "[^"]*"' docs/blocks_6b.json | cut -d'"' -f4)
JJA=$(echo $BLK | cut -d',' -f3)
[ -n "$BLK" ] && [ -n "$JJA" ] || { log "no blocks in docs/blocks_6b.json -> stop"; exit 1; }
log "blocks: $BLK  (JJA: $JJA)"
ckpt() { ls output/$1/checkpoint/*/inference-anemoi-by_epoch-epoch_$(printf %03d $(( $2 - 1 )))-step_*.ckpt 2>/dev/null | head -1; }
submit() {   # retry refused submissions (dev-g: 1 job per user); echoes the job id
  local i out
  for i in $(seq 1 1440); do
    [ -f $STOPF ] && { echo "STOPPED"; return; }
    out=$(sbatch --parsable "$@" 2>&1)
    if [[ "$out" =~ ^[0-9]+ ]]; then echo ${out%%;*}; return; fi
    { [ $i -eq 1 ] || [ $((i % 10)) -eq 0 ]; } && log "submission refused (try $i): $out" >&2
    sleep 60
  done
  log "could not submit -> stop" >&2; exit 1
}
waitjob() {  # $1 job id -> echoes the final state
  local st
  while true; do
    st=$(sacct -j $1 -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    case "$st" in PENDING|RUNNING|REQUEUED|"") sleep 60 ;; *) echo $st; return ;; esac
  done
}
log "waiting for the hybrid scoring driver to end (logs/run_select_hybrid.log)"
while true; do
  [ -f $STOPF ] && { log "stop file -> exit"; exit 0; }
  L=$(tail -1 logs/run_select_hybrid.log 2>/dev/null)
  if [[ "$L" == *"ALL DONE"* || "$L" == *"-> stop"* || "$L" == *"stop file"* ]]; then log "hybrid driver ended: $L"; break; fi
  sleep 300
done
EVJ=()
for TAG in diff6b_x_perfect diff6b_x_parent; do
  CK=$(ckpt $TAG 20); [ -n "$CK" ] || { log "$TAG: no epoch-20 checkpoint -> stop"; exit 1; }
  export SAMPLE_RUNS="blk40 --ckpt $CK --blocks $BLK --members 5 --steps 40;jja20 --ckpt $CK --blocks $JJA --members 5 --steps 20" CHECK=0
  J=$(submit --time=02:50:00 slurm/sample_6b.sbatch $TAG)
  [[ "$J" =~ ^[0-9]+$ ]] || { log "$TAG: no sampling job id ('$J') -> stop"; exit 1; }   # 'exit' in \$(...) only leaves the subshell
  log "$TAG: sampling job $J submitted"
  ST=$(waitjob $J); ER=$(sacct -j $J -X -n -o ElapsedRaw | head -1 | tr -d ' ')
  log "$TAG: sampling job $J ended $ST, GPU-h $(awk -v s=${ER:-0} 'BEGIN{printf "%.2f", s/3600*8/2}')"
  [ "$ST" = "COMPLETED" ] || { log "$TAG: sampling not COMPLETED -> stop (logs/sample_6b_$J.out)"; exit 1; }
  export EVAL_RUNS="$TAG blk40 blocks;$TAG jja20 jja20"
  E=$(submit slurm/eval_6b.sbatch)
  [[ "$E" =~ ^[0-9]+$ ]] || { log "$TAG: no evaluation job id ('$E') -> stop"; exit 1; }
  EVJ+=($E); log "$TAG: evaluation job $E submitted (CPU, small)"
done
for E in "${EVJ[@]}"; do ST=$(waitjob $E); log "evaluation job $E ended $ST"; done
log "ALL DONE -> eval/baseline_6b/<run>/{blocks,jja20}/"
