#!/bin/bash
# =====================================================================================
# run_select_6b.sh -- unattended epoch selection (D6b-10) for 6b-1 and 6b-2, started after the 6b-2 training has finished
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_select_6b.sh
# START (login node, detached):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_select_6b.sh > logs/run_select_6b.log 2>&1 < /dev/null &)
# WHAT IT DOES (strictly one job after the other; user rule)
#   0. waits until logs/chain_diff6b_x_parent.log ends with "DONE:" (checks every 5 min; stops if that chain died without DONE)
#   for each run (diff6b_x_perfect, then diff6b_x_parent):
#   1. SELECTION SET = odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members, 40 Heun steps.
#      Epochs 2,4,...,20 are sampled in two dev-g jobs (5 checkpoints each, --time 02:00:00): slurm/sample_6b.sbatch, CHECK=0.
#   2. scoring on CPU: slurm/score_6b.sbatch <run> select ep02..ep20 --no-maps -> 12_smoke_check_6b.py + 13_select_epoch_6b.py
#      -> eval/<run>/select_summary.json (chosen epoch, rule in DECISIONS D6b-10).
#   3. FINAL SCORE SET = even months, same days/hours (252 h), 4 members: the chosen epoch and the last epoch (if different)
#      are sampled in one dev-g job and scored with slurm/score_6b.sbatch <run> even fin_epNN ... (maps for the chosen epoch)
#      -> eval/<run>/even_check.md (incl. the 6a deterministic twin and bilinear on the same 252 hours).
#   4. writes "ALL DONE" at the end of logs/run_select_6b.log.
# Cost (smoke measurement 7.5 s per member-hour per GCD): per checkpoint 256 h x 4 members ~ 1 GPU-h; per run ~12 GPU-h;
#   both runs ~25 GPU-h + CPU scoring. Wall time ~4 h per run plus queue.
# STOP: touch logs/run_select_6b.stop (stops before the next submission; a running job is left to finish)
# v2 (2026-11-30): settings through the environment (defaults = the 6b-1/6b-2 behaviour of v1):
#   WAIT_CHAIN   chain whose log must end with DONE before starting   (default diff6b_x_parent)
#   TAGS         runs to score, space separated                        (default "diff6b_x_perfect diff6b_x_parent")
#   EPOCH_GROUPS epochs per sampling job, groups separated by '|'      (default "2 4 6 8 10|12 14 16 18 20")
#   STOP_FILE    stop-file name                                        (default logs/run_select_6b.stop)
#   e.g. the hybrid (slurm/run_hybrid_6b.sh): WAIT_CHAIN=diff6b_hybrid_x_parent TAGS=diff6b_hybrid_x_parent EPOCH_GROUPS="1 2 3 4"
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
cd $RD
WAIT_CHAIN=${WAIT_CHAIN:-diff6b_x_parent}
TAGS=${TAGS:-"diff6b_x_perfect diff6b_x_parent"}
EPOCH_GROUPS=${EPOCH_GROUPS:-"2 4 6 8 10|12 14 16 18 20"}
STOPF=${STOP_FILE:-logs/run_select_6b.stop}; rm -f $STOPF
log() { echo "[run_select_6b $(date '+%F %T') $(hostname)] $*"; }
SEL="--months 1,3,5,7,9,11 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 40"
EVEN="--months 2,4,6,8,10,12 --day-step 3 --hours-of-day 0,6,12,18 --members 4 --steps 40"
ckpt() { ls output/$1/checkpoint/*/inference-anemoi-by_epoch-epoch_$(printf %03d $(( $2 - 1 )))-step_*.ckpt 2>/dev/null | head -1; }
submit_wait() {   # $1 = description, rest = sbatch arguments; retries refused submissions (dev-g: 1 job per user)
  local what=$1; shift; local jid="" i out st er
  for i in $(seq 1 1440); do
    [ -f $STOPF ] && { log "stop file -> exit before submitting $what"; exit 0; }
    out=$(sbatch --parsable "$@" 2>&1)
    if [[ "$out" =~ ^[0-9]+ ]]; then jid=${out%%;*}; break; fi
    { [ $i -eq 1 ] || [ $((i % 10)) -eq 0 ]; } && log "$what: submission refused (try $i): $out"
    sleep 60
  done
  [ -n "$jid" ] || { log "$what: could not submit -> stop"; exit 1; }
  log "$what: job $jid submitted"
  while true; do
    st=$(sacct -j $jid -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    case "$st" in PENDING|RUNNING|REQUEUED|"") sleep 60 ;; *) break ;; esac
  done
  er=$(sacct -j $jid -X -n -o ElapsedRaw | head -1 | tr -d ' ')
  log "$what: job $jid ended $st, elapsed $(sacct -j $jid -X -n -o Elapsed | head -1 | tr -d ' ') (GPU jobs: GPU-h $(awk -v s=${er:-0} 'BEGIN{printf "%.2f", s/3600*8/2}'))"
  [ "$st" = "COMPLETED" ] || { log "$what: not COMPLETED -> stop (see the job log)"; exit 1; }
}
log "settings: WAIT_CHAIN=$WAIT_CHAIN TAGS='$TAGS' EPOCH_GROUPS='$EPOCH_GROUPS'"
log "waiting for chain $WAIT_CHAIN to finish (logs/chain_$WAIT_CHAIN.log)"
sleep 60   # give a chain started just before this script time to write its pid file
while true; do
  [ -f $STOPF ] && { log "stop file -> exit"; exit 0; }
  LAST=$(tail -1 logs/chain_$WAIT_CHAIN.log 2>/dev/null)
  [[ "$LAST" == *"DONE:"* ]] && { log "$WAIT_CHAIN finished: $LAST"; break; }
  if [ ! -f logs/chain_$WAIT_CHAIN.pid ]; then
    sleep 30; LAST=$(tail -1 logs/chain_$WAIT_CHAIN.log 2>/dev/null)
    [[ "$LAST" == *"DONE:"* ]] && continue
    log "chain $WAIT_CHAIN is no longer running and did not finish: '$LAST' -> stop"; exit 1
  fi
  sleep 300
done
for TAG in $TAGS; do
  LABELS=()
  IFS='|' read -ra GRPS <<< "$EPOCH_GROUPS"
  for GROUP in "${GRPS[@]}"; do
    RUNS=""
    for e in $GROUP; do
      CK=$(ckpt $TAG $e); [ -n "$CK" ] || { log "$TAG: no checkpoint for epoch $e -> stop"; exit 1; }
      L=$(printf "ep%02d" $e); LABELS+=($L)
      RUNS="${RUNS:+$RUNS;}$L --ckpt $CK $SEL"
    done
    export SAMPLE_RUNS="$RUNS" CHECK=0     # passed through the environment (sbatch exports it); NOT --export=..., which splits on commas
    submit_wait "$TAG sample epochs $GROUP" --time=02:00:00 slurm/sample_6b.sbatch $TAG
  done
  submit_wait "$TAG score selection" slurm/score_6b.sbatch $TAG select "${LABELS[@]}" --no-maps
  CH=$(grep -o '"chosen_epoch": [0-9]*' eval/$TAG/select_summary.json | awk '{print $2}')
  LASTE=$(grep -o '"last_epoch": [0-9]*' eval/$TAG/select_summary.json | awk '{print $2}')
  log "$TAG: chosen epoch $CH (last $LASTE)"
  RUNS=""; FL=()
  for e in $(echo "$CH $LASTE" | tr ' ' '\n' | sort -nu); do
    L=$(printf "fin_ep%02d" $e); FL+=($L); RUNS="${RUNS:+$RUNS;}$L --ckpt $(ckpt $TAG $e) $EVEN"
  done
  export SAMPLE_RUNS="$RUNS" CHECK=0
  submit_wait "$TAG sample even months ${FL[*]}" --time=01:30:00 slurm/sample_6b.sbatch $TAG
  submit_wait "$TAG score even months" slurm/score_6b.sbatch $TAG even "${FL[@]}" --maps $(printf "fin_ep%02d" $CH)
done
log "ALL DONE -> eval/<run>/{select_summary.md,select_vs_epoch.png,even_check.md} for: $TAGS"
