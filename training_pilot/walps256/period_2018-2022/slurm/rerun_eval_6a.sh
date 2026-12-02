#!/bin/bash
# =====================================================================================
# rerun_eval_6a.sh -- rerun the 6a evaluation (v2: units, sharpness metrics, region masks) for both runs, then the summary
#                     and the region figures. Uses the existing 2022 predictions (no GPU).
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/rerun_eval_6a.sh
# START: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
#        (setsid nohup bash slurm/rerun_eval_6a.sh > logs/rerun_eval_6a.log 2>&1 < /dev/null &)
# Steps: eval_6a.sbatch det6a_x_perfect -> eval_6a.sbatch det6a_x_parent (CPU debug, one at a time, retried if refused)
#        -> scripts/08_compare_6a.py -> scripts/09_region_figures.py (login node). Stops at the first job not COMPLETED.
# Output overwrites eval/<tag>/inference-last/ (v2 is a superset of v1) and writes eval/regions_6a/.
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
log() { echo "[rerun_eval_6a $(date '+%F %T') $(hostname)] $*"; }
submit_wait() {
  local lab=$1; shift; local jid="" out st
  for ((i = 1; i <= 720; i++)); do
    out=$(cd $RD && sbatch --parsable "$@" 2>&1)
    if [[ "$out" =~ ^[0-9]+ ]]; then jid=${out%%;*}; break; fi
    { [ $i -eq 1 ] || [ $((i % 30)) -eq 0 ]; } && log "$lab: submission refused (try $i): $out"
    sleep 60
  done
  [ -n "$jid" ] || { log "$lab: could not submit -> stop"; exit 1; }
  log "$lab: job $jid submitted"
  while true; do
    st=$(sacct -j $jid -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    case "$st" in PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|"") sleep 30 ;; *) break ;; esac
  done
  log "$lab: job $jid ended $st after $(sacct -j $jid -X -n -o Elapsed | head -1 | tr -d ' ')"
  [ "$st" = COMPLETED ] || { log "$lab: not COMPLETED -> stop (see logs/eval_6a_$jid.out)"; exit 1; }
}
submit_wait "eval x_perfect" -J e6a_x_perfect slurm/eval_6a.sbatch det6a_x_perfect
submit_wait "eval x_parent"  -J e6a_x_parent  slurm/eval_6a.sbatch det6a_x_parent
bash $C/run.sh python $RD/scripts/08_compare_6a.py > $RD/logs/rerun_eval_6a_compare.log 2>&1 && log "summary: eval/eval_6a_summary.md" || log "08_compare_6a failed"
bash $C/run.sh python $RD/scripts/09_region_figures.py > $RD/logs/rerun_eval_6a_regions.log 2>&1 && log "region figures: eval/regions_6a/" || log "09_region_figures failed (see logs/rerun_eval_6a_regions.log)"
log "ALL DONE"
