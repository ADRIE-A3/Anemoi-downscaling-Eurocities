#!/bin/bash
# =====================================================================================
# run_smoke_6b.sh -- the whole 6b-0 smoke test, unattended: 1-epoch diffusion training, then sampling + scoring
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/run_smoke_6b.sh
# START (login node, detached; keeps running when the laptop sleeps):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   (setsid nohup bash slurm/run_smoke_6b.sh > logs/run_smoke_6b.log 2>&1 < /dev/null &)
# WHAT IT DOES
#   1. training: slurm/submit_chain.sh diff6b_smoke 4380 with SBATCH_EXTRA="--time=01:00:00" (one dev-g job, 1 epoch;
#      the chain helper retries refused submissions and logs to logs/chain_diff6b_smoke.log)
#   2. when the chain logs "DONE: step 4380": submits slurm/sample_6b.sbatch diff6b_smoke with the two smoke sampling runs
#      (2022-07-18 = hot day, 2022-08-18 = convective day with the Corsica storm; 5 members; 40 and 20 Heun steps),
#      retrying every 60 s while dev-g refuses (one job per user), and waits for it.
#   3. writes "ALL DONE" (or the reason it stopped) at the end of logs/run_smoke_6b.log.
# RESULT: eval/diff6b_smoke/smoke_check.md (+ smoke_maps_smoke40.png, smoke_maps_smoke20.png, smoke_metrics.csv)
# =====================================================================================
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
cd $RD
log() { echo "[run_smoke_6b $(date '+%F %T') $(hostname)] $*"; }
log "start: training chain"
SBATCH_EXTRA="--time=01:00:00" EPOCHS_PER_JOB=1 bash slurm/submit_chain.sh diff6b_smoke 4380 > logs/chain_diff6b_smoke.log 2>&1
grep -q "DONE: step" logs/chain_diff6b_smoke.log || { log "training chain did not finish (see logs/chain_diff6b_smoke.log) -> stop"; exit 1; }
log "training done: $(grep 'DONE: step' logs/chain_diff6b_smoke.log | tail -1)"
D="--days 2022-07-18,2022-08-18 --members 5"
export SAMPLE_RUNS="smoke40 $D --steps 40;smoke20 $D --steps 20"
JID=""
for i in $(seq 1 1440); do
  OUTP=$(sbatch --parsable slurm/sample_6b.sbatch diff6b_smoke 2>&1)
  if [[ "$OUTP" =~ ^[0-9]+ ]]; then JID=${OUTP%%;*}; break; fi
  { [ $i -eq 1 ] || [ $((i % 10)) -eq 0 ]; } && log "sample submission refused (try $i): $OUTP"
  sleep 60
done
[ -n "$JID" ] || { log "could not submit the sampling job -> stop"; exit 1; }
log "sampling job $JID submitted"
while true; do
  ST=$(sacct -j $JID -X -n -o State%20 2>/dev/null | head -1 | awk '{print $1}')
  case "$ST" in PENDING|RUNNING|REQUEUED|"") sleep 60 ;; *) break ;; esac
done
ER=$(sacct -j $JID -X -n -o ElapsedRaw | head -1 | tr -d ' ')
log "sampling job $JID ended: $ST, GPU-h $(awk -v s=${ER:-0} 'BEGIN{printf "%.2f", s/3600*8/2}')"
[ "$ST" = "COMPLETED" ] || { log "sampling job not COMPLETED -> see logs/sample_6b_$JID.out"; exit 1; }
log "ALL DONE -> eval/diff6b_smoke/smoke_check.md"
