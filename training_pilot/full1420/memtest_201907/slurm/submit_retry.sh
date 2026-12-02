#!/bin/bash
# submit_retry.sh -- 4c memtest: retry `sbatch slurm/memtest.sbatch` every 60 s until the account's
#                    dev-g submit limit (MaxSubmitJobsPerAccount = 2 jobs for project_465003133) lets it in.
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/slurm/submit_retry.sh
# Run  : cd <memtest_201907> && setsid nohup bash slurm/submit_retry.sh > logs/submit_retry.log 2>&1 &
# Stop : pkill -f submit_retry.sh   (on the login node where it runs; the log says which one)
# Stops by itself after the first accepted submission or after MAX tries (180 = 3 h).
# Extra arguments are passed on to memtest.sbatch (e.g. a variant list).
cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907 || exit 1
MAX=180
echo "start $(date -Is) on $(hostname), max $MAX tries"
for i in $(seq 1 $MAX); do
  if JID=$(sbatch --parsable slurm/memtest.sbatch "$@" 2>/tmp/adr_sbatch_err.$$); then
    echo "try $i: SUBMITTED job $JID at $(date -Is)"; echo $JID > logs/memtest_jobid.txt; rm -f /tmp/adr_sbatch_err.$$; exit 0
  fi
  echo "try $i $(date +%H:%M:%S): $(tail -1 /tmp/adr_sbatch_err.$$)"
  sleep 60
done
rm -f /tmp/adr_sbatch_err.$$; echo "gave up after $MAX tries $(date -Is)"; exit 1
