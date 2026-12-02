#!/bin/bash
# =====================================================================================
# 91_test_eval.sbatch -- TEST ONLY: end-to-end test of scripts/07_evaluate_6a.py on synthetic predictions with a known
#                        answer (E = (y + M.x)/2 -> every RMSE ratio = 0.500, bias_emu = bias_bil/2)
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/91_test_eval.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022 && sbatch slurm/91_test_eval.sbatch
# Output: inference/det6a_evaltest/fake/ (14 GB, delete after the test), eval/det6a_evaltest/fake/, logs/91_test_eval_<jobid>.out
# Resources: CPU debug, 1 node, 32 cores, 220 GB, 30 min.
# =====================================================================================
#SBATCH --job-name=testeval
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/91_test_eval_%j.out
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
SQSH=$R/datasets/walps256/walps256_zarr_2018-2022.sqsh
LOC=/dev/shm/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC; echo "staged in $(( $(date +%s) - t0 )) s"
export ANEMOI_EXTRA_BINDS=$LOC:/walps256_sqsh:image-src=/ OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
md5sum $RD/scripts/90_make_fake_preds.py $RD/scripts/07_evaluate_6a.py
srun --cpu-bind=none bash $C/run.sh python $RD/scripts/90_make_fake_preds.py 2>&1 | grep -v '^ic|'
srun --cpu-bind=none bash $C/run.sh python $RD/scripts/07_evaluate_6a.py det6a_evaltest fake 2>&1 | grep -v '^ic|'
echo "91_test_eval.sbatch: finished $(date -Is)"
