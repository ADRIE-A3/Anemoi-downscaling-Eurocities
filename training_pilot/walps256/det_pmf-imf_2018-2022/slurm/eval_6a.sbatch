#!/bin/bash
# =====================================================================================
# eval_6a.sbatch -- score the 2022 predictions of a 6a run (scripts/07_evaluate_6a.py), CPU job
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/eval_6a.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
#         sbatch slurm/eval_6a.sbatch <run_tag> [<ckpt label>, default inference-last]
#         (after slurm/predict_6a.sbatch has written inference/<run_tag>/<label>/pred_2022-MM.npy)
# Data  : squashfs staged into node RAM (D6a-5). Resources: CPU 'debug' (30 min max), 1 node, 32 cores, 220 GB RAM
#         (66 GB RAM copy + 12 workers x ~10 GB). If debug is busy: sbatch -p small --time=01:00:00 ...
# Output: eval/<run_tag>/<label>/ (csv tables, figures, eval.json, summary.md); log logs/eval_6a_<jobid>.out
# Then  : bash ../../../containers/run.sh python scripts/08_compare_6a.py   (x_perfect vs x_parent summary)
# =====================================================================================
#SBATCH --job-name=eval6a
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/eval_6a_%j.out
set -euo pipefail
TAG=${1:?usage: sbatch slurm/eval_6a.sbatch <run_tag> [label]}; LABEL=${2:-inference-last}
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
SQSH=$R/datasets/walps256/walps256_zarr_2018-2022.sqsh
LOC=/dev/shm/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED"; exit 1; }
echo "staged in $(( $(date +%s) - t0 )) s; job $SLURM_JOB_ID node $(hostname) tag $TAG label $LABEL $(date -Is)"
export ANEMOI_EXTRA_BINDS=$LOC:/walps256_sqsh:image-src=/
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
md5sum $RD/scripts/07_evaluate_6a.py
srun --cpu-bind=none bash $C/run.sh python $RD/scripts/07_evaluate_6a.py $TAG $LABEL 2>&1 | grep -v '^ic|'
echo "eval_6a.sbatch: finished $(date -Is)"
