#!/bin/bash
# =====================================================================================
# score_6b.sbatch -- score sampled 6b members on a CPU node (no GPU): 12_smoke_check_6b.py, then 13_select_epoch_6b.py
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/score_6b.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#         sbatch slurm/score_6b.sbatch <run_tag> <name> <label> [<label> ...] [--no-maps | --maps L1,L2]
#   e.g.  sbatch slurm/score_6b.sbatch diff6b_x_perfect select ep02 ep04 ... ep20 --no-maps
#   <name> select -> afterwards 13_select_epoch_6b.py <run_tag> (eval/<run_tag>/select_summary.{json,md}, select_vs_epoch.png)
# Data  : the Lustre-backed squashfs is mounted directly (no RAM staging): only a few hundred hours of y and x are read.
#         The 6a predictions (period_2018-2022/inference/det6a_*/inference-last) and the samples are plain .npy files.
# Output: eval/<run_tag>/<name>_check.md, <name>_metrics.csv (+ maps); log logs/score_6b_<jobid>.out
# Cost  : CPU partition debug (max 30 min), ~10-20 min for 10 labels of 256 h x 4 members; CPU billing only.
# =====================================================================================
#SBATCH --job-name=score6b
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/score_6b_%j.out
set -euo pipefail
trap 'echo "score_6b.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
TAG=${1:?usage: sbatch slurm/score_6b.sbatch <run_tag> <name> <labels...> [--no-maps|--maps L]}; NAME=${2:?name}; shift 2
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
export PYTHONPATH=$RD/pyshims OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$R/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh:/walps256_sqsh:image-src=/
echo "score_6b.sbatch: job $SLURM_JOB_ID tag $TAG name $NAME args $* $(date -Is)"
md5sum $RD/scripts/12_smoke_check_6b.py $RD/scripts/13_select_epoch_6b.py
bash $C/run.sh python $RD/scripts/12_smoke_check_6b.py $TAG "$@" --name $NAME 2>&1 | grep -v '^ic|'
if [ "$NAME" = "select" ]; then
  bash $C/run.sh python $RD/scripts/13_select_epoch_6b.py $TAG 2>&1 | grep -v '^ic|'
fi
echo "score_6b.sbatch: finished $(date -Is)"
