#!/bin/bash
# =====================================================================================
# predict_6a.sbatch -- downscale all 8,759 hours of 2022 with a trained 6a checkpoint (8 GCDs, months spread over GPUs)
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/predict_6a.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
#         sbatch slurm/predict_6a.sbatch <run_tag> [inference-*.ckpt] [--fp32]
#         default checkpoint: output/<run_tag>/checkpoint/<run_id>/inference-last.ckpt (end of training)
#         another epoch: .../inference-anemoi-by_epoch-epoch_XXX-step_XXXXXX.ckpt
# Runs  : scripts/05_predict_2022.py on 8 tasks (1 GCD each); task r does the months m with (m-1) % 8 == r.
# Output: inference/<run_tag>/<ckpt label>/pred_2022-MM.npy (+ .json), 12 files x ~1.1 GB; log logs/predict_6a_<jobid>.out
# Data  : squashfs staged into node RAM first (D6a-5). Time: ~1 min staging + a few min per month per GCD.
# Cost  : ~0.5 h x 8 GCDs = ~2 GPU-h at most. Partition dev-g (3 h max).
# Next  : sbatch slurm/eval_6a.sbatch <run_tag> [<ckpt label>]
# =====================================================================================
#SBATCH --job-name=pred6a
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/predict_6a_%j.out
set -euo pipefail
TAG=${1:?usage: sbatch slurm/predict_6a.sbatch <run_tag> [ckpt] [--fp32]}; shift
CK=""; FP=""
for v in "$@"; do case "$v" in --fp32) FP=--fp32 ;; *) CK="--ckpt $v" ;; esac; done
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
SQSH=$R/datasets/walps256/walps256_zarr_2018-2022.sqsh
LOC=/tmp/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED"; exit 1; }
echo "staged in $(( $(date +%s) - t0 )) s; job $SLURM_JOB_ID node $(hostname) tag $TAG $CK $FP $(date -Is)"
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$LOC:/walps256_sqsh:image-src=/
export ANEMOI_BASE_SEED=42 MLFLOW_ALLOW_FILE_STORE=true OMP_NUM_THREADS=7
md5sum $RD/scripts/05_predict_2022.py
srun --ntasks=8 --ntasks-per-node=8 --gpus-per-task=1 --cpus-per-task=7 --cpu-bind=none \
    bash $C/run.sh python $RD/scripts/05_predict_2022.py $TAG $CK $FP 2>&1 | grep -v '^ic|'
echo "predict_6a.sbatch: finished $(date -Is)"
