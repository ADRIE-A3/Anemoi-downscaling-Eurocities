#!/bin/bash
# =====================================================================================
# infer_det.sbatch -- GPU inference on the 145 held-out hours (2019-07-26T00 .. 08-01T00)
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/slurm/infer_det.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907 && sbatch slurm/infer_det.sbatch <run_tag> [checkpoint]
#         default checkpoint = output/<run_tag>/checkpoint/<newest run_id>/inference-last.ckpt
# Runs scripts/05_run_inference.sh (writes inference/<run_tag>/heldout_201907.{yaml,nc,log}).
# =====================================================================================
#SBATCH --job-name=inf_w256
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/logs/infer_%x_%j.out
set -euo pipefail
TAG=${1:-x_perfect}
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907
CK=${2:-$(ls -t $RD/output/$TAG/checkpoint/*/inference-last.ckpt | head -1)}
echo "infer_det.sbatch: tag=$TAG ckpt=$CK node=$(hostname) $(date -Is)"
cd $RD
srun --cpu-bind=none bash scripts/05_run_inference.sh $TAG $CK cuda
echo "infer_det.sbatch: finished $(date -Is)"
