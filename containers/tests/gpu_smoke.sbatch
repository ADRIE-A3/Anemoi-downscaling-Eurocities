#!/bin/bash
# =============================================================================
# gpu_smoke.sbatch -- one-GCD smoke test of the anemoi LUMI environment (plan step 3)
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/gpu_smoke.sbatch
# Submit from containers/:   sbatch tests/gpu_smoke.sbatch
# Decisions: dev-g (test partition), 1 GCD = 1/8 node -> 7 CPU cores and 60 GB host RAM
# (LUMI-G: 56 usable cores and ~480 GB per node), 15 min.
# =============================================================================
#SBATCH --job-name=anemoi-gpu-smoke
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/logs/%x_%j.out
set -euo pipefail
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
echo "node $(hostname)  job $SLURM_JOB_ID  venv $(readlink -f ${ANEMOI_VENV:-$C/anemoi-venv.sqsh})"
rocm-smi --showproductname 2>/dev/null | head -8 || true
srun bash $C/run.sh python $C/tests/gpu_smoke.py
