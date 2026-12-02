#!/bin/bash
# =====================================================================================
# 01_residual_stats.sbatch -- residual statistics y - M.x over 2018-2021 (+ 2022 bilinear baseline), CPU job
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/01_residual_stats.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022 && sbatch slurm/01_residual_stats.sbatch
# Runs  : scripts/01_residual_stats.py in the anemoi container, squashfs mounted at /walps256_sqsh (read-only).
# Input : datasets/walps256/walps256_zarr_2018-2022.sqsh (md5 47ad3d257927e8b18f4c94e508a2d9c8), side/interp_x_to_y.npz
# Output: datasets/walps256/data/side/sub_walps256/residual_stats_{x_perfect,x_parent}_train2018-2021.npy + _summary.json
#         log: logs/01_residual_stats_<jobid>.out
# Data staging (D6a-5): the squashfs is first copied to node RAM (/dev/shm, ~52 s) and mounted from there.
#   Reading through the Lustre-backed mount gave only 12-18 MB/s in total, with no gain from parallel readers
#   (slurm/02_readtest.sbatch, job 24073055); the RAM copy reads at 1.3-2.9 GB/s. First try (job 24072659,
#   Lustre-backed) was cancelled after 4 min at ~21 MB/s. The copy is removed at the end (trap).
# Resources: CPU partition 'debug' (max 30 min, no GPU): 1 task, 32 cores, 200 GB RAM (66 GB of it = the RAM copy),
#            16 worker processes.
#            Cost ~16 CPU core-h at most (CPU budget, not the GPU budget). If debug is busy: sbatch -p small --time=01:00:00 ...
# =====================================================================================
#SBATCH --job-name=resstat6
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/01_residual_stats_%j.out
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
SQSH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/walps256_zarr_2018-2022.sqsh
LOC=/dev/shm/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC; echo "staged $SQSH -> $LOC in $(( $(date +%s) - t0 )) s"
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "staging FAILED: size differs"; exit 1; }
export ANEMOI_EXTRA_BINDS=$LOC:/walps256_sqsh:image-src=/
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NWORK=16
echo "01_residual_stats.sbatch: job $SLURM_JOB_ID node $(hostname) $(date -Is)"
md5sum $RD/scripts/01_residual_stats.py
srun --cpu-bind=none bash $C/run.sh python $RD/scripts/01_residual_stats.py
md5sum /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/residual_stats_*_train2018-2021.npy
echo "01_residual_stats.sbatch: finished $(date -Is)"
