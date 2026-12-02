#!/bin/bash
# =====================================================================================
# 03_scan_bad_values.sbatch -- scan y / x_perfect / x_parent 2018-2022 for physically impossible values, CPU job
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/03_scan_bad_values.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022 && sbatch slurm/03_scan_bad_values.sbatch
# Runs  : scripts/03_scan_bad_values.py in the anemoi container, squashfs staged into RAM and mounted at /walps256_sqsh.
# Input : datasets/walps256/walps256_zarr_2018-2022.sqsh (md5 47ad3d257927e8b18f4c94e508a2d9c8), side/interp_x_to_y.npz
# Output: docs/bad_values_scan_2018-2022.json, log: logs/03_scan_bad_values_<jobid>.out
# Data staging (D6a-5): the squashfs is first copied to node RAM (/dev/shm, ~52 s) and mounted from there.
#   Reading through the Lustre-backed mount gave only 12-18 MB/s in total, with no gain from parallel readers
#   (slurm/02_readtest.sbatch, job 24073055); the RAM copy reads at 1.3-2.9 GB/s. First try (job 24072659,
#   Lustre-backed) was cancelled after 4 min at ~21 MB/s. The copy is removed at the end (trap).
# Resources: CPU partition 'debug' (max 30 min, no GPU): 1 task, 32 cores, 200 GB RAM (66 GB of it = the RAM copy),
#            16 worker processes.
#            Cost ~16 CPU core-h at most (CPU budget, not the GPU budget). If debug is busy: sbatch -p small --time=01:00:00 ...
# =====================================================================================
#SBATCH --job-name=badscan
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/03_scan_bad_values_%j.out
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
echo "03_scan_bad_values.sbatch: job $SLURM_JOB_ID node $(hostname) $(date -Is)"
md5sum $RD/scripts/03_scan_bad_values.py
srun --cpu-bind=none bash $C/run.sh python $RD/scripts/03_scan_bad_values.py
echo "03_scan_bad_values.sbatch: finished $(date -Is)"
