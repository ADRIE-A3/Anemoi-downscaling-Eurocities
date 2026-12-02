#!/bin/bash
# =====================================================================================
# 02_readtest.sbatch -- diagnostic: read speed of the walps256 2018-2022 squashfs, Lustre-backed vs copied to node RAM
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/slurm/02_readtest.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022 && sbatch slurm/02_readtest.sbatch
# Why   : the residual-stats job (24072659) read only ~21 MB/s in total with 16 processes through the squashfs mount
#         (kernel squashfs on a loop device over Lustre). This job measures
#           A) chunk-file reads through the Lustre-backed mount (1/8/32 threads),
#           B) the time to copy the 66 GB image to /dev/shm (node RAM, tmpfs),
#           C) the same reads through a mount of the RAM copy.
# Output: logs/02_readtest_<jobid>.out ; /dev/shm is freed at the end (trap).
# Resources: CPU 'debug' partition, 1 node, 16 cores, 200 GB RAM (the copy lives in RAM), 30 min max.
# =====================================================================================
#SBATCH --job-name=readtest
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/logs/02_readtest_%j.out
set -uo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
SQSH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/walps256_zarr_2018-2022.sqsh
LOC=/dev/shm/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
echo "node $(hostname) $(date -Is)"; df -h /dev/shm /tmp | cat
echo "== A: Lustre-backed squashfs"
ANEMOI_EXTRA_BINDS=$SQSH:/walps256_sqsh:image-src=/ bash $C/run.sh python $RD/scripts/02_readtest.py lustre 0
echo "== B: copy to /dev/shm"
t0=$(date +%s); cp $SQSH $LOC; t1=$(date +%s); echo "copy 66 GB: $((t1-t0)) s"; ls -la $LOC
echo "== C: RAM-backed squashfs"
ANEMOI_EXTRA_BINDS=$LOC:/walps256_sqsh:image-src=/ bash $C/run.sh python $RD/scripts/02_readtest.py ram 5
echo "done $(date -Is)"
