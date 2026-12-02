#!/bin/bash
# check_ydf.sbatch -- run scripts/27_check_ydf_consistency.py (physical consistency of the drift-free target) on a CPU debug node
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/check_ydf.sbatch
#SBATCH --job-name=chkydf
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/check_ydf_%j.out
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256
L1=/tmp/$USER-teb-$SLURM_JOB_ID.sqsh; L2=/tmp/$USER-dfy-$SLURM_JOB_ID.sqsh; trap 'rm -f $L1 $L2' EXIT
cp $D/walps256_zarr_2018-2022-tebfix.sqsh $L1; cp $D/walps256_y_df_2018-2022-tebfix.sqsh $L2
export ANEMOI_EXTRA_BINDS=$L1:/walps256_sqsh:image-src=/,$L2:/dfy_sqsh:image-src=/
md5sum $RD/scripts/27_check_ydf_consistency.py
bash $R/containers/run.sh python $RD/scripts/27_check_ydf_consistency.py 2>&1 | grep -v '^ic|'
