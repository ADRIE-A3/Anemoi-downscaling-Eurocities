#!/bin/bash
# check_saturation.sbatch -- run scripts/29_check_member_saturation.py (humidity consistency of sampled members) on a CPU debug node
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/check_saturation.sbatch
# Usage: sbatch --partition=debug slurm/check_saturation.sbatch "diff6c_imf_df_x_parent/jja20 diff6b_x_parent/jja20 ..."   (v1 2026-12-02)
#SBATCH --job-name=chksat
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/check_saturation_%j.out
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; D=$R/datasets/walps256
L1=/tmp/$USER-teb-$SLURM_JOB_ID.sqsh; L2=/tmp/$USER-dfy-$SLURM_JOB_ID.sqsh; trap 'rm -f $L1 $L2' EXIT
cp $D/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh $L1; cp $D/2018-2022_tebfix_y_driftfree/walps256_y_df_2018-2022-tebfix.sqsh $L2
export ANEMOI_EXTRA_BINDS=$L1:/walps256_sqsh:image-src=/,$L2:/dfy_sqsh:image-src=/
md5sum $RD/scripts/29_check_member_saturation.py
bash $R/env/containers/run.sh python $RD/scripts/29_check_member_saturation.py "${1:?sets}" 2>&1 | grep -v '^ic|'
