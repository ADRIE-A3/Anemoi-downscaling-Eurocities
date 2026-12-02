#!/bin/bash
# =====================================================================================
# make_urbaug_zarr.sbatch -- build the urban-augmented pmf input (scripts/26_make_urbaug_x_zarr.py), pack it into a squashfs image
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/make_urbaug_zarr.sbatch
# Submit: cd .../diff_2018-2022 && sbatch slurm/make_urbaug_zarr.sbatch
# Output: datasets/walps256/2018-2022_tebfix_x_urbaug/walps256_x_urbaug_2018-2022-tebfix.{sqsh,sqsh.md5,manifest.md5} (image root = the zarr folder; mount
#         <image>:/urbaug_sqsh:image-src=/, configs reach it as /walps256_sqsh/../urbaug_sqsh/<zarr>). Build folder
#         datasets/walps256/build_urbaug/ (~44k files) is kept until the image is checked; remove it by hand afterwards.
# =====================================================================================
#SBATCH --job-name=urbaug6c
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/make_urbaug_%j.out
set -euo pipefail
trap 'echo "make_urbaug_zarr.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers; D=$R/datasets/walps256
SQ1=$D/walps256_zarr_2018-2022-tebfix.sqsh; SQ2=$D/walps256_x_cityfree_2018-2022-tebfix.sqsh
L1=/tmp/$USER-teb-$SLURM_JOB_ID.sqsh; L2=/tmp/$USER-cf-$SLURM_JOB_ID.sqsh
trap 'rm -f $L1 $L2' EXIT
cp $SQ1 $L1; cp $SQ2 $L2; echo "staged $(date -Is)"
export ANEMOI_EXTRA_BINDS=$L1:/walps256_sqsh:image-src=/,$L2:/cityfree_sqsh:image-src=/ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
md5sum $RD/scripts/26_make_urbaug_x_zarr.py
bash $C/run.sh python $RD/scripts/26_make_urbaug_x_zarr.py 2>&1 | grep -v '^ic|'
NAME=walps256_x_urbaug_2018-2022-tebfix; ZN=eurocities-x-perfect-urbaug-walps256-2018-2022-tebfix.zarr
cd $D/build_urbaug
find $ZN -type f -print0 | sort -z | xargs -0 md5sum > $D/$NAME.manifest.md5
mksquashfs $ZN $D/$NAME.sqsh.part -keep-as-directory -noI -noD -noF -noX -no-xattrs -no-progress -quiet -mem 8G -processors 16
mv $D/$NAME.sqsh.part $D/$NAME.sqsh
nf=$(unsquashfs -lls $D/$NAME.sqsh | grep -c '^-' || true); echo "image: $nf files (manifest $(wc -l < $D/$NAME.manifest.md5))"
[ "$nf" = "$(wc -l < $D/$NAME.manifest.md5)" ] || { echo "file count mismatch"; mv $D/$NAME.sqsh $D/$NAME.sqsh.bad; exit 1; }
(cd $D && md5sum $NAME.sqsh > $NAME.sqsh.md5)
ANEMOI_EXTRA_BINDS=$D/$NAME.sqsh:/urbaug_sqsh:image-src=/ bash $C/run.sh python -c "
from anemoi.datasets import open_dataset
d = open_dataset('/urbaug_sqsh/$ZN'); print('OPEN', d.shape, d.dates[0], d.dates[-1], list(d.variables))" 2>&1 | grep -E 'OPEN|Error'
echo "make_urbaug_zarr.sbatch: finished $(date -Is)"
