#!/bin/bash
# =====================================================================================
# make_ydf_zarr.sbatch -- build the drift-free target zarr (scripts/22_make_ydf_zarr.py), check it, pack it into a squashfs image
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/make_ydf_zarr.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022 && sbatch slurm/make_ydf_zarr.sbatch
# Output: datasets/walps256/build_ydf/eurocities-y-df-walps256-2018-2022-tebfix.zarr (+ 22_make_ydf_report.json) and
#         datasets/walps256/2018-2022_tebfix_y_driftfree/walps256_y_df_2018-2022-tebfix.{sqsh,sqsh.md5,manifest.md5} (image root = the zarr folder;
#         mount: <image>:/dfy_sqsh:image-src=/ -> /walps256_sqsh/../dfy_sqsh/<zarr> in configs). mksquashfs options as Hortense
#         13_pack_transfer_full.sh (-noI -noD -noF -noX -no-xattrs). The unpacked build folder (~44k files) is kept until the
#         image is checked; remove it by hand afterwards (LUMI scratch file quota).
# =====================================================================================
#SBATCH --job-name=ydf6c
#SBATCH --account=project_465003133
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/make_ydf_%j.out
set -euo pipefail
trap 'echo "make_ydf_zarr.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers; D=$R/datasets/walps256
SQSH=$D/walps256_zarr_2018-2022-tebfix.sqsh; LOC=/tmp/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC; [ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED"; exit 1; }
echo "staged in $(( $(date +%s) - t0 )) s; job $SLURM_JOB_ID node $(hostname) $(date -Is)"
export ANEMOI_EXTRA_BINDS=$LOC:/walps256_sqsh:image-src=/ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
md5sum $RD/scripts/22_make_ydf_zarr.py $RD/scripts/14_evaluate_6b.py
bash $C/run.sh python $RD/scripts/22_make_ydf_zarr.py --workers 28 2>&1 | grep -v '^ic|'
NAME=walps256_y_df_2018-2022-tebfix; ZN=eurocities-y-df-walps256-2018-2022-tebfix.zarr
cd $D/build_ydf
find $ZN -type f -print0 | sort -z | xargs -0 md5sum > $D/$NAME.manifest.md5
mksquashfs $ZN $D/$NAME.sqsh.part -keep-as-directory -noI -noD -noF -noX -no-xattrs -no-progress -quiet -mem 8G -processors 16
mv $D/$NAME.sqsh.part $D/$NAME.sqsh
nf=$(unsquashfs -lls $D/$NAME.sqsh | grep -c '^-' || true); echo "image: $nf files (manifest $(wc -l < $D/$NAME.manifest.md5)), $(du -h $D/$NAME.sqsh | cut -f1)"
[ "$nf" = "$(wc -l < $D/$NAME.manifest.md5)" ] || { echo "file count mismatch"; mv $D/$NAME.sqsh $D/$NAME.sqsh.bad; exit 1; }
(cd $D && md5sum $NAME.sqsh > $NAME.sqsh.md5)
ANEMOI_EXTRA_BINDS=$D/$NAME.sqsh:/dfy_sqsh:image-src=/ bash $C/run.sh bash -c "cd /dfy_sqsh && md5sum -c --quiet $D/$NAME.manifest.md5 && echo ALL_FILES_OK" | tail -2
ANEMOI_EXTRA_BINDS=$D/$NAME.sqsh:/dfy_sqsh:image-src=/ bash $C/run.sh python -c "
from anemoi.datasets import open_dataset
d = open_dataset('/dfy_sqsh/$ZN'); print('OPEN', d.shape, d.dates[0], d.dates[-1], list(d.variables), d.statistics['stdev'])" 2>&1 | grep -E 'OPEN|Error'
echo "make_ydf_zarr.sbatch: finished $(date -Is)"
