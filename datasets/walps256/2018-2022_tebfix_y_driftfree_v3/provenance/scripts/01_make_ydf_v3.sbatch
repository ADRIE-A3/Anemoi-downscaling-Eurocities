#!/bin/bash
# =====================================================================================
# 01_make_ydf_v3.sbatch -- build, check and pack the drift-free target v3 for walps256 (Hortense CPU)
# Path  : /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3/scripts/01_make_ydf_v3.sbatch
# Submit: cd <thread folder> && sbatch --partition=cpu_milan_rhel9 --account=2022_205 scripts/01_make_ydf_v3.sbatch
#         (--partition on the command line: the login shell exports SBATCH_PARTITION, which overrides #SBATCH lines)
# Steps : 1. md5 of a sample (every 400th file) of the input zarrs y / x-parent / f against the manifest of the LUMI image
#            walps256_zarr_2018-2022-tebfix.sqsh (proves the inputs are the data the v1 target and all 6c runs used)
#         2. scripts/01_make_ydf_v3_zarr.py (build + checks, report reports/01_make_ydf_v3_report.json; exit 1 on a failed check)
#         3. manifest (md5 of every zarr file) + mksquashfs (options as dataset_generation 13_pack: -noI -noD -noF -noX -no-xattrs,
#            image root = the zarr folder) -> data/packed/walps256_y_dfv3_2018-2022-tebfix.{sqsh,sqsh.md5,manifest.md5}; file-count check
#         The unpacked zarr (~44k files) stays until the image has passed the manifest check on LUMI; remove it by hand afterwards.
# v1 2026-12-02
# =====================================================================================
#SBATCH --job-name=ydfv3
#SBATCH --account=2022_205
#SBATCH --partition=cpu_milan_rhel9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3/logs/01_make_ydf_v3_%j.log
set -euo pipefail
trap 'echo "01_make_ydf_v3.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
T=/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3
DG=/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/dataset_generation
PY=/dodrio/scratch/projects/2022_205/softwares/vsc45381_leon/envs/anemoi-ds/bin/python
unset PYTHONPATH; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "job $SLURM_JOB_ID node $(hostname) start $(date -Is)"
md5sum $T/scripts/01_make_ydf_v3_zarr.py $T/scripts/01_make_ydf_v3.sbatch
# ---- 1. input sample check
cd $DG/data/zarr
grep -E '  eurocities-(y|x-parent|f)-walps256-2018-2022-tebfix\.zarr/' $DG/data/packed/walps256_zarr_2018-2022-tebfix.manifest.md5 | awk 'NR%400==1' > $T/logs/input_sample_$SLURM_JOB_ID.md5
md5sum -c --quiet $T/logs/input_sample_$SLURM_JOB_ID.md5 && echo "INPUT_SAMPLE_OK ($(wc -l < $T/logs/input_sample_$SLURM_JOB_ID.md5) files)"
# ---- 2. build
$PY $T/scripts/01_make_ydf_v3_zarr.py --workers 32 --block 48
# ---- 3. pack
NAME=walps256_y_dfv3_2018-2022-tebfix; ZN=eurocities-y-dfv3-walps256-2018-2022-tebfix.zarr; PK=$T/data/packed; mkdir -p $PK
cd $T/data/zarr
find $ZN -type f -print0 | sort -z | xargs -0 md5sum > $PK/$NAME.manifest.md5
mksquashfs $ZN $PK/$NAME.sqsh.part -keep-as-directory -noI -noD -noF -noX -no-xattrs -no-progress -quiet -mem 8G -processors 16
mv $PK/$NAME.sqsh.part $PK/$NAME.sqsh
nf=$(unsquashfs -lls $PK/$NAME.sqsh | grep -c '^-' || true); echo "image: $nf files (manifest $(wc -l < $PK/$NAME.manifest.md5)), $(du -h $PK/$NAME.sqsh | cut -f1)"
[ "$nf" = "$(wc -l < $PK/$NAME.manifest.md5)" ] || { echo "file count mismatch"; mv $PK/$NAME.sqsh $PK/$NAME.sqsh.bad; exit 1; }
(cd $PK && md5sum $NAME.sqsh > $NAME.sqsh.md5)
echo "BUILD_DONE $(date -Is)"
