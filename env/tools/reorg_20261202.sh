#!/bin/bash
# =============================================================================
# reorg_20261202.sh -- one-off reorganisation of the LUMI project folder (approved by the user 2026-12-02)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/reorg_20261202.sh   (after the run: env/tools/)
# What : 1. env/            <- containers/ + tools/
#        2. datasets/<domain>/side/ + one subfolder per dataset (image + .md5 + manifest + provenance/);
#           the unpacked July-2019 pilot zarrs (datasets/walps256/data/zarr) are DELETED: verified identical
#           to walps256_zarr_201907.sqsh on 2026-12-02 (diff -rq: identical, 3080 files each;
#           log claude_transfer/diff_201907_zarr.log).
#        3. training_pilot/<domain>/common/ <- graphs/ + pyshims/ + patches/ (the 3 copies were md5-identical;
#           checked again below with diff -rq before the 2 duplicates are removed).
#        4. diffusion eval: eval/<descriptive model name>/ (sets) + <name>/epoch_selection/ (epoch-selection outputs)
#           + eval/summary/ (shared tables, json, figures). eval/baseline_6b/ stays as a COMPATIBILITY folder with
#           only symlinks, so all existing scripts keep reading and writing the same paths.
#        5. experiment folders renamed by setup / framework / period:
#           det_201907 -> det_pmf_201907, period_2018-2022 -> det_pmf-imf_2018-2022, diff_2018-2022 -> dif_pmf-imf_2018-2022,
#           full1420/memtest_201907 -> full1420/det_memtest_201907.
#        Every moved path that code may reference gets a RELATIVE symlink at its old place (run tags inside checkpoints
#        and MLflow are not touched). Provenance files (recipes, reports) are moved without symlinks (no code reads them).
# Usage: DRY=1 bash tools/reorg_20261202.sh   (default: only prints the commands)
#        DRY=0 bash tools/reorg_20261202.sh   (executes; log docs/reorg_20261202.log)
# Safety: aborts if any Slurm job of the user is queued/running, if a source is missing or a destination exists.
# =============================================================================
set -euo pipefail
P=/scratch/project_465003133/adriaens/ANEMOI_downscaling
DRY=${DRY:-1}
LOG=$P/docs/reorg_20261202.log
[ "$DRY" = 0 ] && echo "=== reorg start $(date '+%F %T %Z')" >> $LOG
run() { echo "+ $*"; [ "$DRY" = 1 ] || { echo "+ $*" >> $LOG; "$@"; }; }
die() { echo "ABORT: $*"; [ "$DRY" = 1 ] || echo "ABORT: $*" >> $LOG; exit 1; }
# mvl SRC DST: move SRC to DST and leave a relative symlink SRC -> DST
mvl() { local s=$1 d=$2
  [ -e "$s" ] || die "missing $s"; [ -e "$d" ] && die "exists $d"
  run mkdir -p "$(dirname "$d")"; run mv "$s" "$d"
  run ln -s "$(realpath -m --relative-to="$(dirname "$s")" "$d")" "$s"; }
# mvn SRC DST: move without symlink (provenance only)
mvn() { local s=$1 d=$2
  [ -e "$s" ] || die "missing $s"; [ -e "$d" ] && die "exists $d"
  run mkdir -p "$(dirname "$d")"; run mv "$s" "$d"; }
[ "$(squeue -u adriaens -h | wc -l)" = 0 ] || die "Slurm jobs are queued/running"

# ---- 1. env/ ---------------------------------------------------------------
mvl $P/containers $P/env/containers
mvl $P/tools      $P/env/tools

# ---- 2. datasets/walps256 ------------------------------------------------------
W=$P/datasets/walps256
mvl $W/data/side/sub_walps256 $W/side
run rm -rf $W/data/zarr          # duplicate of walps256_zarr_201907.sqsh (verified identical, see header)
img() { local name=$1 sub=$2; for e in sqsh sqsh.md5 manifest.md5; do [ -e $W/$name.$e ] && mvl $W/$name.$e $W/$sub/$name.$e; done; return 0; }
img walps256_zarr_201907                  201907_pilot
img walps256_zarr_2018-2022               2018-2022_orig
img walps256_zarr_2018-2022-tebfix        2018-2022_tebfix
img walps256_x_cityfree_2018-2022-tebfix  2018-2022_tebfix_x_cityfree
img walps256_x_urbaug_2018-2022-tebfix    2018-2022_tebfix_x_urbaug
img walps256_y_df_2018-2022-tebfix        2018-2022_tebfix_y_driftfree
[ "$DRY" = 1 ] || (cd $W/201907_pilot && md5sum walps256_zarr_201907.sqsh > walps256_zarr_201907.sqsh.md5)   # this image had no .md5 yet
mvn $W/recipes/sub_walps256 $W/201907_pilot/provenance/recipes
mvn $W/reports/09_walps256  $W/201907_pilot/provenance/reports/09_walps256
for g in y x-perfect x-parent f; do
  mvn $W/recipes/eurocities-$g-walps256-2018-2022.yaml        $W/2018-2022_orig/provenance/recipes/eurocities-$g-walps256-2018-2022.yaml
  mvn $W/recipes/eurocities-$g-walps256-2018-2022-tebfix.yaml $W/2018-2022_tebfix/provenance/recipes/eurocities-$g-walps256-2018-2022-tebfix.yaml
done
mvn $W/reports/11_walps256-2018-2022        $W/2018-2022_orig/provenance/reports/11_walps256-2018-2022
mvn $W/md5_recheck_20261127.log             $W/2018-2022_orig/provenance/md5_recheck_20261127.log
mvn $W/reports/11_walps256-2018-2022-tebfix $W/2018-2022_tebfix/provenance/reports/11_walps256-2018-2022-tebfix
mvn $W/pmf_cityfree                         $W/2018-2022_tebfix_x_cityfree/provenance
mvn $W/26_make_urbaug_report.json           $W/2018-2022_tebfix_x_urbaug/provenance/26_make_urbaug_report.json
mvn $W/22_make_ydf_report.json              $W/2018-2022_tebfix_y_driftfree/provenance/22_make_ydf_report.json
run rmdir $W/recipes $W/reports             # must be empty now (rmdir fails otherwise -> abort)

# ---- 2b. datasets/full1420 ----------------------------------------------------
F=$P/datasets/full1420
mvl $F/data/side $F/side
for e in sqsh sqsh.md5 manifest.md5; do mvl $F/full1420_zarr_201907.$e $F/201907_pilot/full1420_zarr_201907.$e; done
mvn $F/recipes $F/201907_pilot/provenance/recipes
mvn $F/reports $F/201907_pilot/provenance/reports

# ---- 3. training_pilot/walps256/common -------------------------------------------
T=$P/training_pilot/walps256
mvl $T/graphs $T/common/graphs
mvl $T/diff_2018-2022/pyshims $T/common/pyshims
mvl $T/diff_2018-2022/patches $T/common/patches
for e in det_201907 period_2018-2022; do for s in pyshims patches; do
  diff -rq -x __pycache__ $T/$e/$s $T/common/$s >/dev/null 2>&1 || [ "$DRY" = 1 ] || die "$e/$s differs from common/$s"
  run rm -rf $T/$e/$s; run ln -s ../common/$s $T/$e/$s
done; done

# ---- 4. diffusion eval -----------------------------------------------------------
EV=$T/diff_2018-2022/eval; B=$EV/baseline_6b
MAP="diff6b_x_perfect:dif_pmf diff6b_x_parent:dif_imf diff6b_xperf_on_x_parent:dif_pmf_on_parent diff6b_hybrid_x_parent:dif_imf_hybrid
diff6b_smoke:dif_smoke_test diff6c_pmf_tebfix:dif_pmf_tebfix diff6c_pmf_tebfix_on_x_parent:dif_pmf_tebfix_on_parent
diff6c_pmf_cityfree:dif_pmf_cityfree diff6c_pmf_cityfree_on_x_parent:dif_pmf_cityfree_on_parent diff6c_pmf_urbaug:dif_pmf_urbaug
diff6c_pmf_urbaug_on_x_parent:dif_pmf_urbaug_on_parent diff6c_imf_df_x_parent:dif_imf_driftfree"
for m in $MAP; do t=${m%%:*}; n=${m##*:}
  [ -d $B/$t ] && mvl $B/$t $EV/$n
  [ -d $EV/$t ] && mvl $EV/$t $EV/$n/epoch_selection
done
for f in $(ls $B); do case "$MAP" in *"$f:"*) continue;; esac; [ -L $B/$f ] || mvl $B/$f $EV/summary/$f; done   # tag dirs are handled above
for f in curves_6b_preview.jpg curves_6b_x_perfect_x_parent.png ydf_consistency.json; do mvl $EV/$f $EV/summary/$f; done

# ---- 5. experiment folders ------------------------------------------------------
mvl $T/det_201907        $T/det_pmf_201907
mvl $T/period_2018-2022  $T/det_pmf-imf_2018-2022
mvl $T/diff_2018-2022    $T/dif_pmf-imf_2018-2022
TF=$P/training_pilot/full1420
mvl $TF/graphs         $TF/common/graphs
mvl $TF/memtest_201907 $TF/det_memtest_201907
echo "=== done (DRY=$DRY)"; [ "$DRY" = 1 ] || echo "=== reorg done $(date '+%F %T %Z')" >> $LOG
