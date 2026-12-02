#!/bin/bash
# =====================================================================================
# eval_6b.sbatch -- run scripts/14_evaluate_6b.py on CPU for one or more sample sets (baseline analysis of 6b, D6b-12/13)
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/eval_6b.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#         EVAL_RUNS="<run_tag> <sample label> <set name>[;...]" sbatch slurm/eval_6b.sbatch
#   e.g.  EVAL_RUNS="diff6b_x_perfect fin_ep20 even;diff6b_x_parent fin_ep20 even" sbatch slurm/eval_6b.sbatch
#   v3 2026-12-01: optional 4th field = extra options for 14_evaluate_6b.py, e.g. "diff6b_x_parent fin_ep20 even_df --target df"
# Runs  : stages walps256_zarr_2018-2022.sqsh into node RAM (/tmp, ~1 min, D6a-5) and mounts it; then 14_evaluate_6b.py per set
#         (6 worker processes, one per variable). Output eval/baseline_6b/<run_tag>/<set>/{results.npz,summary.json}.
# v3 2026-12-01 (6c): env DATA_SQSH / EXTRA_SQSH as in train_6b.sbatch v3 (default unchanged).
# Partition: debug (CPU, max 30 min): measured 51 s per 252-hour set (job 24153220), so a 1,344-hour block set needs ~5-10 min.
#   v2 2026-11-30: was 'small' (no free nodes that day). Memory: 66 GB image + up to ~25 GB arrays for a 1,344-hour block set.
# =====================================================================================
#SBATCH --job-name=eval6b
#SBATCH --account=project_465003133
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/eval_6b_%j.out
set -euo pipefail
trap 'echo "eval_6b.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
: "${EVAL_RUNS:?set EVAL_RUNS (see header)}"
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
SQSH=${DATA_SQSH:-$R/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh}   # v3 (6c): env DATA_SQSH = other image (e.g. -tebfix)
export DATA_SQSH=$SQSH
LOC=/tmp/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED"; exit 1; }
echo "staged in $(( $(date +%s) - t0 )) s; job $SLURM_JOB_ID node $(hostname) $(date -Is)"
# v3 (6c): EXTRA_SQSH="image:/mount[,image:/mount]" extra images (e.g. the city-free x zarr at /cityfree_sqsh), staged into
# RAM like the main image and bound read-only; config/scripts reach them as /walps256_sqsh/../cityfree_sqsh/<zarr>.
XB=""
IFS=',' read -ra XS <<< "${EXTRA_SQSH:-}"
for e in "${XS[@]}"; do
  [ -n "$e" ] || continue
  img=${e%%:*}; mnt=${e#*:}; loc=/tmp/$USER-$(basename $img .sqsh)-$SLURM_JOB_ID.sqsh
  cp $img $loc; [ "$(stat -c %s $img)" = "$(stat -c %s $loc)" ] || { echo "STAGING FAILED: $img"; exit 1; }
  XB="$XB,$loc:$mnt:image-src=/"; echo "staged extra image $img -> $mnt"
done
trap 'rm -f /tmp/$USER-*-$SLURM_JOB_ID.sqsh $LOC' EXIT
export PYTHONPATH=$RD/pyshims OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 EVAL_TMP=/tmp
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$LOC:/walps256_sqsh:image-src=/$XB
md5sum $RD/scripts/14_evaluate_6b.py
IFS=';' read -ra RUNS <<< "$EVAL_RUNS"
for run in "${RUNS[@]}"; do
  read -r TAG LAB SET EXTRA <<< "$run"
  echo "==== $TAG $LAB -> $SET ${EXTRA:-}  $(date -Is)"
  bash $C/run.sh python $RD/scripts/14_evaluate_6b.py $TAG $LAB --set $SET ${EXTRA:-} 2>&1 | grep -v '^ic|'
done
echo "eval_6b.sbatch: finished $(date -Is)"
