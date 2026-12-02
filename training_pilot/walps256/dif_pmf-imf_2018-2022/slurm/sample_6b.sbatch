#!/bin/bash
# =====================================================================================
# sample_6b.sbatch -- draw diffusion members for chosen hours of 2022 with a 6b checkpoint (8 GCDs), then score them
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/sample_6b.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#         SAMPLE_RUNS="<label> <11_sample_2022.py options>[;<label2> <options2>...]" sbatch slurm/sample_6b.sbatch <run_tag>
#   e.g. (the smoke test, as started by slurm/run_smoke_6b.sh):
#         SAMPLE_RUNS="smoke40 --days 2022-07-18,2022-08-18 --members 5 --steps 40;smoke20 --days 2022-07-18,2022-08-18 --members 5 --steps 20" \
#         sbatch slurm/sample_6b.sbatch diff6b_smoke
#   CHECK=0 skips the scoring step (default CHECK=1 runs scripts/12_smoke_check_6b.py on all labels of this job).
# Runs  : 1. stage the data image into node RAM (as all step-6 jobs, D6a-5)
#         2. for each run in SAMPLE_RUNS: scripts/11_sample_2022.py on 8 tasks (1 GCD each, hours split over the GCDs)
#         3. scripts/12_smoke_check_6b.py on 1 task (CPU) -> eval/<run_tag>/smoke_check.md, smoke_metrics.csv, smoke_maps_*.png
# Output: inference/<run_tag>/<label>/samples_r<rank>.npy + .json; log logs/sample_6b_<jobid>.out
# v3 2026-12-01 (6c): env DATA_SQSH / EXTRA_SQSH as in train_6b.sbatch v3 (default unchanged).
# Cost  : smoke (48 h x 5 members x 40 + 20 steps): expected < 0.5 h x 8 GCDs = < 2 GPU-h (measured numbers in smoke_check.md)
# =====================================================================================
#SBATCH --job-name=samp6b
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/sample_6b_%j.out
set -euo pipefail
trap 'echo "sample_6b.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
TAG=${1:?usage: SAMPLE_RUNS="label opts;..." sbatch slurm/sample_6b.sbatch <run_tag>}
: "${SAMPLE_RUNS:?set SAMPLE_RUNS (see header)}"
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling; C=$R/containers
SQSH=${DATA_SQSH:-$R/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh}   # v3 (6c): env DATA_SQSH = other image (e.g. -tebfix)
export DATA_SQSH=$SQSH
LOC=/tmp/$USER-walps256-$SLURM_JOB_ID.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED"; exit 1; }
echo "staged in $(( $(date +%s) - t0 )) s; job $SLURM_JOB_ID node $(hostname) tag $TAG $(date -Is)"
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
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$LOC:/walps256_sqsh:image-src=/$XB
export ANEMOI_BASE_SEED=42 MLFLOW_ALLOW_FILE_STORE=true OMP_NUM_THREADS=7
md5sum $RD/scripts/11_sample_2022.py $RD/scripts/12_smoke_check_6b.py
LABELS=()
IFS=';' read -ra RUNS <<< "$SAMPLE_RUNS"
for run in "${RUNS[@]}"; do
  read -ra ARGS <<< "$run"; LAB=${ARGS[0]}; LABELS+=("$LAB")
  echo "==== sampling $LAB: ${ARGS[*]:1}  $(date -Is)"
  srun --ntasks=8 --ntasks-per-node=8 --gpus-per-task=1 --cpus-per-task=7 --cpu-bind=none \
      bash $C/run.sh python $RD/scripts/11_sample_2022.py $TAG "${ARGS[@]}" 2>&1 | grep -v '^ic|'
  n=$(find $RD/inference/$TAG/$LAB -name "samples_r*.npy" | wc -l)
  [ "$n" -ge 1 ] || { echo "no output for $LAB"; exit 1; }
  echo "$LAB: $n rank files"
done
if [ "${CHECK:-1}" = "1" ]; then
  echo "==== scoring ${LABELS[*]}  $(date -Is)"
  srun --ntasks=1 --cpus-per-task=7 --exact bash $C/run.sh python $RD/scripts/12_smoke_check_6b.py $TAG "${LABELS[@]}" 2>&1 | grep -v '^ic|'
fi
echo "sample_6b.sbatch: finished $(date -Is)"
echo "cost: sacct -j $SLURM_JOB_ID -X --format=JobID,Elapsed,ElapsedRaw   (GPU-h = ElapsedRaw/3600 x 8 / 2)"
