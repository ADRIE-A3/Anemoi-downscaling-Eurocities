#!/bin/bash
# =====================================================================================
# 05_run_inference.sh -- downscale held-out hours with anemoi-inference (feat/downscaling-core-lam)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/05_run_inference.sh
# Usage: bash 05_run_inference.sh <run_tag> <checkpoint.ckpt> <device cpu|cuda> [start] [end_exclusive] [out_name]
#        e.g. bash 05_run_inference.sh x_perfect output/x_perfect/checkpoint/<run_id>/inference-last.ckpt cuda
#        (on a GPU node: inside slurm/infer_det.sbatch)
# WHAT IT DOES
#   1. writes the run config inference/<run_tag>/<out_name>.yaml (kept, so you see exactly what ran):
#        checkpoint      : the INFERENCE checkpoint (inference-*.ckpt = pickled model + metadata,
#                          written by diagnostics/callbacks/checkpoint.py:192-194)
#        runner downscaling: time_step 1h, hres_zarr = f zarr (constant + dynamic hres forcings;
#                          earthkit computes cos/sin julian day, local time, lat/lon, insolation)
#        input dataset   : the x zarr of this run_tag (12.5 km input); the runner selects the hour
#        date/end_date   : held-out hours (default 2019-07-26T00 .. 2019-08-01T00 = 145 h)
#        output netcdf   : inference/<run_tag>/<out_name>.nc on the 256x256 grid
#   2. runs `anemoi-inference run <yaml>` in the container (shims + patch + seed as for training),
#      through scripts/anemoi_inference_compat.py (one import-path alias, see that file).
#   The model's predict_step uses inference_defaults from the checkpoint: 1 Heun step sigma 5e5 -> 0
#   = deterministic output D(x) (see configs/det_x_perfect.yaml, model.model.diffusion).
# =====================================================================================
set -euo pipefail
TAG=$1; DEV=$3
CKPT=$2; [[ $CKPT = /* ]] || CKPT=$PWD/$CKPT   # keep the /scratch path (readlink -f gives /pfs/..., not bound in the container)
START=${4:-2019-07-26T00:00:00}; END=${5:-2019-08-01T01:00:00}; NAME=${6:-heldout_201907}
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907; C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers; DATA=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/zarr
case $TAG in
  x_perfect|dryrun_cpu) X=eurocities-x-perfect-walps256-201907.zarr ;;
  x_parent) X=eurocities-x-parent-walps256-201907.zarr ;;
  *) echo "unknown run_tag $TAG"; exit 1 ;;
esac
OUTD=$RD/inference/$TAG; mkdir -p $OUTD
Y=$OUTD/$NAME.yaml
cat > $Y <<EOF
# written by scripts/05_run_inference.sh on $(date -Is)
checkpoint: $CKPT
date: $START
end_date: $END
lead_time: 145h
runner:
  downscaling:
    time_step: 1h
    hres_zarr: $DATA/eurocities-f-walps256-201907.zarr
input:
  dataset: $DATA/$X
output:
  netcdf:
    path: $OUTD/$NAME.nc
device: $DEV
write_initial_state: false
allow_nans: false
verbosity: 1
EOF
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py
export ANEMOI_BASE_SEED=42 MLFLOW_ALLOW_FILE_STORE=true
rm -f $OUTD/$NAME.nc
/usr/bin/time -v bash $C/run.sh python $RD/scripts/anemoi_inference_compat.py run $Y 2>&1 | tee $OUTD/$NAME.log | grep -v -E "^ic\|" | tail -n 60
ls -la $OUTD/$NAME.nc
