#!/bin/bash
# =====================================================================================
# train_det.sbatch -- deterministic anemoi downscaler, walps256 July 2019 debug run (step 4)
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/slurm/train_det.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907 && sbatch slurm/train_det.sbatch det_x_perfect      (or det_x_parent)
#         data from a squashfs: sbatch slurm/train_det.sbatch det_x_perfect_sqsh <file.sqsh>:/walps256_sqsh:image-src=/
#
# WHAT HAPPENS (the training cycle)
#  1. this script sets the environment (shims, patch bind, seed, mlflow file store) and records
#     provenance (commits, venv, md5 of config + side files) in output/<run_tag>/provenance_<jobid>.txt
#  2. srun -> containers/run.sh -> `anemoi-training train --config-dir=configs --config-name=$CFG`
#       anemoi/training/commands/train.py  -> Hydra composes configs/$CFG.yaml
#       anemoi/training/train/train.py     -> AnemoiTrainer(config).train()
#         .graph_data      loads graphs/walps256_hidden10km.pt          (hardware.files.graph)
#         .datamodule      opens the 3 zipped zarrs, reads zarr stats + residual stats .npy
#         .truncation_data loads interp_x_to_y.npz -> model.A_down     (hardware.files.truncation)
#         .model           GraphDiffusionDownscaler(training.model_task) with AnemoiDownscalingModelEncProcDec
#         pl.Trainer.fit   training_step/validation_step = downscaler.py _step()
#  3. outputs (output/<run_tag>/):
#       checkpoint/<run_id>/{last.ckpt, inference-last.ckpt, anemoi-by_epoch-*.ckpt}
#       (mlflow) $RD/mlflow/<exp_id>/<run_id>/metrics/<name>  shared store, see scripts/mlflow_dashboard.sh
#       perf.csv (+ .summary.json)  speed / memory from pyshims/det_callbacks.py
#       hydra/.hydra/config.yaml    the fully composed config actually used
#  stdout/stderr: logs/train_<cfg>_<jobid>.out
# Resources: 1 GCD (= 1/2 MI250X), 7 CPU cores, 60 GB host RAM, dev-g max 3 h.
# =====================================================================================
#SBATCH --job-name=det_w256
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/logs/train_%x_%j.out

set -euo pipefail
CFG=${1:-det_x_perfect}
DATA_BIND=${2:-}      # optional extra container mount, e.g. a squashfs with the zarrs: <file.sqsh>:/walps256_sqsh:image-src=/
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
TAG=$(grep -E "^run_tag:" $RD/configs/$CFG.yaml | awk '{print $2}')
OUT=$RD/output/$TAG
mkdir -p $OUT

# --- environment (all documented in docs/DECISIONS.md) ---
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}   # icecream shim, apex stub, PerfMonitor callback
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py${DATA_BIND:+,$DATA_BIND}   # 1-line Zip.clone fix (+ optional data mount)
export ANEMOI_BASE_SEED=42                 # fixed seed (anemoi needs ANEMOI_BASE_SEED or SLURM_JOB_ID)
export MLFLOW_ALLOW_FILE_STORE=true        # mlflow 3.x refuses the plain file store otherwise
export HYDRA_FULL_ERROR=1

# --- provenance ---
P=$OUT/provenance_${SLURM_JOB_ID}.txt
{
  echo "date: $(date -Is)  job: $SLURM_JOB_ID  node: $(hostname)  cfg: $CFG  run_tag: $TAG"
  echo "venv: $(readlink -f $C/anemoi-venv.sqsh)"
  echo "extra binds: $ANEMOI_EXTRA_BINDS"
  cat $C/build_20261125/commits.txt 2>/dev/null || true
  md5sum $RD/configs/*.yaml $RD/pyshims/*.py $RD/pyshims/apex/__init__.py $RD/patches/anemoi_datasets_xy.py
  md5sum /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/side/sub_walps256/{interp_x_to_y.npz,residual_stats_*_train201907.npy}
  md5sum /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/graphs/walps256_hidden10km.pt
} > $P 2>&1

# --- live dashboard hint (docs/training_cycle_map.md section 7) ---
echo "LIVE DASHBOARD: from your PC  ssh -L 5111:localhost:5111 adriaens@lumi-uan01.csc.fi"
echo "                on that node  bash $RD/scripts/mlflow_dashboard.sh   then open http://localhost:5111"
echo "                (experiment walps256_det_201907, run name $TAG; shared store $RD/mlflow)"

cd $RD
srun --cpu-bind=none bash $C/run.sh anemoi-training train \
    --config-dir=$RD/configs --config-name=$CFG \
    hydra.run.dir=$OUT/hydra
echo "train_det.sbatch: finished $(date -Is)"
