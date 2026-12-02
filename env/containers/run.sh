#!/bin/bash
# =============================================================================
# run.sh  --  run a command in the LUMI PyTorch ROCm image with the anemoi venv
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/containers/run.sh
#
# Usage:   run.sh <command> [args...]
#          e.g. srun bash run.sh anemoi-training train --config-name=...
#               bash run.sh python -c "import anemoi.training"
# Env overrides:
#   ANEMOI_VENV         squashfs to mount at /user-software (default containers/anemoi-venv.sqsh)
#   ANEMOI_SIF          base image (default: the pytorch v2.7.1 / rocm 6.2.4 / py3.12 image)
#   ANEMOI_EXTRA_BINDS  extra -B binds, e.g. a writable anemoi-core checkout for debugging:
#                       ANEMOI_EXTRA_BINDS=$PWD/anemoi-core:/user-software/src/anemoi-core
# What it sets inside the container
#   - binds /scratch, /project, /flash of project_465003133 (not visible otherwise; /pfs is)
#   - activates /user-software (the venv)
#   - MIOpen user DB + cache in node-local /tmp, per job (avoids lock contention on Lustre)
#   - Triton cache in /tmp per job (keeps $HOME quota and Lustre metadata free)
#   - NO allocator setting by default: expandable_segments:True (the anemoi-docs fragmentation
#     setting) is NOT supported by torch 2.7.1 on ROCm 6.2 (warning "expandable_segments not
#     supported on this platform", smoke job 24022719). Set PYTORCH_HIP_ALLOC_CONF yourself if
#     needed (e.g. garbage_collection_threshold:0.8,max_split_size_mb:512).
#   - OMP_NUM_THREADS = SLURM_CPUS_PER_TASK (or 1), unless already set
# Data, configs, graphs, checkpoints and logs are NOT in the container: use
#   /scratch/project_465003133/adriaens/ANEMOI_downscaling/{datasets,training_pilot}.
# Multi-node RCCL settings (NCCL_SOCKET_IFNAME=hsn0..3, NCCL_NET_GDR_LEVEL=PHB) come from the image.
# =============================================================================
set -euo pipefail
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/env/containers
SIF=${ANEMOI_SIF:-/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif}
VENV=$(readlink -f "${ANEMOI_VENV:-$C/anemoi-venv.sqsh}")
[ -f "$VENV" ] || { echo "run.sh: venv squashfs not found: $VENV" >&2; exit 1; }
BINDS=/scratch/project_465003133,/project/project_465003133,/flash/project_465003133
EXTRA=()
[ -n "${ANEMOI_EXTRA_BINDS:-}" ] && EXTRA=(-B "$ANEMOI_EXTRA_BINDS")
exec singularity exec -B "$BINDS" -B "$VENV:/user-software:image-src=/" "${EXTRA[@]}" "$SIF" bash -c '
  $WITH_CONDA
  source /user-software/bin/activate
  JOB=${SLURM_JOB_ID:-login$$}
  export MIOPEN_USER_DB_PATH=/tmp/${USER}-miopen-${JOB}
  export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/${USER}-triton-${JOB}}
  mkdir -p "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR"
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
  export MPLCONFIGDIR=/tmp/${USER}-mpl-${JOB}
  exec "$@"' bash "$@"
