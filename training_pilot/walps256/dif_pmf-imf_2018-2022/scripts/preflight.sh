#!/bin/bash
# preflight.sh -- run scripts/00_preflight.py on a LOGIN node, inside the container, with the squashfs mounted.
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/preflight.sh
# Usage: bash scripts/preflight.sh <cfg> [--full-md5]      e.g. bash scripts/preflight.sh diff6b_x_parent
# The mount here is the Lustre-backed image (slow for bulk reads, fine for these metadata checks, ~1 min).
# Report: printed, and saved as docs/preflight_<cfg>_<date>.txt
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling
export PYTHONPATH=$RD/pyshims OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ANEMOI_EXTRA_BINDS=$R/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh:/walps256_sqsh:image-src=/
REP=$RD/docs/preflight_${1}_$(date +%Y%m%d_%H%M).txt
bash $R/containers/run.sh python $RD/scripts/00_preflight.py "$@" 2>&1 | grep -v '^ic|' | tee $REP
