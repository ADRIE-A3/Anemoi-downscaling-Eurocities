#!/bin/bash
# =====================================================================================
# 10_pack_zarr_squashfs.sh -- test b: pack the walps256 July-2019 zarrs (1-hour chunks) into ONE squashfs file
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/10_pack_zarr_squashfs.sh
# Run  : bash 10_pack_zarr_squashfs.sh          (login node, ~1-2 min)
# WHAT IT DOES
#   1. mksquashfs /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/zarr  ->  /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/walps256_zarr_201907.sqsh
#      -noI -noD -noF -noX : no extra compression (zarr chunks are already compressed; re-compressing costs CPU
#      at every read for ~no gain); -no-xattrs : skip Lustre attributes (the 'lustre.lov' warnings seen before).
#      The original zarr folder is NOT touched (3,117 files stay until we decide to remove them).
#   2. CHECK: mounts the .sqsh in the container at /walps256_sqsh and compares every array of the 4 zarrs
#      (data, dates, lat/lon, statistics) with the original, bit for bit (np.array_equal).
# HOW IT IS USED BY TRAINING
#   the container mounts it with  -B /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/walps256_zarr_201907.sqsh:/walps256_sqsh:image-src=/
#   (passed via ANEMOI_EXTRA_BINDS, see slurm/train_det.sbatch 2nd argument) and the config
#   configs/det_x_perfect_sqsh.yaml sets hardware.paths.data: /walps256_sqsh
# =====================================================================================
set -euo pipefail
SRC=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/zarr
OUT=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/walps256_zarr_201907.sqsh
[ -f $OUT ] && { echo "$OUT exists, not rebuilt"; } || \
  /usr/bin/time -f "mksquashfs wall %e s" mksquashfs $SRC $OUT -noI -noD -noF -noX -no-xattrs -no-progress -quiet
ls -la $OUT
cat > $HOME/check_sqsh_tmp.py <<'EOF'
import numpy as np
from anemoi.datasets import open_dataset
ok = True
for k in ["y", "x-perfect", "x-parent", "f"]:
    a = open_dataset("/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256/data/zarr/eurocities-%s-walps256-201907.zarr" % k)
    b = open_dataset("/walps256_sqsh/eurocities-%s-walps256-201907.zarr" % k)
    same = (np.array_equal(a[:], b[:]) and np.array_equal(a.dates, b.dates) and np.array_equal(a.latitudes, b.latitudes)
            and np.array_equal(a.longitudes, b.longitudes) and all(np.array_equal(a.statistics[s], b.statistics[s]) for s in a.statistics))
    print("CHECK %-10s shape %s identical: %s" % (k, a.shape, same)); ok &= same
print("ALL IDENTICAL" if ok else "MISMATCH")
EOF
ANEMOI_EXTRA_BINDS=$OUT:/walps256_sqsh:image-src=/ bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python $HOME/check_sqsh_tmp.py 2>&1 | grep -E "CHECK|IDENTICAL|MISMATCH|Error"
rm -f $HOME/check_sqsh_tmp.py
