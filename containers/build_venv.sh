#!/bin/bash
# =============================================================================
# build_venv.sh  --  anemoi training/inference venv for LUMI-G (plan step 3)
# Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/build_venv.sh
#
# What it does
#   1. Clones anemoi-core and anemoi-inference and checks out PINNED COMMITS (D20).
#   2. Inside the LUMI PyTorch ROCm base image, creates a venv AT /user-software
#      (the build dir is bound there, so every path inside the venv is already the
#      runtime path) with --system-site-packages: torch, ROCm, RCCL + Slingshot
#      plugin and Triton come from the image, unchanged.
#   3. pip-installs, editable (monorepo): anemoi-core graphs/models/training and
#      anemoi-inference, plus anemoi-datasets 0.5.50 and zarr 2.18.7, with a
#      constraints file that freezes the image's torch stack, so pip can never
#      replace it (e.g. by a CUDA wheel).
#   4. Records base-image freeze, venv freeze, pip check and versions; runs the
#      CPU import check (tests/import_check.py), which also opens the walps256 zarrs.
#   5. Packs the venv into ONE squashfs file (LUMI scratch is near its file limit),
#      re-runs the import check from the squashfs, then deletes the unpacked venv.
#
# Decisions embedded
#   - Base image lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
#     (Python 3.12.11, torch 2.7.1+rocm6.2.4, triton 3.3.0); ds-collab needs Python <3.13.
#   - numpy<2: ds-collab graphs and training pin it (image has numpy 2.2.6; the venv shadows it).
#   - zarr 2.18.7 (needs numcodecs <0.16): anemoi-datasets 0.5.50 needs zarr v2; same
#     versions as the Hortense env that built the zarrs. The image's zarr 3.1.1 is shadowed.
#   - Commit hashes, never branch names. Override with env CORE_SHA / INF_SHA.
#   - Source trees live inside the squashfs (/user-software/src); for debugging a
#     writable checkout can be bound over them (see run.sh, ANEMOI_EXTRA_BINDS).
#
# Usage (LUMI login node, ~15-30 min):   bash build_venv.sh [TAG]      TAG default YYYYMMDD
# Outputs in containers/:
#   anemoi-venv-<TAG>.sqsh                     the venv (mounted at /user-software)
#   anemoi-venv.sqsh -> anemoi-venv-<TAG>.sqsh symlink used by run.sh (only set if absent)
#   build_<TAG>/{build.log, commits.txt, constraints.txt, base_image_freeze.txt,
#                freeze.txt, venv_only_freeze.txt, pip_check.txt, import_check*.json}
# =============================================================================
set -euo pipefail
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
SIF=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CORE_SHA=${CORE_SHA:-8e465e5ff937a84d80fcb5ae47421866a44807ed}   # anemoi-core ds-collab head, 2026-09-29
INF_SHA=${INF_SHA:-5b3f9cbbd602c7be424bfbccf0c14a15ea9a0ab8}     # anemoi-inference feat/downscaling-core-lam head, 2026-11-18
TAG=${1:-$(date +%Y%m%d)}
OUT=$C/build_$TAG
V=$OUT/venv
SQ=$C/anemoi-venv-$TAG.sqsh
BINDS=/scratch/project_465003133,/project/project_465003133,/flash/project_465003133

if [ -e "$SQ" ] || [ -e "$V" ]; then echo "ERROR: $SQ or $V already exists; choose another TAG" >&2; exit 1; fi
mkdir -p "$V/src"
exec > >(tee -a "$OUT/build.log") 2>&1
echo "== build_venv.sh TAG=$TAG start $(date -Is) on $(hostname)"
echo "SIF=$(readlink -f $SIF)"

# ---- 1. sources at pinned commits
git clone -q https://github.com/ecmwf/anemoi-core.git      "$V/src/anemoi-core"
git -C "$V/src/anemoi-core" checkout -q "$CORE_SHA"
git clone -q https://github.com/ecmwf/anemoi-inference.git "$V/src/anemoi-inference"
git -C "$V/src/anemoi-inference" checkout -q "$INF_SHA"
{ echo "image  $(readlink -f $SIF)"
  echo "anemoi-core      $(git -C $V/src/anemoi-core rev-parse HEAD)  (ds-collab)  $(git -C $V/src/anemoi-core log -1 --format=%cI)"
  echo "anemoi-inference $(git -C $V/src/anemoi-inference rev-parse HEAD)  (feat/downscaling-core-lam)  $(git -C $V/src/anemoi-inference log -1 --format=%cI)"
} | tee "$OUT/commits.txt"

# ---- 2-4. venv + install, inside the image
singularity exec -B "$V:/user-software" -B "$OUT:/build" -B "$C/tests:/tests" -B "$BINDS" "$SIF" bash -s <<'EOF'
set -euo pipefail
$WITH_CONDA
python -m venv --system-site-packages /user-software
source /user-software/bin/activate
export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip list --format=freeze > /build/base_image_freeze.txt
grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton-rocm)==' /build/base_image_freeze.txt > /build/constraints.txt
printf 'numpy<2\nzarr==2.18.7\nanemoi-datasets==0.5.50\n' >> /build/constraints.txt
echo "-- constraints:"; cat /build/constraints.txt
cd /user-software/src
python -m pip install -c /build/constraints.txt \
    -e ./anemoi-core/graphs -e ./anemoi-core/models -e ./anemoi-core/training \
    -e ./anemoi-inference \
    "anemoi-datasets==0.5.50" "zarr==2.18.7" "numpy<2"
python -m pip check > /build/pip_check.txt 2>&1 || true
echo "-- pip check:"; cat /build/pip_check.txt
python -m pip freeze > /build/freeze.txt
python -m pip list --path /user-software/lib/python3.12/site-packages --format=freeze > /build/venv_only_freeze.txt
python /tests/import_check.py --out /build/import_check_unpacked.json
EOF

# ---- 5. squashfs, re-test from the squashfs, then remove the unpacked venv
mksquashfs "$V" "$SQ" -no-xattrs -processors 4 -quiet
ls -la "$SQ"
ANEMOI_VENV="$SQ" bash "$C/run.sh" python "$C/tests/import_check.py" --out "$OUT/import_check_sqsh.json"
echo "import check from squashfs passed; removing unpacked venv $V"
rm -rf "$V"
[ -e "$C/anemoi-venv.sqsh" ] || ln -s "$(basename $SQ)" "$C/anemoi-venv.sqsh"
echo "anemoi-venv.sqsh -> $(readlink $C/anemoi-venv.sqsh)"
echo "== done $(date -Is)"
