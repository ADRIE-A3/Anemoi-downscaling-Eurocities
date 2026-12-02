#!/bin/bash
# =====================================================================================
# build_mlflow_ui_venv.sh -- small venv ONLY for the MLflow dashboard (mlflow ui)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/build_mlflow_ui_venv.sh      Output: /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv.sqsh (venv packed into 1 file) + mlflow_ui_venv_freeze.txt
# Why  : the training venv (containers/anemoi-venv.sqsh) has mlflow-skinny 3.18.0 = client only (no server,
#        no web UI). `mlflow ui` needs the full mlflow package (+ sqlalchemy, alembic, graphene, gunicorn, huey).
#        D20: the training venv is not changed -> separate venv, used only by det_201907/scripts/mlflow_dashboard.sh.
# How  : venv created INSIDE the LUMI pytorch image (python 3.12) with --system-site-packages, so numpy/pandas/
#        flask etc. come from the image and pip only adds the missing parts. mlflow pinned to 3.18.0 = the version
#        that writes the training logs.
# =====================================================================================
set -euo pipefail
T=/scratch/project_465003133/adriaens/ANEMOI_downscaling/tools; SIF=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
mkdir -p $T
singularity exec -B /scratch/project_465003133 $SIF bash -c '
  $WITH_CONDA
  python -m venv --system-site-packages /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv
  source /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv/bin/activate
  pip install --no-cache-dir "mlflow==3.18.0"
  pip freeze > /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/mlflow_ui_venv_freeze.txt
  python -c "import mlflow, sqlalchemy; print(\"OK mlflow\", mlflow.__version__, \"sqlalchemy\", sqlalchemy.__version__)"
'
echo "files in venv: $(find $T/mlflow_ui_venv | wc -l)"
# pack into ONE file (LUMI scratch file-count quota), check it, then remove the ~9,000 unpacked files
mksquashfs $T/mlflow_ui_venv $T/mlflow_ui_venv.sqsh -no-progress -quiet -no-xattrs
singularity exec -B $T/mlflow_ui_venv.sqsh:/mlflow-ui:image-src=/ $SIF bash -c '$WITH_CONDA; /mlflow-ui/bin/python -c "import mlflow.server; print(\"sqsh OK\")"'
rm -rf $T/mlflow_ui_venv
echo BUILD_DONE
