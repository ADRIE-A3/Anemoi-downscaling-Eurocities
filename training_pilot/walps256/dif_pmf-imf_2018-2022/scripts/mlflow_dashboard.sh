#!/bin/bash
# =====================================================================================
# mlflow_dashboard.sh -- live MLflow dashboard for the step-6 runs (period_2018-2022; copied from det_201907, as in the ECMWF course,
#                        2026-ml-destine-training/5-Anemoi/configs/README.md "Logging")
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/mlflow_dashboard.sh
# HOW TO USE (from your PC, e.g. PowerShell or VS Code terminal)
#   1. Log in to ONE fixed login node and forward a port (the server and the tunnel must be on the same node):
#        ssh -i C:/Users/leoadria/.ssh/id_rsa_lumi_ssh -L 5111:localhost:5111 adriaens@lumi-uan01.csc.fi   (uan01..uan04; pick one)
#   2. On that node:
#        bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/mlflow_dashboard.sh            # foreground; Ctrl-C stops it
#        bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/mlflow_dashboard.sh 5111 bg    # background; prints the PID to stop it later
#   3. In your browser: http://localhost:5111  -> experiment "walps256_diff_2018-2022" -> tick runs -> Compare.
#      Refresh during training: the training job appends to the same files every 10 steps.
#   If port 5111 is taken on that node (another user), use another, e.g. 5123, in BOTH step 1 and step 2.
# WHAT IT DOES
#   runs `mlflow ui` (full mlflow 3.18.0 from tools/mlflow_ui_venv.sqsh, NOT the training venv, which only has
#   the mlflow-skinny client) in the LUMI pytorch image on the shared store /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/mlflow/
#   (all step-6 runs log there: hardware.paths.logs.mlflow), bound to 127.0.0.1 only, so it is only
#   reachable through your own ssh tunnel. MLFLOW_ALLOW_FILE_STORE=true is needed for mlflow 3.x.
# =====================================================================================
set -euo pipefail
PORT=${1:-5111}; MODE=${2:-fg}
STORE=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/mlflow
if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":$PORT "; then
  echo "port $PORT is already in use on $(hostname); choose another port (also in your ssh -L)"; exit 1
fi
echo "node: $(hostname)  store: $STORE  port: $PORT"
echo "tunnel from your PC:  ssh -L $PORT:localhost:$PORT adriaens@lumi-$(hostname).csc.fi"
echo "then open:            http://localhost:$PORT   (the server needs ~1 min to start)"
export MLFLOW_ALLOW_FILE_STORE=true
UIV=/scratch/project_465003133/adriaens/ANEMOI_downscaling/env/tools/mlflow_ui_venv.sqsh   # full mlflow 3.18.0 (server + web UI), built by /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/tools/build_mlflow_ui_venv.sh
SIF=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CMD="singularity exec -B /scratch/project_465003133 -B $UIV:/mlflow-ui:image-src=/ $SIF bash -c '\$WITH_CONDA; MLFLOW_ALLOW_FILE_STORE=true exec /mlflow-ui/bin/python -m mlflow ui --backend-store-uri $STORE --host 127.0.0.1 --port $PORT --workers 1'"
if [ "$MODE" = bg ]; then
  LOG=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/mlflow_ui_$(hostname)_$PORT.log
  setsid -f bash -c "exec $CMD" > $LOG 2>&1 < /dev/null
  echo "running in background on $(hostname), log $LOG"
  echo "stop it later ON THIS NODE with:  pkill -u $USER -f \"port $PORT --workers\""
else
  eval exec $CMD
fi
