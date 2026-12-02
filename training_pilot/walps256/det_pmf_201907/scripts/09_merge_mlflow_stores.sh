#!/bin/bash
# =====================================================================================
# 09_merge_mlflow_stores.sh -- move the per-run mlflow stores into ONE shared store (done once, 2026-11-25)
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/09_merge_mlflow_stores.sh
# Why  : the first two runs each wrote their own mlflow file store (output/<tag>/logs/mlflow/), so the
#        mlflow dashboard could show only one at a time. From now on every run of det_201907 logs to
#        /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/mlflow/  (hardware.paths.logs.mlflow in configs/det_x_perfect.yaml).
# What : 1. moves experiment 139959293548001646 (x_perfect, run 8958cdc4...) to mlflow/
#        2. moves run 4762886a... (x_parent) into that same experiment and rewrites experiment_id/artifact_uri
#           in its meta.yaml (mlflow reads those paths)
#        3. rewrites the paths in the moved meta.yaml files; leaves MLFLOW_MOVED.txt at the old place
#        MOVE, not copy: each run is ~555 small files and LUMI scratch is near its file-count limit.
#        Undo: move the folders back and run the same sed in reverse.
# =====================================================================================
set -euo pipefail
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907
EXP=139959293548001646
OLD_PF=$RD/output/x_perfect/logs/mlflow
OLD_PA=$RD/output/x_parent/logs/mlflow
NEW=$RD/mlflow
mkdir -p $NEW
[ -d $NEW/$EXP ] && { echo "already merged ($NEW/$EXP exists)"; exit 0; }
mv $OLD_PF/$EXP $NEW/$EXP
sed -i "s#$OLD_PF#$NEW#g" $NEW/$EXP/meta.yaml $NEW/$EXP/8958cdc4756a457e883f3cd3becbe965/meta.yaml
mv $OLD_PA/249194815547546425/4762886a81c44fc7949bc6ef95fcdc36 $NEW/$EXP/
sed -i -e "s#$OLD_PA/249194815547546425#$NEW/$EXP#g" -e "s#experiment_id: '249194815547546425'#experiment_id: '$EXP'#" \
    $NEW/$EXP/4762886a81c44fc7949bc6ef95fcdc36/meta.yaml
for d in $OLD_PF $OLD_PA; do
  echo "mlflow runs of this folder were moved on $(date -Is) to $NEW/$EXP (scripts/09_merge_mlflow_stores.sh)" > $(dirname $d)/MLFLOW_MOVED.txt
done
grep -H -E "experiment_id|artifact_uri|artifact_location|run_name" $NEW/$EXP/meta.yaml $NEW/$EXP/*/meta.yaml
