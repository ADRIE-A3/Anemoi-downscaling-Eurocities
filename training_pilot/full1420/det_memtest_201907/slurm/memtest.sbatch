#!/bin/bash
# =====================================================================================
# memtest.sbatch -- 4c: full-domain (1420x1420) memory + speed test, ~10 training steps per variant
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/slurm/memtest.sbatch
# Submit: cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907 && sbatch slurm/memtest.sbatch                       (all 4 variants, default)
#         sbatch slurm/memtest.sbatch "g2_c1:2:1 g4_c1:4:1"           (choose variants: name:GPUs:chunks)
# Needs : /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/full1420_zarr_201907.sqsh + data/side/interp_x_to_y.npz (transfer from Hortense, other thread)
# STEPS
#   0a scripts/00_check_inputs.py   -> stops the job if any input check fails
#   0b scripts/01_build_graph_full.py (only if graphs/full1420_hidden10km.pt is missing; CPU, minutes)
#   1  for each variant: anemoi-training train with memtest_full.yaml, 2 warm-up + 10 measured steps
#        g1_c1  1 GCD, encoder/decoder in 1 chunk    -> does one full sample fit on one GCD at all? (OOM expected)
#        g1_c8  1 GCD, encoder/decoder in 8 chunks   -> does chunking make it fit, and how much slower?
#        g2_c1  model split over 2 GCDs (num_gpus_per_model=2)  -> sharding cost / memory per GCD
#        g4_c1  model split over 4 GCDs (num_gpus_per_model=4)
#      a variant that fails (e.g. out of memory) is recorded and the next one still runs
#   2  scripts/02_summarise.py -> docs/memtest_summary.md + .json (s/step, data wait, peak memory per GCD,
#      GCD-seconds per sample, projected training cost)
# Live: MLflow dashboard (scripts/mlflow_dashboard.sh of det_201907), experiment full1420_memtest_201907
# =====================================================================================
#SBATCH --job-name=memtest_full
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=7
#SBATCH --mem=240G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/logs/memtest_%j.out
set -uo pipefail                      # no -e: a failing variant must not stop the others
VARIANTS=${1:-"g1_c1:1:1 g1_c8:1:8 g2_c1:2:1 g4_c1:4:1"}
MT=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907; RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907; C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
SQSH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/full1420_zarr_201907.sqsh
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}       # icecream shim, apex stub, PerfMonitor
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$SQSH:/full1420_sqsh:image-src=/
export ANEMOI_BASE_SEED=42 MLFLOW_ALLOW_FILE_STORE=true HYDRA_FULL_ERROR=1
echo "memtest start $(date -Is) job $SLURM_JOB_ID node $(hostname) variants: $VARIANTS"
echo "LIVE DASHBOARD: experiment full1420_memtest_201907 in $RD/mlflow (see det_201907/docs/training_cycle_map.md section 7)"
{ echo "job $SLURM_JOB_ID $(date -Is) $(hostname)"; echo "venv $(readlink -f $C/anemoi-venv.sqsh)"; echo "binds $ANEMOI_EXTRA_BINDS";
   md5sum $MT/configs/*.yaml $RD/pyshims/det_callbacks.py; ls -la $SQSH; } > $MT/logs/provenance_$SLURM_JOB_ID.txt 2>&1

cd $MT/scripts
srun --ntasks=1 --cpus-per-task=7 --exact bash $C/run.sh python 00_check_inputs.py || { echo "input checks FAILED -> stop"; exit 1; }
# Graph is (re)built unless its summary JSON says all checks passed (the summary is written only after the checks,
# so a half-written or unchecked .pt - like the cuda-tensor one from job 24048299 - is rebuilt and overwritten).
if ! grep -q '"all_checks_pass": true' /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/graphs/full1420_hidden10km_summary.json 2>/dev/null; then
  echo "building graph $(date -Is)"
  srun --ntasks=1 --cpus-per-task=7 --gpus=1 --exact bash $C/run.sh python 01_build_graph_full.py || { echo "graph build FAILED -> stop"; exit 1; }
fi

cd $MT
for V in $VARIANTS; do
  # variant spec name:GCDs:chunks[:strategy[:alloc[:dp[:extra]]]]  GCDs = GCDs per model (one sample split over them);
  # extra (round 4) = comma-separated hydra overrides, e.g. model.num_channels=1024,model.processor.num_layers=16
  # strategy = heads (default, as in step 4) | edges;
  # alloc = x -> PYTORCH_HIP_ALLOC_CONF=expandable_segments:True (less fragmentation). Added 2026-11-26 for round 2:
  # in the "heads" path anemoi calls attention_block(num_chunks=1) (block.py ~733), so num_chunks only acts with "edges".
  # dp = data-parallel copies (default 1; added for round 3): srun starts G*dp tasks, each copy trains on its own sample.
  IFS=: read NAME G CH STRAT ALLOC DP EXTRA <<< "$V"; STRAT=${STRAT:-heads}; ALLOC=${ALLOC:-default}; DP=${DP:-1}; NT=$(( G * DP ))
  EXTRA_ARGS=${EXTRA//,/ }
  if [ "$ALLOC" = x ]; then export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  else unset PYTORCH_HIP_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF; fi   # run.sh has no --cleanenv -> reaches the container
  OUT=$MT/output/$NAME; mkdir -p $OUT; T0=$(date +%s)
  echo "=== variant $NAME: $G GCD(s), encoder/decoder chunks $CH, strategy $STRAT, alloc $ALLOC, data-parallel $DP ($NT tasks), extra [${EXTRA_ARGS}], start $(date -Is)"
  # DECISION: 900 s per variant (was 1500). A hung multi-GPU variant (one rank dead, the others waiting)
  # is killed after 15 min, so even 4 hangs (60 min) + checks + graph fit the 1:30 h limit.
  timeout 900 srun --ntasks=$NT --ntasks-per-node=$NT --gpus=$NT --cpus-per-task=7 --cpu-bind=none --exact \
    bash $C/run.sh anemoi-training train --config-dir=$MT/configs --config-name=memtest_full \
      run_tag=$NAME hardware.num_gpus_per_model=$G hardware.num_gpus_per_node=$NT \
      model.encoder.num_chunks=$CH model.decoder.num_chunks=$CH \
      model.encoder.shard_strategy=$STRAT model.decoder.shard_strategy=$STRAT $EXTRA_ARGS hydra.run.dir=$OUT/hydra \
      > $OUT/train.log 2>&1
  RC=$?
  OOM=$(grep -c -i -E "out of memory|OutOfMemoryError|HIP error: out of memory" $OUT/train.log)
  echo "{\"variant\": \"$NAME\", \"gpus\": $G, \"chunks\": $CH, \"strategy\": \"$STRAT\", \"alloc\": \"$ALLOC\", \"dp\": $DP, \"exit_code\": $RC, \"oom_lines\": $OOM, \"wall_s\": $(( $(date +%s) - T0 ))}" > $OUT/status.json
  echo "=== variant $NAME done: exit $RC, OOM lines $OOM, $(( $(date +%s) - T0 )) s"
done
MEMTEST_SUMMARY_TAG=_$SLURM_JOB_ID bash $C/run.sh python $MT/scripts/02_summarise.py $VARIANTS
echo "memtest end $(date -Is)"
