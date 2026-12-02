#!/bin/bash
# =====================================================================================
# train_6b.sbatch -- step 6b: DIFFUSION anemoi downscaler (Anemoi-D2 recipe), walps256, train 2018-2021 / validate 2022,
#                    1 full LUMI-G node (8 GCDs data parallel), automatic resume from the newest last.ckpt
# Path  : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/slurm/train_6b.sbatch
# v2 2026-11-30: guard against resuming a warm-started run (D6b-11).
# v3 2026-12-01 (6c): env DATA_SQSH (default the v1 image) and EXTRA_SQSH ("image:/mount,...") select/add data images,
#   e.g. DATA_SQSH=$R/datasets/walps256/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix.sqsh
#        EXTRA_SQSH=$R/datasets/walps256/2018-2022_tebfix_x_cityfree/walps256_x_cityfree_2018-2022-tebfix.sqsh:/cityfree_sqsh
# Copy of the 6a launcher (period_2018-2022/slurm/train_6a.sbatch, unchanged there). Changes: folder RD, job/log names,
#   the cost numbers below are the 6a deterministic ones until the smoke test 6b-0 measures the diffusion step (O18).
#
# SUBMIT (one command; normally done for you by slurm/submit_chain.sh, which also chains the jobs):
#   cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
#   sbatch slurm/train_6b.sbatch <cfg> [target_step]
#     <cfg>          diff6b_smoke | diff6b_x_perfect | ...   (configs/<cfg>.yaml)
#     [target_step]  stop when global_step reaches this value (Lightning max_steps). Default: the next
#                    EPOCHS_PER_JOB (env, default 4) epoch boundaries after the current step, capped at the total
#                    (training.lr.iterations). Ending on an epoch boundary keeps the data order clean (D6a-3).
#   Extra Hydra overrides can follow as 3rd, 4th, ... arguments (used by the smoke test only).
#
# RESUME: automatic. If output/<run_tag>/checkpoint/<run_id>/last.ckpt exists, the job passes training.run_id=<run_id>;
#   anemoi then loads that last.ckpt into Lightning trainer.fit(ckpt_path=...) -> weights, optimiser, lr scheduler,
#   global_step and epoch are restored (anemoi train.py:351-366 and :575; details in docs/DECISIONS.md D6a-4).
#   To start a run from scratch: move output/<run_tag>/ away first (the job refuses to mix two run_ids).
#
# WHAT HAPPENS
#  1. stage data: copies walps256_zarr_2018-2022.sqsh (66 GB) into node RAM /tmp (~1 min) and mounts it at
#     /walps256_sqsh. Reading through the Lustre-backed mount is 100-200x slower (D6a-5, job 24073055).
#  2. scripts/00_preflight.py --quick <cfg>: data, statistics period, residual stats, graph, lr arithmetic,
#     config diff vs step 4; any FAIL stops the job before training (costs ~1 min of the node).
#  3. scripts/ckpt_info.py: fresh start or resume; seed = 42 + number of earlier jobs of this run_tag (D6a-6).
#  4. srun: 8 tasks x (1 GCD, 7 CPU cores) -> containers/run.sh anemoi-training train --config-name=<cfg>
#           training.max_steps=<target> [training.run_id=<id>]
#  5. writes output/<run_tag>/provenance_<jobid>.txt (commits, md5s, seed, target, resume source) and
#     appends one line to output/<run_tag>/jobs.tsv (jobid, start/end step, seed, state) for the chain helper.
# OUTPUTS (output/<run_tag>/):
#   checkpoint/<run_id>/{last.ckpt, inference-last.ckpt, anemoi-by_epoch-epoch_XXX-step_XXXXXX.ckpt (all 10 epochs kept),
#                        anemoi-by_time-*.ckpt (1 kept, every 30 min = safety net if the 3 h limit hits mid-epoch)}
#   perf.csv (+ .summary*.json) from pyshims/det_callbacks.py; hydra_<jobid>/.hydra/config.yaml (composed config)
#   mlflow: diff_2018-2022/mlflow/ (experiment walps256_diff_2018-2022, run name = run_tag; same run across jobs)
#   log: logs/train_6b_<jobname>_<jobid>.out
#
# EXPECTED RUN TIME / COST (measured in smoke job 24077174, paper-size model 62.2M, 8 GCDs, batch 1 per GCD):
#   0.435 s/step (2.30 it/s) -> 1 epoch (4,380 steps) ~32 min + ~2 min validation (1,094 batches per GCD at 8.6 it/s)
#   + ~4 min per job for staging, pre-flight and start-up -> 4 epochs per 3 h dev-g job (~2 h 20 min);
#   20 epochs (6b) = 5 jobs, ~12 h of node time.
#   Cost: 8 GCDs = 4 GPU-h per wall hour -> ~48 GPU-h per 20-epoch run (sacct ElapsedRaw x 8 GCDs / 2 = GPU-h, D26).
# PARTITION / LIMITS: dev-g (max 3 h; max 2 submitted jobs per project account, shared with colleagues).
#   For long waits on dev-g: sbatch -p small-g --time=12:00:00 slurm/train_6a.sbatch ... (small-g allows 3 days,
#   but start times can be long; check with `sbatch --test-only -p small-g ...`). Memory: 480 GB host RAM requested
#   (66 GB of it is the RAM copy of the data, ~8 x 10 GB for the 8 training processes).
# =====================================================================================
#SBATCH --job-name=diff6b
#SBATCH --account=project_465003133
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/logs/train_6b_%x_%j.out

set -euo pipefail
trap 'echo "train_6b.sbatch: FAILED at line $LINENO (exit $?): $BASH_COMMAND"' ERR
CFG=${1:?usage: sbatch slurm/train_6b.sbatch <cfg> [target_step] [hydra overrides...]}
TARGET_ARG=${2:-}
shift $(( $# >= 2 ? 2 : $# )) || true
EXTRA_OVR=("$@")
EPJ=${EPOCHS_PER_JOB:-4}   # 4 x ~34 min fits the 3 h dev-g limit with margin (5 would need ~2 h 55 min)
RD=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
R=/scratch/project_465003133/adriaens/ANEMOI_downscaling
C=$R/containers
SQSH=${DATA_SQSH:-$R/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh}   # v3 (6c): env DATA_SQSH = other image (e.g. -tebfix)
export DATA_SQSH=$SQSH
SIDE=$R/datasets/walps256/side
RUN="bash $C/run.sh"
TAG=$(grep -E "^run_tag:" $RD/configs/$CFG.yaml | awk '{print $2}')
OUT=$RD/output/$TAG; mkdir -p $OUT
J=$SLURM_JOB_ID
echo "train_6b.sbatch: job $J cfg $CFG run_tag $TAG node $(hostname) start $(date -Is)"

# ---- 1. stage the data into node RAM (tmpfs); removed when the job ends
LOC=/tmp/$USER-walps256-$J.sqsh
trap 'rm -f $LOC' EXIT
t0=$(date +%s); cp $SQSH $LOC
[ "$(stat -c %s $SQSH)" = "$(stat -c %s $LOC)" ] || { echo "STAGING FAILED: size differs"; exit 1; }
echo "staged data into RAM in $(( $(date +%s) - t0 )) s: $LOC ($(df -h /tmp | tail -1))"

# v3 (6c): EXTRA_SQSH="image:/mount[,image:/mount]" extra images (e.g. the city-free x zarr at /cityfree_sqsh), staged into
# RAM like the main image and bound read-only; config/scripts reach them as /walps256_sqsh/../cityfree_sqsh/<zarr>.
XB=""
IFS=',' read -ra XS <<< "${EXTRA_SQSH:-}"
for e in "${XS[@]}"; do
  [ -n "$e" ] || continue
  img=${e%%:*}; mnt=${e#*:}; loc=/tmp/$USER-$(basename $img .sqsh)-$SLURM_JOB_ID.sqsh
  cp $img $loc; [ "$(stat -c %s $img)" = "$(stat -c %s $loc)" ] || { echo "STAGING FAILED: $img"; exit 1; }
  XB="$XB,$loc:$mnt:image-src=/"; echo "staged extra image $img -> $mnt"
done
trap 'rm -f /tmp/$USER-*-$SLURM_JOB_ID.sqsh $LOC' EXIT
# ---- environment (det_201907 workarounds, docs/DECISIONS.md of det_201907 items 17-22)
export PYTHONPATH=$RD/pyshims${PYTHONPATH:+:$PYTHONPATH}
export ANEMOI_EXTRA_BINDS=$RD/patches/anemoi_datasets_xy.py:/user-software/lib/python3.12/site-packages/anemoi/datasets/usage/gridded/xy.py,$LOC:/walps256_sqsh:image-src=/$XB
export MLFLOW_ALLOW_FILE_STORE=true HYDRA_FULL_ERROR=1
# anemoi-utils TokenAuth (mlflow/auth.py:233-240) creates ~/.config/anemoi/mlflow-token.json = {} at first use without
# locking; when 8 ranks resume at once one rank read it half-written and crashed (smoke job 24077831, D6a-11).
# Create it once here, atomically, ONLY if it is missing or empty (a non-empty token file is never touched).
TOK=$HOME/.config/anemoi/mlflow-token.json
if [ ! -s "$TOK" ]; then mkdir -p "$(dirname "$TOK")"; (umask 077; printf '{}' > "$TOK.tmp.$J") && mv -f "$TOK.tmp.$J" "$TOK"; fi

# ---- 2. pre-flight (quick: no full md5 of the 66 GB image; the .md5 marker and size are checked)
srun --ntasks=1 --cpus-per-task=7 --exact $RUN python $RD/scripts/00_preflight.py --quick $CFG \
    > $OUT/preflight_$J.txt 2>&1 || { tail -30 $OUT/preflight_$J.txt; echo "PRE-FLIGHT FAILED -> stop (see $OUT/preflight_$J.txt)"; exit 1; }
tail -3 $OUT/preflight_$J.txt

# ---- 3. fresh start or resume
# (parsed in the container with --shell: the compute nodes' own python3 must not be relied on, smoke job 24075384)
INFO=$(srun --ntasks=1 --cpus-per-task=7 --exact $RUN python $RD/scripts/ckpt_info.py $TAG --shell 2>/dev/null | tail -1)
echo "ckpt_info (run_id step n_run_dirs): $INFO"
read -r RUN_ID STEP NDIRS <<< "$INFO"
[[ "$STEP" =~ ^[0-9]+$ && "$NDIRS" =~ ^[0-9]+$ ]] || { echo "STOP: could not read the checkpoint state: '$INFO'"; exit 1; }
[ "$NDIRS" -le 1 ] || { echo "STOP: $NDIRS run dirs with last.ckpt under $OUT/checkpoint (refusing to guess which lineage to resume)"; exit 1; }
# v2 (2026-11-30, D6b-11): a warm-started config (non-null hardware.files.warm_start in configs/<cfg>.yaml) must never be
# resumed: anemoi gives the warm-start path priority over the run's own last.ckpt and, with load_weights_only, would reload
# the warm-start weights and restart at step 0. Such runs must fit in one job; a second job is refused here.
if grep -qE '^[[:space:]]+warm_start:[[:space:]]+[^[:space:]#]' $RD/configs/$CFG.yaml && grep -qvE 'warm_start:[[:space:]]+null' <(grep -E '^[[:space:]]+warm_start:' $RD/configs/$CFG.yaml) && [ "$RUN_ID" != "-" ]; then
  echo "STOP: $CFG is warm-started and already has run $RUN_ID (step $STEP); resuming would restart from the warm-start weights (D6b-11)"; exit 1
fi
TOTAL=$(grep -E "^TOTAL_STEPS" $OUT/preflight_$J.txt | awk '{print $2}')   # training.lr.iterations of the composed config
SPE=$(grep -E "^STEPS_PER_EPOCH" $OUT/preflight_$J.txt | awk '{print $2}')   # from the dataset sharding rule (preflight P9)
if [ -n "$TARGET_ARG" ]; then TARGET=$TARGET_ARG
else TARGET=$(( (STEP / SPE + EPJ) * SPE )); [ $TARGET -le $TOTAL ] || TARGET=$TOTAL; fi
[ $STEP -lt $TARGET ] || { echo "nothing to do: global_step $STEP >= target $TARGET"; exit 0; }
NPREV=$(find $OUT -maxdepth 1 -name "provenance_*.txt" | wc -l)   # not `ls | wc` (fails under pipefail when there is none yet)
export ANEMOI_BASE_SEED=$(( 42 + NPREV ))
OVR=(training.max_steps=$TARGET hydra.run.dir=$OUT/hydra_$J)
[ "$RUN_ID" = "-" ] || OVR+=(training.run_id=$RUN_ID)
OVR+=("${EXTRA_OVR[@]}")
echo "run_id ${RUN_ID} (- = fresh start)  step $STEP -> target $TARGET  (steps/epoch $SPE, total $TOTAL)  seed $ANEMOI_BASE_SEED"

# ---- provenance
P=$OUT/provenance_$J.txt
{
  echo "date: $(date -Is)  job: $J  node: $(hostname)  cfg: $CFG  run_tag: $TAG"
  echo "resume_run_id: $RUN_ID  start_step: $STEP  target_step: $TARGET  steps_per_epoch: $SPE  total: $TOTAL  seed: $ANEMOI_BASE_SEED"
  echo "overrides: ${OVR[*]}"
  echo "venv: $(readlink -f $C/anemoi-venv.sqsh)"; cat $C/build_20261125/commits.txt 2>/dev/null || true
  echo "data: $SQSH  md5-marker: $(cat $SQSH.md5)  (staged copy $LOC)  extra: ${EXTRA_SQSH:-none}"
  for e in "${XS[@]}"; do [ -n "$e" ] && echo "extra image ${e%%:*} md5-marker: $(cat ${e%%:*}.md5)"; done
  md5sum $RD/configs/*.yaml $RD/pyshims/*.py $RD/pyshims/apex/__init__.py $RD/patches/anemoi_datasets_xy.py $RD/scripts/*.py $RD/slurm/train_6b.sbatch
  md5sum $SIDE/interp_x_to_y.npz $SIDE/residual_stats_*_train2018-2021.npy $R/training_pilot/walps256/common/graphs/walps256_hidden10km.pt
} > $P 2>&1
printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$J" "$(date -Is)" "$STEP" "$TARGET" "$ANEMOI_BASE_SEED" "started" >> $OUT/jobs.tsv

echo "LIVE DASHBOARD: from your PC  ssh -i C:/Users/leoadria/.ssh/id_rsa_lumi_ssh -L 5111:localhost:5111 adriaens@lumi-uan01.csc.fi"
echo "                on that node  bash $RD/scripts/mlflow_dashboard.sh 5111   then open http://localhost:5111 (experiment walps256_diff_2018-2022)"

# ---- 4. train
cd $RD
set +e
srun --ntasks=8 --ntasks-per-node=8 --gpus=8 --cpus-per-task=7 --cpu-bind=none --exact \
    $RUN anemoi-training train --config-dir=$RD/configs --config-name=$CFG "${OVR[@]}"
RC=$?
set -e
END=$(srun --ntasks=1 --cpus-per-task=7 --exact $RUN python $RD/scripts/ckpt_info.py $TAG --shell 2>/dev/null | tail -1 | awk '{print $2}' || echo "?")
printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$J" "$(date -Is)" "$STEP" "$END" "$ANEMOI_BASE_SEED" "rc=$RC" >> $OUT/jobs.tsv
echo "train_6b.sbatch: srun exit $RC, global_step now $END (target $TARGET), finished $(date -Is)"
echo "cost of this job: sacct -j $J -X --format=JobID,Elapsed,ElapsedRaw,AllocTRES%60   (GPU-h = ElapsedRaw/3600 x 8 GCDs / 2)"
exit $RC
