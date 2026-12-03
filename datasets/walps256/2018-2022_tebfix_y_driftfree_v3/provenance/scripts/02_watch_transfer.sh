#!/bin/bash
# =====================================================================================
# 02_watch_transfer.sh -- waits for the build job, copies the drift-free target v3 image to LUMI, checks it there and starts the LUMI pipeline
# Path : /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3/scripts/02_watch_transfer.sh
# Start: on a Hortense login node, detached:  setsid -f bash scripts/02_watch_transfer.sh <build job id> > logs/02_watch_transfer.log 2>&1 < /dev/null
# Steps: 1. wait (squeue every 5 min) until the build job has left the queue; stop unless it is COMPLETED with BUILD_DONE and the .sqsh.md5 exists
#        2. rsync image + .sqsh.md5 + .manifest.md5 to LUMI datasets/walps256/2018-2022_tebfix_y_driftfree_v3/ and the provenance
#           (report, scripts, README) to .../provenance/  (ssh alias 'lumi', key ~/.ssh/id_ed25519_lumi_batch)
#        3. checks on LUMI (as pmf_cityfree/04): md5 of the image; mount in the container at /dfv3_sqsh and md5sum -c every file against
#           the manifest; open_dataset (shape, dates, variables)
#        4. only if all three pass: start the LUMI pipeline (detached on a LUMI login node)
#           dif_pmf-imf_2018-2022/slurm/run_imf_driftfree_v3.sh > logs/run_imf_driftfree_v3.log
# v1 2026-12-02
# =====================================================================================
set -uo pipefail
JOB=${1:?usage: 02_watch_transfer.sh <build job id>}
T=/dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3
LA=/scratch/project_465003133/adriaens/ANEMOI_downscaling; DEST=$LA/datasets/walps256/2018-2022_tebfix_y_driftfree_v3
RDL=$LA/training_pilot/walps256/dif_pmf-imf_2018-2022
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new"; LUMI=lumi
NAME=walps256_y_dfv3_2018-2022-tebfix; ZN=eurocities-y-dfv3-walps256-2018-2022-tebfix.zarr; PK=$T/data/packed
log() { echo "[02 $(date '+%F %T %Z')] $*"; }
log "waiting for build job $JOB"
while squeue -h -j $JOB 2>/dev/null | grep -q .; do sleep 300; done
ST=$(sacct -j $JOB -X -n -o State | head -1 | tr -d ' '); log "build job $JOB: $ST"
[ "$ST" = COMPLETED ] && grep -q BUILD_DONE $T/logs/01_make_ydf_v3_$JOB.log && [ -s $PK/$NAME.sqsh.md5 ] || { log "build not complete -> stop"; exit 1; }
$SSH $LUMI "mkdir -p $DEST/provenance" || { log "ssh to LUMI failed"; exit 1; }
t0=$(date +%s)
rsync -a --partial --info=stats1 -e "$SSH" $PK/$NAME.sqsh $PK/$NAME.sqsh.md5 $PK/$NAME.manifest.md5 $LUMI:$DEST/ || { log "rsync failed"; exit 1; }
rsync -a -e "$SSH" $T/reports $T/scripts $T/README.md $LUMI:$DEST/provenance/
log "copied in $(( $(date +%s) - t0 )) s"
$SSH $LUMI "cd $DEST && md5sum -c $NAME.sqsh.md5" || { log "md5 mismatch on LUMI"; exit 1; }
OKF=$($SSH $LUMI "ANEMOI_EXTRA_BINDS=$DEST/$NAME.sqsh:/dfv3_sqsh:image-src=/ bash $LA/env/containers/run.sh bash -c 'cd /dfv3_sqsh && md5sum -c --quiet $DEST/$NAME.manifest.md5 && echo ALL_FILES_OK'" | tail -3)
log "manifest check: $OKF"; echo "$OKF" | grep -q ALL_FILES_OK || { log "manifest check FAILED -> stop"; exit 1; }
OPN=$($SSH $LUMI "ANEMOI_EXTRA_BINDS=$DEST/$NAME.sqsh:/dfv3_sqsh:image-src=/ bash $LA/env/containers/run.sh python -c \"
from anemoi.datasets import open_dataset
d = open_dataset('/dfv3_sqsh/$ZN'); print('OPEN', d.shape, d.dates[0], d.dates[-1], list(d.variables))
\"" 2>&1 | grep -E 'OPEN|Error')
log "open_dataset: $OPN"; echo "$OPN" | grep -q '^OPEN (43822, 6, 1, 65536)' || { log "open_dataset FAILED -> stop"; exit 1; }
$SSH $LUMI "cd $RDL && setsid -f bash slurm/run_imf_driftfree_v3.sh > logs/run_imf_driftfree_v3.log 2>&1 < /dev/null" && log "LUMI pipeline started (log $RDL/logs/run_imf_driftfree_v3.log)"
log DONE
