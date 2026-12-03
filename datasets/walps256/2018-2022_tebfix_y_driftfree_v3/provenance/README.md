# driftfree_target_v3 -- drift-free target v3 for the walps256 imf diffusion fine-tune (thread folder, Hortense)
Path: /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v3
Started 2026-12-03 (user decision: build v3, prioritised over the future-run conversion). Copy of driftfree_target_v2 with a new humidity step.

WHY: v2 kept EUROCITIES' RH and recomputed huss at the shifted temperature: consistent, but its large-scale humidity departs 0.78 g/kg
from EUR-12 (EUROCITIES itself 0.87), so humidity did not follow the parent. v3 does the "large scales from EUR-12, detail from EUROCITIES"
split on relative humidity, caps it to [0, 1] and converts to huss at the shifted tas and surface pressure: consistent AND drift-free.
tas, psl, uas, vas as v1/v2; pr unchanged.

| file | what |
|---|---|
| scripts/01_make_ydf_v3_zarr.py | build + checks (header documents method, approximation and checks); --test = first 3 blocks |
| scripts/01_make_ydf_v3.sbatch | input sample md5 check, build, manifest, squashfs pack (cpu_milan_rhel9, account 2022_205, 32 cores) |
| scripts/02_watch_transfer.sh | login-node watcher: waits for the build job, rsync to LUMI datasets/walps256/2018-2022_tebfix_y_driftfree_v3/, md5 + manifest + open_dataset checks there, then starts LUMI slurm/run_imf_driftfree_v3.sh |
| data/zarr/, data/packed/ | unpacked target (delete after the LUMI manifest check) and the image walps256_y_dfv3_2018-2022-tebfix.sqsh (LUMI mount /dfv3_sqsh) |
| reports/01_make_ydf_v3_report.json | checks, large-scale residuals vs EUR-12 (huss y/v1/v2/v3, RH y/v3), statistics |

On LUMI: run tag dif_imf_driftfree_v3_x_parent (eval folder dif_imf_driftfree_v3): dif_imf epoch 20 fine-tuned 4 epochs on the v3 target
(same warm start and settings as v1/v2), sampled jja20_ar6 (AR(1) tau 6 h), jja20_tauv (per-variable tau) and even20.
