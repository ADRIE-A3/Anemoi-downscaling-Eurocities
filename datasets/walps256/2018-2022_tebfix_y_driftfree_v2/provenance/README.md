# driftfree_target_v2 -- drift-free target v2 for the walps256 imf diffusion fine-tune (thread folder, Hortense)
Path: /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/driftfree_target_v2
Started 2026-12-02 (user decision: build v2 on Hortense; checking/transfer may run as a watcher, no active waiting in the session).

WHY: the v1 drift-free target (built on LUMI by dif_pmf-imf_2018-2022/scripts/22_make_ydf_zarr.py) shifted huss independently of tas and
psl: 2.3 % of pixel-hours supersaturated and 3x more dry rain than EUROCITIES; the imf model trained on it copied this (LUMI script 29).
WHAT v2 changes: only huss. tas, psl, uas, vas = y - LP_100km(y - M.x_parent) exactly as v1; huss = EUROCITIES RH (clipped to [0, 1]) times
q_sat at the shifted tas and surface pressure (p_s from the shifted psl and orog, Bolton q_sat) -> RH <= 1 everywhere, dry rain as in
EUROCITIES. Trade-off: huss gets no large-scale information from EUR-12 directly (it follows tas/psl); the report gives the large-scale
huss residual vs EUR-12 for y, v1 and v2. pr unchanged.

| file | what |
|---|---|
| scripts/01_make_ydf_v2_zarr.py | build + checks (header documents the method and checks) |
| scripts/01_make_ydf_v2.sbatch | input sample md5 check, build, manifest, squashfs pack (cpu_milan_rhel9, account 2022_205, 32 cores) |
| scripts/02_watch_transfer.sh | login-node watcher: waits for the build job, rsync to LUMI, md5 + manifest + open_dataset checks there, then starts the LUMI pipeline slurm/run_imf_driftfree_v2.sh |
| data/zarr/eurocities-y-dfv2-walps256-2018-2022-tebfix.zarr | the unpacked v2 target (~44k files; delete after the LUMI manifest check) |
| data/packed/walps256_y_dfv2_2018-2022-tebfix.{sqsh,sqsh.md5,manifest.md5} | the image (LUMI: datasets/walps256/2018-2022_tebfix_y_driftfree_v2/, mount /dfv2_sqsh) |
| reports/01_make_ydf_v2_report.json | checks and statistics |
| logs/ | job and watcher logs |

On LUMI the image is used by run tag dif_imf_driftfree_v2_x_parent (eval folder dif_imf_driftfree_v2): dif_imf epoch 20 fine-tuned 4 epochs on
the v2 target (same warm start and settings as v1 dif_imf_driftfree), sampled with AR(1) noise tau 6 h (default sampler since 2026-12-02).
