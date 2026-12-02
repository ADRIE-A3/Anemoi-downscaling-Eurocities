# Anemoi-downscaling-Eurocities (LUMI project folder + GitHub backup)

Code, configs, docs and reports of the EUROCITIES anemoi downscaling emulator (12.5 km EUR-12 -> 2.5 km EUROCITIES) on LUMI:

    /scratch/project_465003133/adriaens/ANEMOI_downscaling

## Map (layout since 2026-12-02, reorganisation log: docs/reorg_20261202.log)

```
ANEMOI_downscaling/
├── README.md                     this map
├── env/
│   ├── containers/               container + venv image (anemoi-venv.sqsh), run.sh launcher, build scripts, tests
│   └── tools/                    backup_to_github.sh, MLflow UI venv, reorg_20261202.sh, rewrite_paths_20261202.py
├── datasets/
│   ├── walps256/                 256x256 px (640 km) W-Alps / Po / Gulf of Lion sub-domain -> README_datasets.md
│   │   ├── side/                 grid side files shared by all walps256 datasets (bilinear M, grids, edge distances, residual stats)
│   │   ├── 201907_pilot/         July 2019, 4-zarr bundle
│   │   ├── 2018-2022_orig/       2018-2022, 4-zarr bundle, original EUROCITIES (with the TEB 2 m spikes)
│   │   ├── 2018-2022_tebfix/     2018-2022, 4-zarr bundle, TEB-2m-corrected EUROCITIES
│   │   ├── 2018-2022_tebfix_x_cityfree/   input variant: town tile replaced by nature tile (tas, huss)
│   │   ├── 2018-2022_tebfix_x_urbaug/     input variant: city signal randomly scaled (urban augmentation)
│   │   └── 2018-2022_tebfix_y_driftfree/  target variant: drift-free target y - LP100km(y - M.x_parent)
│   └── full1420/                 full Eurocities domain (1420x1420) -> README_datasets.md
│       ├── side/
│       └── 201907_pilot/
├── training_pilot/               (name kept: development stage, differs from the later production runs)
│   ├── walps256/
│   │   ├── common/               graphs/ (hidden 10 km graph), pyshims/, patches/ -- ONE copy, symlinked into each experiment
│   │   ├── det_pmf_201907/       first deterministic pilot, pmf, July 2019 (research-plan step 4)
│   │   ├── det_pmf-imf_2018-2022/  deterministic det_pmf + det_imf, 2018-2022 (step 6a)
│   │   └── dif_pmf-imf_2018-2022/  all diffusion runs (baselines + fine-tune round), same sampler and scorer
│   │       ├── configs/ scripts/ slurm/ docs/ logs/ mlflow/ output/<run_tag>/ inference/<run_tag>/
│   │       └── eval/<model name>/<set>/   + <model name>/epoch_selection/ ; eval/summary/ (tables, json, figures)
│   └── full1420/
│       ├── common/graphs/
│       └── det_memtest_201907/   memory test on the full domain
└── docs/
```

**Compatibility symlinks.** Every moved path that code may read still exists as a relative symlink at its old place
(`containers`, `tools`, `datasets/walps256/walps256_*.sqsh*`, `datasets/*/data/side...`, `training_pilot/walps256/{graphs,det_201907,period_2018-2022,diff_2018-2022}`,
`training_pilot/full1420/{graphs,memtest_201907}`, `<experiment>/{pyshims,patches}`). In the diffusion folder, `eval/baseline_6b/` is now a folder
of symlinks only (`<run_tag> -> ../<model name>`, shared files -> `../summary/`), and `eval/<old tag>` -> `<model name>/epoch_selection`.
The active code (dif_pmf-imf_2018-2022 scripts/slurm/configs, env/containers/run.sh) points at the new paths (env/tools/rewrite_paths_20261202.py,
diff in docs/rewrite_paths_20261202.diff); the finished folders det_pmf_201907, det_pmf-imf_2018-2022, det_memtest_201907 keep their old paths
and work through the symlinks. The unpacked July-2019 pilot zarrs (`datasets/walps256/data/zarr`) were deleted (identical to the 201907 image);
scripts that still read them (det_pmf_201907 step-4 configs and scripts, env/containers/tests/*.py) need the image mounted
(see det_pmf_201907/configs/det_x_perfect_sqsh.yaml).

## Run tag -> model name (diffusion folder)

Run tags are written in the checkpoints and MLflow and are not renamed; `eval/` uses the model names.
pmf / imf = perfect / imperfect model framework (input = coarsened EUROCITIES / EUR-12); "on_parent" = pmf model applied to EUR-12 input.

| run tag (output/, inference/, MLflow) | model name (eval/) | what it is |
|---|---|---|
| diff6b_x_perfect | dif_pmf | diffusion model trained on coarsened EUROCITIES (original target), 20 epochs |
| diff6b_x_parent | dif_imf | diffusion model trained on EUR-12 input (original target), 20 epochs |
| diff6b_xperf_on_x_parent | dif_pmf_on_parent | dif_pmf sampled with EUR-12 input |
| diff6b_hybrid_x_parent | dif_imf_hybrid | dif_pmf fine-tuned on EUR-12 input (epoch selection only) |
| diff6b_smoke | dif_smoke_test | smoke tests of the diffusion setup |
| diff6c_pmf_tebfix (+_on_x_parent) | dif_pmf_tebfix (+_on_parent) | control: dif_pmf fine-tuned 4 epochs on the TEB-fixed data |
| diff6c_pmf_cityfree (+_on_x_parent) | dif_pmf_cityfree (+_on_parent) | dif_pmf fine-tuned with the city-free input |
| diff6c_pmf_urbaug (+_on_x_parent) | dif_pmf_urbaug (+_on_parent) | dif_pmf fine-tuned with the urban-augmented input |
| diff6c_imf_df_x_parent | dif_imf_driftfree | dif_imf fine-tuned 4 epochs on the drift-free TEB-fixed target |

New runs get descriptive names directly (no step numbers).

## Evaluation set names (eval/<model name>/<set>/)

| part of the name | meaning |
|---|---|
| even | even months of 2022 (252 h, 4 members), hour-by-hour scores |
| jja20 | 20 consecutive summer days 2022, hourly (time statistics, daily extremes, UHI) |
| blocks | selected multi-day blocks |
| _v2, _v3 | scorer version (14_evaluate_6b.py v2 / v3) on the original target |
| _tf | scored against the TEB-fixed target |
| _df | scored against the drift-free target |
| _c0, _frz, _ar6, _ar24 | sampler variant: churn 0, frozen noise, AR(1) noise with tau 6 h / 24 h (default: independent noise) |
| epoch_selection/ | select_* (odd months, per saved epoch) and even_* (final epoch) from the epoch-selection step |

## What is (not) in the GitHub backup
Decided by the whitelist in `.gitignore`: code (`*.py *.sh *.sbatch *.yaml ...`), docs/reports (`*.md *.txt *.json *.csv`) and figures
(`*.png *.jpg`) are in; data (`*.zarr *.sqsh *.npy *.npz *.nc`), checkpoints, MLflow folders and Slurm logs stay on LUMI scratch.
Symlinks are committed as symlinks. The training data are rebuilt from the EUROCITIES runs on Hortense (VSC Tier-1); see datasets/*/README*.md.

Backup (LUMI login node): `bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/tools/backup_to_github.sh ["message"]`
(refuses files > 50 MB; deploy key ~/.ssh/id_ed25519_github_backup via ssh alias github-anemoi-backup).
Restore: `git clone git@github.com:ADRIE-A3/Anemoi-downscaling-Eurocities.git ANEMOI_downscaling`
