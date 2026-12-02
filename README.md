# Anemoi-downscaling-Eurocities (LUMI backup)

Private backup of the **code, configs, recipes, docs, reports and figures** of the EUROCITIES anemoi
downscaling emulator project on LUMI (project_465003133):

    /scratch/project_465003133/adriaens/ANEMOI_downscaling

## What is (not) in this repo
Decided by the whitelist in `.gitignore`:

| In the repo | Not in the repo (stays on LUMI scratch) |
|---|---|
| `*.py`, `*.sh`, `*.sbatch`, `*.yaml`, `*.toml`, `*.def`, `*.ipynb` | datasets: `*.zarr`, `*.sqsh`, `*.npy`, `*.npz`, `*.nc` |
| `*.md`, `*.txt`, `*.json`, `*.csv`, `*.tsv` (docs, reports, freeze lists, run metadata) | checkpoints: `*.ckpt`, `*.pt`, `checkpoint(s)/` |
| `*.png`, `*.jpg` (figures) | MLflow run folders (`mlflow/`, `mlruns/`) |
| | Slurm logs (`logs/`, `*.out`, `*.err`, `*.log`) |

The training data themselves are rebuilt from the EUROCITIES runs on Hortense (VSC Tier-1);
see `datasets/*/README*.md` and the recipes.

## Layout
- `containers/` — LUMI container / venv build scripts and tests
- `datasets/` — per sub-domain (`walps256`, `full1420`): recipes, reports, READMEs (data excluded)
- `training_pilot/` — training configs, sbatch scripts, graphs, inference/evaluation reports per experiment
- `tools/` — helper tools (MLflow UI venv build, this backup script)
- `docs/` — project docs

## Making a backup
On a LUMI login node:

    bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/tools/backup_to_github.sh ["message"]

It stages everything the whitelist allows, refuses any file > 50 MB, commits (default message:
date/time) and pushes to `main` over the repo-specific deploy key `~/.ssh/id_ed25519_github_backup`
(ssh alias `github-anemoi-backup` in `~/.ssh/config` on LUMI).

## Restore
    git clone git@github.com:ADRIE-A3/Anemoi-downscaling-Eurocities.git ANEMOI_downscaling
