#!/bin/bash
# =============================================================================
# backup_to_github.sh
# Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/tools/backup_to_github.sh
# What : commits and pushes the code/configs/docs/reports of the LUMI project folder
#        to the private GitHub repo ADRIE-A3/Anemoi-downscaling-Eurocities (branch main).
# Scope: decided ONLY by ../.gitignore (whitelist). Data, checkpoints, MLflow and Slurm
#        logs are never committed.
# Auth : deploy key ~/.ssh/id_ed25519_github_backup (write access to this one repo only),
#        used via the ssh alias 'github-anemoi-backup' in ~/.ssh/config.
# Guard: aborts (and unstages) if any staged file is larger than 50 MB (GitHub warns at
#        50 MB, refuses at 100 MB).
# Usage: bash tools/backup_to_github.sh ["commit message"]
#        default message: "backup YYYY-MM-DD HH:MM EET"
# Run on a LUMI login node (needs outbound ssh to github.com).
# =============================================================================
set -euo pipefail
P=/scratch/project_465003133/adriaens/ANEMOI_downscaling
LIMIT_KB=51200
cd "$P"

git add -A

big=$(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -r du -k 2>/dev/null | awk -v l=$LIMIT_KB '$1>l {print $2}')
if [ -n "$big" ]; then
  echo "ERROR: staged files larger than 50 MB (add them to .gitignore or shrink them):"
  echo "$big"
  git reset -q
  exit 1
fi

if git diff --cached --quiet; then
  echo "No changes to commit."
else
  git commit -q -m "${1:-backup $(date '+%Y-%m-%d %H:%M %Z')}"
  echo "Committed: $(git log -1 --oneline)"
fi

git push -q origin main
echo "Pushed to $(git remote get-url origin) — $(git rev-parse --short HEAD)"
