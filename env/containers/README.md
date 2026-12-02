# ANEMOI_downscaling / containers — LUMI training & inference environment

Built 2026-11-25 (research plan step 3). Status: **ready** — CPU import check and one-GCD GPU smoke test pass.

## What it is
| Part | Value |
|---|---|
| Base image (unchanged) | `/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif` → `.../lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1-dockerhash-0d479e852886.sif` |
| From the image | Python 3.12.11, torch 2.7.1+rocm6.2.4, torchvision 0.22.1, triton 3.3.0, pytorch-lightning 2.5.3, RCCL 2.20.5 + Slingshot plugin |
| Our venv (one file) | `anemoi-venv-20261125.sqsh` (268 MiB), mounted at `/user-software`; symlink `anemoi-venv.sqsh` |
| anemoi-core (ds-collab) | `8e465e5ff937a84d80fcb5ae47421866a44807ed` (2026-09-29): graphs 0.6.5.post92, models 0.9.4.post92, training 0.6.4.post92 — editable, source in `/user-software/src/anemoi-core` |
| anemoi-inference (feat/downscaling-core-lam) | `5b3f9cbbd602c7be424bfbccf0c14a15ea9a0ab8` (2026-11-18): 0.8.4.dev147 — editable, `/user-software/src/anemoi-inference` |
| Data stack (same as Hortense) | anemoi-datasets 0.5.50, zarr 2.18.7, anemoi-utils 0.5.14, anemoi-transform 0.5.1 |
| Overrides of image packages | numpy 1.26.4 (ds-collab pins numpy<2; image has 2.2.6), zarr 2.18.7 (image 3.1.1), omegaconf 2.3.1 (image 2.4.0.dev3) |
| Other | torch-geometric 2.8.1, hydra-core 1.3.8, earthkit-data 0.20.0, eccodes 2.50.0 |

Full record: `build_20261125/` — `commits.txt`, `constraints.txt`, `base_image_freeze.txt`, `freeze.txt`,
`venv_only_freeze.txt`, `pip_check.txt`, `import_check_{unpacked,sqsh}.json`, `build.log`.
`pip check` lists 4 conflicts, all in image packages anemoi does not use (lighteval and opencv want numpy≥2,
latex2sympy2 antlr4, wandb protobuf<7).

## How to use
```bash
C=/scratch/project_465003133/adriaens/ANEMOI_downscaling/containers
bash $C/run.sh python -c "import anemoi.training"            # login node, quick test
srun bash $C/run.sh anemoi-training train --config-name=...   # inside a Slurm job
```
`run.sh` binds /scratch, /project and /flash of project_465003133 (the container does not see them otherwise),
activates the venv, puts MIOpen and Triton caches in node-local /tmp per job, sets OMP_NUM_THREADS from Slurm.
Overrides: `ANEMOI_VENV` (another .sqsh), `ANEMOI_SIF`, `ANEMOI_EXTRA_BINDS` (e.g. a writable anemoi-core
checkout bound over `/user-software/src/anemoi-core` for debugging).
Data, configs, graphs, checkpoints and logs live outside the container, in `../datasets` and `../training_pilot`.

## How to rebuild / make a variant
`bash build_venv.sh <TAG>` on a login node (~20 min). Commits via env: e.g. the PR #1588 config test:
`CORE_SHA=<pinned #1588 commit> bash build_venv.sh pr1588_<date>`, then `ANEMOI_VENV=$C/anemoi-venv-pr1588_<date>.sqsh bash run.sh ...`.
The script never overwrites an existing TAG; the symlink `anemoi-venv.sqsh` is only created if absent.

## Tests
| Test | Where | Result |
|---|---|---|
| `tests/import_check.py` (CPU) | build, unpacked + from squashfs | ALL OK: imports, versions, paths; 4 walps256 zarrs open; interp matrix 65536×3249 |
| `tests/gpu_smoke.sbatch` (dev-g, 1 GCD, 7 CPU, 60 GB, 15 min) | job 24025739 | ALL OK in 1:31 — MI250X gfx90a 64 GiB; fp32/bf16 matmul match CPU (~113 TFLOP/s bf16); hand-written Triton kernel; torch.compile; RCCL single-rank all_reduce; walps256 zarrs → GPU |
Reports: `tests/reports/gpu_smoke_<jobid>.json`, logs `tests/logs/`.
(Job 24022719 failed G3 only because of a test bug — Triton needs `tl` imported at module level.)

## Known points
- **expandable_segments is not supported** by torch 2.7.1 on ROCm 6.2 (warning, ignored), so run.sh does not
  set it. Expect slightly more memory fragmentation than on NVIDIA; small for fixed-size samples. If memory is
  tight: `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512`, chunking/checkpointing,
  or test a newer LUMI AI Factory image (`/appl/local/laifs/containers/lumi-multitorch-*`).
- **dev-g/debug: max 2 submitted jobs per account** (shared with project colleagues). A login-node loop that
  retries sbatch every 60 s works: `setsid -f bash -lc '<loop>' > log 2>&1 < /dev/null`.
- Multi-node RCCL variables (NCCL_SOCKET_IFNAME=hsn0..3, NCCL_NET_GDR_LEVEL=PHB) come from the image; not yet tested across nodes.
