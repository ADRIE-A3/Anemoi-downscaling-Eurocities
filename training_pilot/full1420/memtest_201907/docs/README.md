# 4c full-domain memory + speed test (July 2019, 1420x1420)

Path on LUMI: `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/` (graph in `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/graphs/`). Prepared 2026-11-26, **not run yet**: it waits for the packed full-domain data from the Hortense thread.

## Purpose
- Find out whether one full-domain sample (2,016,400 points, 30.8× walps256) fits on **one GCD**, with or without chunking, or whether it must be split over 2 or 4 GCDs.
- Measure the real time per step, which replaces the extrapolation (~7 s/sample, ~110 GB).
- Check that reading from the squashfs stays fast at full size (data wait).

## Files
| File | What it does |
|---|---|
| `scripts/00_check_inputs.py` | Checks C1–C6: mount, 4 zarrs, dates, 1420×1420, variables, interpolation matrix, residual stats. Stops the job on any FAIL. |
| `scripts/01_build_graph_full.py` | Same graph rules as walps256. Hidden mesh 355×355 = 126,025 nodes (~10 km), encoder CutOff 0.8, decoder KNN 3, processor CutOff 1.5, uniform weights. Degree checks. Writes `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/graphs/full1420_hidden10km.pt` and the recipe `configs/graph_full1420.yaml`. |
| `scripts/02_summarise.py` | Table per variant: s/step, data wait, peak memory per GCD, GCD-s/sample, projected training cost. Writes `docs/memtest_summary.md` and `.json`. |
| `configs/base_det_x_perfect.yaml` | Copy of the step-4 config (md5 eec99dfe62d5756f1e19e9782a04b511), so the model is the same: 512 channels, 8 layers, bf16, deterministic. |
| `configs/memtest_full.yaml` | Changes only the data paths (`/full1420_sqsh`), the full-domain matrix and graph, 12 steps (2 warm-up), 1 validation batch, no checkpoints, and MLflow experiment `full1420_memtest_201907`. |
| `slurm/memtest.sbatch` | 1 node, 4 GCDs, dev-g, ≤ 1.5 h. Runs the checks, then the graph (if missing), then the 4 variants one after another, then the summary. |

## Variants (name:GCDs:chunks)
1. `g1_c1:1:1`: 1 GCD, no chunking. Does it fit at all? Out-of-memory is expected; it is recorded and the job continues.
2. `g1_c8:1:8`: 1 GCD, encoder and decoder computed in 8 pieces one after another. Does it fit then, and how much slower is it?
3. `g2_c1:2:1`: one sample split over 2 GCDs (`num_gpus_per_model=2`).
4. `g4_c1:4:1`: one sample split over 4 GCDs.

## How to run (once the data are on LUMI)
1. Check the inputs on a login node (~1 min):
   `cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/scripts && ANEMOI_EXTRA_BINDS=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/full1420_zarr_201907.sqsh:/full1420_sqsh:image-src=/ bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 00_check_inputs.py`
2. Submit: `cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907 && sbatch slurm/memtest.sbatch`, or with a delayed start to watch live: `sbatch --begin=now+10minutes slurm/memtest.sbatch`.
3. Follow it in the MLflow dashboard (experiment `full1420_memtest_201907`), or in `logs/memtest_<jobid>.out` and `output/<variant>/train.log`.
4. Results: `docs/memtest_summary.md`.

## Decisions
- **walps256 residual statistics reused.** They only scale the target. For a memory/speed test that is harmless, because no quality is judged. Full-domain statistics come with the real training runs.
- **The graph is built inside the job,** on the GPU node's CPUs, only if missing. Graph building for 2M points takes minutes and several GB of memory, which is too heavy for a login node.
- **Chunking is tested on the encoder and decoder only.** They work on the 2M fine points, which is where the memory goes. The processor keeps 2 chunks, as in step 4.
- **Cost:** ≤ 1.5 h × 4 GCDs ≈ 6 GCD-h ≈ 3 LUMI GPU-h at most.

## Not tested before the data arrive
- The input checks and the graph build need the data. Only syntax, config composition and `sbatch --test-only` could be checked.
- Running over 2 and 4 GCDs is used here for the first time with this code. If it fails, the error is in `output/g2_c1/train.log`.


## Run log
- 2026-11-26 13:0x: full1420 data present (full1420_zarr_201907.sqsh, 57.5 GB). `00_check_inputs.py` on login node uan04: C1-C6 ALL PASS
  (log: logs/00_check_inputs_login.log).
- memtest.sbatch: per-variant `timeout` lowered 1500 -> 900 s so that 4 hung variants (60 min) still fit the 1:30 h limit
  (new md5 9b652462a8dc3d0ef4dab07a5552e194).
- First `sbatch` refused: MaxSubmitJobsPerAccount (both project dev-g slots held by colleagues' jobs).
  `slurm/submit_retry.sh` started detached on uan01 at 13:08: retries every 60 s, max 180 tries (3 h), log logs/submit_retry.log,
  accepted job id goes to logs/memtest_jobid.txt. Stop it with `pkill -f submit_retry.sh` on uan01.
- 14:47 job 24048299 (submitted by the retry loop, try 99): input checks ALL PASS, then FAILED in 01_build_graph_full.py after 1 min.
  Cause: in a GPU job anemoi-graphs builds on the GPU; GraphCreator.save() wrote cuda tensors, and the script's
  check code called .numpy() on a cuda tensor (TypeError). Fix: build -> .to("cpu") -> GraphCreator.save() (same format as the
  walps256 graph); sbatch rebuilds the graph unless graphs/full1420_hidden10km_summary.json has "all_checks_pass": true
  (the cuda .pt from 24048299 is therefore overwritten); graph step srun now --cpus-per-task=7 --gpus=1 (28 exceeded the job's 7/task).
  New md5: 01_build_graph_full.py fdfcecefd3cd4ac6bec33b5c796693ec, memtest.sbatch 548367e6b4b4eb8b1736047125b31dff.
- 15:12 resubmission refused (both dev-g slots taken); retry loop restarted on uan02 (log logs/submit_retry.log; first loop's log
  kept as logs/submit_retry_try1.log).
- 15:26 job 24049168 (round 1, retry loop try 15) COMPLETED in 6.5 min. Graph built on GPU in 54 s, checks PASS
  (data->hidden 4,655,116 edges, hidden->data 6,049,200, hidden->hidden 1,129,969). Results (docs/memtest_summary.md):
  g1_c1 OOM, g1_c8 OOM (identical numbers: tried 11.54 GiB with 46.70 GiB allocated), g2_c1 OOM on rank 1
  (41.2 GiB allocated + 17.7 GiB reserved-but-unused), g4_c1 OK: 2.91 s/step, data wait 22.5 ms, peak 23.9 GB/GCD,
  11.63 GCD-s/sample -> 14,218 GCD-h = 7,109 LUMI GPU-h for 4.4M samples.
  FINDING: num_chunks had no effect because the config uses shard_strategy: heads, and in that path
  GraphTransformerMapperBlock.forward calls attention_block(..., num_chunks=1) (hard-coded, block.py ~733).
  11.54 GiB = 6,049,200 decoder edges x 512 channels x 4 bytes: one full per-edge tensor.
- Round 2 (job 24049709, submitted 15:5x): variant spec extended to name:GCDs:chunks[:strategy[:alloc]]
  (memtest.sbatch md5 3592630eb9a4c860c9e509a7e8ac2f3b, 02_summarise.py 8dd339095d5596457e82a9514363a7b7; summary now
  docs/memtest_summary_<jobid>.md, so round 1's table is kept). Variants: e1_c8, e1_c16 (1 GCD, edges, 8/16 chunks),
  e2_c4 (2 GCDs, edges, 4 chunks), h2_x (2 GCDs, heads, expandable_segments allocator), e4_c1 (4 GCDs, edges; speed vs g4_c1).
- 16:05 job 24049709 (round 2) COMPLETED in 9 min (docs/memtest_summary_24049709.md):
  e1_c8 OK 6.05 s/step, 31.8 GB peak (38.1 reserved) -> 6.05 GCD-s/sample, 7,396 GCD-h = 3,698 LUMI GPU-h for 4.4M samples;
  e1_c16 OK 6.19 s, same 31.8 GB (peak no longer in the mappers -> more than 8 chunks does not help);
  e2_c4 OK 3.52 s, 16.7 GB/GCD (7.03 GCD-s/sample); e4_c1 OK 2.26 s, 24.1 GB/GCD (9.05 GCD-s/sample; edges is 22% faster
  than heads g4_c1 2.91 s); h2_x OOM again (17.8 GiB still reserved-unused -> expandable_segments had no visible effect).
  Host RAM (sacct MaxRSS) ~26 GB per training process. Data wait 21-24 ms in every variant.
  CONCLUSION: cheapest = 1 GCD per sample, shard_strategy edges, num_chunks 8.
- Fix 02_summarise.py: alloc column showed "heads" for edges variants (padding bug; measured numbers unaffected);
  round-2 table regenerated. md5 now 769dffeb8d01c928c938b8fde0856dd2.
- Round 3 (job 24050020, 1 full node: sbatch --ntasks-per-node=8 --gpus-per-node=8 --mem=480G): variant spec gets a 6th
  field dp (data-parallel copies; srun starts GCDs*dp tasks; num_gpus_per_node = GCDs*dp). memtest.sbatch md5
  2533c64755bf64672c3e8e3437835c9c. Variants: d8_c8 (8 copies of the e1_c8 setup on 8 GCDs: host RAM 8x~26 GB, 8 parallel
  readers, gradient all-reduce), e1_c4 and e1_c2 (is 8 chunks more than needed?).
- 16:26 job 24050020 (round 3, full node) COMPLETED in 7 min: d8_c8 OK 6.13 s/step on all 8 ranks (31.8 GB, data wait 22-24 ms),
  e1_c4 OK 6.06 s 31.8 GB, e1_c2 OK 6.09 s 47.2 GB. No further rounds needed. Consolidated table + conclusions:
  docs/memtest_summary_all.md. Recommended: 1 GCD/sample, shard_strategy edges, num_chunks 4, data parallel 8 GCDs/node.
- Cost of the whole 4c test (4 dev-g jobs, sacct ElapsedRaw x allocated GCDs, LUMI-G: 1 GPU-h = 2 GCD-h):
  24048299 68 s x 4 GCDs, 24049168 389 s x 4, 24049709 556 s x 4, 24050020 412 s x 8 -> 2.04 GCD-h = ~1.0 LUMI GPU-h.
  (The earlier chat estimate of 4-5 GPU-h was too high.) Graph file reused by all later full1420 runs: training uses
  graph.overwrite: false, and memtest.sbatch skips the build when the summary JSON says all checks passed. Verified: CPU tensors only.
- Round 4 (job 24069576, model-size test, 4 GCDs dev-g): variant spec gets a 7th field extra = comma-separated hydra overrides
  (memtest.sbatch md5 9f431bd95e5f9646b56579187610e99c; 02_summarise.py now also lists the parameter count from train.log,
  md5 f37c668ccb90b17f8b94755c8299a238). All variants edges + 4 chunks:
  p16_c4   1 GCD  paper size: 16 processor layers, 8 heads (processor/encoder/decoder), 512 channels
  w1024_c4 1 GCD  1024 channels, otherwise step-4 size (8 layers, 4 heads)
  w1024_g2 2 GCDs same, one sample split over 2 GCDs
  dflt_g2  2 GCDs ds-collab yaml default: 1024 channels, 16 layers, 16 heads
  dflt_g4  4 GCDs same on 4 GCDs. Exact list in logs/round4_variants.txt.
- 10:57 job 24069576 (round 4) COMPLETED in 9.5 min (572 s x 4 GCDs = 0.32 LUMI GPU-h). docs/memtest_summary_24069576.md:
  p16_c4   62.2 M params, 1 GCD: OOM in the first training step (validation forward passed); 54.8 GiB allocated.
  w1024_c4 137 M, 1 GCD: OOM inside a processor block (chunk.py:278 -> block.py:840); 56.9 GiB allocated.
  w1024_g2 137 M, 2 GCDs: OK 6.66 s/step, 33.4 GB alloc (59.8-61.5 GB reserved!), 13.32 GCD-s/sample -> 8,142 GPU-h (4.4M).
  dflt_g2  247 M, 2 GCDs: OOM.   dflt_g4 247 M, 4 GCDs: OK 7.17 s/step, 33.0 GB, 28.70 GCD-s/sample -> 17,538 GPU-h.
  FINDING: processor num_chunks (=2 in our config) = number of checkpoint groups of layers (processor.py: chunk_size =
  num_layers // num_chunks, each group run under one torch checkpoint). 16 layers -> 8 layers recomputed together in the
  backward pass. The ~31.8 GB peak that mapper chunks could not lower is therefore most likely in the processor.
  Next test (not run): model.processor.num_chunks = num_layers (one layer per checkpoint) for p16, w1024 and the step-4 model.
- Round 5 (job 24070078): processor checkpointed per layer (model.processor.num_chunks = num_layers); all edges + 4 mapper chunks.
  Scripts unchanged (memtest.sbatch 9f431bd9..., 02_summarise.py f37c668c...). Exact list in logs/round5_variants.txt.
  e1_pc8 1 GCD step-4 model (does the 31.8 GB peak drop?)  | p16_pc16 1 GCD paper size  | w1024_pc8 1 GCD 1024 channels
  dflt_pc16 1 GCD ds-collab default (1024 ch, 16 layers, 16 heads) | dflt_pc16_g2 same on 2 GCDs (fallback)
- 11:22 job 24070078 (round 5) COMPLETED in 14.6 min (877 s x 4 GCDs = 0.49 LUMI GPU-h). docs/memtest_summary_24070078.md.
  Processor checkpointed per layer (processor.num_chunks = num_layers), edges + 4 mapper chunks:
  e1_pc8       34.6 M, 1 GCD: OK 5.87 s/step (was 6.06 with processor chunks 2), peak 25.7 GB (was 31.8) -> 3,587 GPU-h (4.4M)
  p16_pc16     62.2 M, 1 GCD: OK 8.50 s/step, 27.2 GB -> 5,193 GPU-h
  w1024_pc8    137 M,  1 GCD: OK 11.35 s/step, 50.7 GB alloc / 62.4 GB reserved of 64 (very tight) -> 6,934 GPU-h
  dflt_pc16    247 M,  1 GCD: OOM (41.2 GiB alloc + 19.5 GiB reserved-unused)
  dflt_pc16_g2 247 M,  2 GCDs: OK 13.09 s/step, 29.7 GB -> 26.19 GCD-s/sample, 16,003 GPU-h
  CONCLUSION: per-layer processor checkpointing lowers memory AND is slightly faster -> added to D27.
