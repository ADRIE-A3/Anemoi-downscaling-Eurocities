# 4c full-domain memory/speed test: all rounds (July 2019, 1420x1420 = 2,016,400 points, step-4 model, bf16, batch 1/GCD)

Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/docs/memtest_summary_all.md
Per-round tables: docs/memtest_summary.md (round 1, job 24049168), docs/memtest_summary_24049709.md (round 2), docs/memtest_summary_24050020.md (round 3).
GCD-s/sample = s/step x GCDs per model. Projection = 4.4M samples (paper-like budget); LUMI GPU-h = GCD-h / 2.

| round | variant | GCDs/model | dp | strategy | chunks | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | LUMI GPU-h (4.4M) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | g1_c1 | 1 | 1 | heads | 1 | OOM | - | - | - | - | - |
| 1 | g1_c8 | 1 | 1 | heads | 8 (ignored) | OOM | - | - | - | - | - |
| 1 | g2_c1 | 2 | 1 | heads | 1 | OOM | - | - | - | - | - |
| 1 | g4_c1 | 4 | 1 | heads | 1 | OK | 2.91 s | 22.5 ms | 23.9 GB | 11.63 | 7,109 |
| 2 | h2_x | 2 | 1 | heads (+expandable_segments) | 1 | OOM | - | - | - | - | - |
| 2 | e4_c1 | 4 | 1 | edges | 1 | OK | 2.26 s | 23.7 ms | 24.1 GB | 9.05 | 5,532 |
| 2 | e2_c4 | 2 | 1 | edges | 4 | OK | 3.52 s | 23.7 ms | 16.7 GB | 7.03 | 4,298 |
| 3 | e1_c2 | 1 | 1 | edges | 2 | OK | 6.09 s | 22.4 ms | 47.2 GB | 6.09 | 3,724 |
| 3 | e1_c4 | 1 | 1 | edges | 4 | OK | 6.06 s | 21.5 ms | 31.8 GB | 6.06 | 3,701 |
| 2 | e1_c8 | 1 | 1 | edges | 8 | OK | 6.05 s | 21.3 ms | 31.8 GB | 6.05 | 3,698 |
| 2 | e1_c16 | 1 | 1 | edges | 16 | OK | 6.19 s | 21.3 ms | 31.8 GB | 6.19 | 3,783 |
| 3 | d8_c8 | 1 | 8 | edges | 8 | OK | 6.13 s | 22-24 ms (all 8 ranks) | 31.8 GB (all ranks) | 6.13 | 3,749 |

## Conclusions
1. Recommended production layout: 1 GCD per sample, `model.encoder/decoder.shard_strategy: edges`, `num_chunks: 4`,
   data parallel over all GCDs (8 per LUMI-G node). 4 chunks = same peak (31.8 GB of 64) and speed as 8; 2 chunks -> 47.2 GB.
2. Data-parallel overhead on one node is ~1.3% (6.13 vs 6.05 s/step); one node = 8 / 6.13 = 1.31 samples/s.
   4.4M samples ~ 3,750 LUMI GPU-h (~940 node-h, e.g. ~5 days on 8 nodes). Multi-node scaling not yet measured.
3. With `shard_strategy: heads` num_chunks is ignored (anemoi block.py ~733 calls attention_block(num_chunks=1)); heads needs 4 GCDs/sample.
4. Reading from squashfs keeps up at full size: 21-24 ms data wait per ~6 s step (<0.4%), also with 8 readers in parallel.
5. Host RAM ~26 GB per training process (sacct MaxRSS) -> ~210 GB for 8 per node (of 480 GB requested).
6. The remaining 31.8 GB peak is not in the mappers (unchanged from 4 to 16 chunks); batch 2 per GCD would likely not fit.
Caveats: deterministic setup, 10 measured steps per variant, July 2019 only, step-4 model size (512 channels, 8 processor layers).

## Round 4 (job 24069576): model size
- 10:57 job 24069576 (round 4) COMPLETED in 9.5 min (572 s x 4 GCDs = 0.32 LUMI GPU-h). docs/memtest_summary_24069576.md:
  p16_c4   62.2 M params, 1 GCD: OOM in the first training step (validation forward passed); 54.8 GiB allocated.
  w1024_c4 137 M, 1 GCD: OOM inside a processor block (chunk.py:278 -> block.py:840); 56.9 GiB allocated.
  w1024_g2 137 M, 2 GCDs: OK 6.66 s/step, 33.4 GB alloc (59.8-61.5 GB reserved!), 13.32 GCD-s/sample -> 8,142 GPU-h (4.4M).
  dflt_g2  247 M, 2 GCDs: OOM.   dflt_g4 247 M, 4 GCDs: OK 7.17 s/step, 33.0 GB, 28.70 GCD-s/sample -> 17,538 GPU-h.
  FINDING: processor num_chunks (=2 in our config) = number of checkpoint groups of layers (processor.py: chunk_size =
  num_layers // num_chunks, each group run under one torch checkpoint). 16 layers -> 8 layers recomputed together in the
  backward pass. The ~31.8 GB peak that mapper chunks could not lower is therefore most likely in the processor.
  Next test (not run): model.processor.num_chunks = num_layers (one layer per checkpoint) for p16, w1024 and the step-4 model.

## Round 5 (job 24070078): processor checkpoint per layer
- 11:22 job 24070078 (round 5) COMPLETED in 14.6 min (877 s x 4 GCDs = 0.49 LUMI GPU-h). docs/memtest_summary_24070078.md.
  Processor checkpointed per layer (processor.num_chunks = num_layers), edges + 4 mapper chunks:
  e1_pc8       34.6 M, 1 GCD: OK 5.87 s/step (was 6.06 with processor chunks 2), peak 25.7 GB (was 31.8) -> 3,587 GPU-h (4.4M)
  p16_pc16     62.2 M, 1 GCD: OK 8.50 s/step, 27.2 GB -> 5,193 GPU-h
  w1024_pc8    137 M,  1 GCD: OK 11.35 s/step, 50.7 GB alloc / 62.4 GB reserved of 64 (very tight) -> 6,934 GPU-h
  dflt_pc16    247 M,  1 GCD: OOM (41.2 GiB alloc + 19.5 GiB reserved-unused)
  dflt_pc16_g2 247 M,  2 GCDs: OK 13.09 s/step, 29.7 GB -> 26.19 GCD-s/sample, 16,003 GPU-h
  CONCLUSION: per-layer processor checkpointing lowers memory AND is slightly faster -> added to D27.
