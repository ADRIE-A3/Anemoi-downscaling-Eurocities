#!/usr/bin/env python3
"""
02_summarise.py -- table of the 4c memtest variants (run at the end of slurm/memtest.sbatch, or by hand).

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/scripts/02_summarise.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 02_summarise.py g1_c1:1:1 g1_c8:1:8 g2_c1:2:1 g4_c1:4:1
Reads per variant: output/<name>/status.json (exit code, OOM), perf.csv.summary_rank<r>.json (PerfMonitor, per GCD)
Writes docs/memtest_summary.json + docs/memtest_summary.md
Columns
  s/step           median wall time of one training step (10 steps after 2 warm-up steps); 1 sample per model copy
  data wait        median time the GPU waited for the dataloader (squashfs read + decode)
  peak alloc/GCD   max over ranks of torch.cuda.max_memory_allocated (64 GB per GCD available)
  GCD-s/sample     s/step x GCDs per model copy = cost of one training sample
  projected cost   GCD-s/sample x 4.4 M samples (paper-like 1.1 M steps x batch 4) -> GCD-h and LUMI GPU-h (= GCD-h / 2)
Comparison: walps256 (65,536 points) took 0.234 s/step and 3.53 GB on 1 GCD (det_201907); the full domain is 30.8x larger.
"""
import sys, json, glob, os
MT = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907"
rows = []
for v in sys.argv[1:]:
    parts = v.split(":")                            # name:GCDs:chunks[:strategy[:alloc]] (strategy/alloc added for round 2)
    parts += ["heads", "default", "1"][len(parts) - 3:]  # pad only the missing fields (fix: round-2 table showed alloc=heads)
    name, g, ch, strat, alloc, dp = parts[:6]; g = int(g); dp = int(dp)   # dp = data-parallel copies (round 3)
    out = os.path.join(MT, "output", name)
    st = json.load(open(out + "/status.json")) if os.path.exists(out + "/status.json") else {}
    ranks = [json.load(open(p)) for p in sorted(glob.glob(out + "/perf.csv.summary_rank*.json"))]
    r0 = next((r for r in ranks if r.get("rank") == 0), ranks[0] if ranks else {})
    it = r0.get("median_iter_s")
    row = dict(variant=name, gcds=g, dp=dp, chunks=int(ch), strategy=strat, alloc=alloc, exit_code=st.get("exit_code"), oom=bool(st.get("oom_lines", 0)),
               wall_s=st.get("wall_s"), s_per_step=it, data_wait_s=r0.get("median_data_wait_s"),
               peak_alloc_GB_max=max((r.get("peak_max_mem_alloc_GB") or 0) for r in ranks) if ranks else None,
               peak_reserved_GB_max=max((r.get("peak_max_mem_reserved_GB") or 0) for r in ranks) if ranks else None,
               n_ranks_reporting=len(ranks))
    if it:
        row["gcd_s_per_sample"] = it * g        # each step: dp samples on g*dp GCDs -> it*g*dp/dp
        row["samples_per_s"] = dp / it
        row["proj_gcd_h_4p4M"] = it * g * 4.4e6 / 3600
        row["proj_lumi_gpu_h_4p4M"] = row["proj_gcd_h_4p4M"] / 2
    import re   # round 4: parameter count from the Lightning model summary in train.log
    m = re.search(r"([0-9.]+ [KMB])\s+Total params", open(out + "/train.log", errors="ignore").read()) if os.path.exists(out + "/train.log") else None
    row["params"] = m.group(1) if m else None
    row["status"] = "OK" if (st.get("exit_code") == 0 and it) else ("OOM" if row["oom"] else "FAILED (see output/%s/train.log)" % name)
    rows.append(row)
TAG = os.environ.get("MEMTEST_SUMMARY_TAG", "")   # sbatch sets _<jobid> so a new round never overwrites an older summary
json.dump(rows, open(MT + "/docs/memtest_summary%s.json" % TAG, "w"), indent=1)
f = lambda x, fmt: (fmt % x) if isinstance(x, (int, float)) else "-"
lines = ["# 4c full-domain memtest summary", "",
         "| variant | params | GCDs/model | dp | chunks | strategy | alloc | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append("| %s | %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["variant"], r["params"] or "-", r["gcds"], r["dp"], r["chunks"], r["strategy"], r["alloc"], r["status"],
        f(r["s_per_step"], "%.2f s"), f(r["data_wait_s"] and r["data_wait_s"] * 1000, "%.1f ms"), f(r["peak_alloc_GB_max"], "%.1f GB"),
        f(r.get("gcd_s_per_sample"), "%.2f"), f(r.get("proj_gcd_h_4p4M"), "%.0f"), f(r.get("proj_lumi_gpu_h_4p4M"), "%.0f")))
lines += ["", "walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms."]
open(MT + "/docs/memtest_summary%s.md" % TAG, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
