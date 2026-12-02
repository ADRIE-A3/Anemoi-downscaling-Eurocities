# 4c full-domain memtest summary

| variant | params | GCDs/model | dp | chunks | strategy | alloc | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e1_pc8 | 34.6 M | 1 | 1 | 4 | edges | default | OK | 5.87 s | 21.6 ms | 25.7 GB | 5.87 | 7174 | 3587 |
| p16_pc16 | 62.2 M | 1 | 1 | 4 | edges | default | OK | 8.50 s | 21.1 ms | 27.2 GB | 8.50 | 10386 | 5193 |
| w1024_pc8 | 137 M | 1 | 1 | 4 | edges | default | OK | 11.35 s | 21.3 ms | 50.7 GB | 11.35 | 13868 | 6934 |
| dflt_pc16 | 247 M | 1 | 1 | 4 | edges | default | OOM | - | - | - | - | - | - |
| dflt_pc16_g2 | 247 M | 2 | 1 | 4 | edges | default | OK | 13.09 s | 22.4 ms | 29.7 GB | 26.19 | 32006 | 16003 |

walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms.
