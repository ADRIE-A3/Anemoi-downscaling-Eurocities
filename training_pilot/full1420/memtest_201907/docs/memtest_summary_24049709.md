# 4c full-domain memtest summary

| variant | GCDs/model | dp | chunks | strategy | alloc | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e1_c8 | 1 | 1 | 8 | edges | default | OK | 6.05 s | 21.3 ms | 31.8 GB | 6.05 | 7396 | 3698 |
| e1_c16 | 1 | 1 | 16 | edges | default | OK | 6.19 s | 21.3 ms | 31.8 GB | 6.19 | 7565 | 3783 |
| e2_c4 | 2 | 1 | 4 | edges | default | OK | 3.52 s | 23.7 ms | 16.7 GB | 7.03 | 8596 | 4298 |
| h2_x | 2 | 1 | 1 | heads | x | OOM | - | - | - | - | - | - |
| e4_c1 | 4 | 1 | 1 | edges | default | OK | 2.26 s | 23.7 ms | 24.1 GB | 9.05 | 11064 | 5532 |

walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms.
