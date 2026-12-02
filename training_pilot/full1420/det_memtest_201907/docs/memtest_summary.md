# 4c full-domain memtest summary

| variant | GCDs | chunks | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| g1_c1 | 1 | 1 | OOM | - | - | - | - | - | - |
| g1_c8 | 1 | 8 | OOM | - | - | - | - | - | - |
| g2_c1 | 2 | 1 | OOM | - | - | - | - | - | - |
| g4_c1 | 4 | 1 | OK | 2.91 s | 22.5 ms | 23.9 GB | 11.63 | 14218 | 7109 |

walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms.
