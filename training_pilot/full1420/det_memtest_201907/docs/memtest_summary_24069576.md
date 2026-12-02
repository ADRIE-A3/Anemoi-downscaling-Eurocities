# 4c full-domain memtest summary

| variant | params | GCDs/model | dp | chunks | strategy | alloc | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p16_c4 | 62.2 M | 1 | 1 | 4 | edges | default | OOM | - | - | - | - | - | - |
| w1024_c4 | 137 M | 1 | 1 | 4 | edges | default | OOM | - | - | - | - | - | - |
| w1024_g2 | 137 M | 2 | 1 | 4 | edges | default | OK | 6.66 s | 22.0 ms | 33.4 GB | 13.32 | 16283 | 8142 |
| dflt_g2 | 247 M | 2 | 1 | 4 | edges | default | OOM | - | - | - | - | - | - |
| dflt_g4 | 247 M | 4 | 1 | 4 | edges | default | OK | 7.17 s | 21.4 ms | 33.0 GB | 28.70 | 35075 | 17538 |

walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms.
