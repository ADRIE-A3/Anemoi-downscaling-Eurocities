# 4c full-domain memtest summary

| variant | params | GCDs/model | dp | chunks | strategy | alloc | status | s/step | data wait | peak alloc/GCD | GCD-s/sample | projected GCD-h (4.4M samples) | LUMI GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d8_c8 | 34.6 M | 1 | 8 | 8 | edges | default | OK | 6.13 s | 23.0 ms | 31.8 GB | 6.13 | 7497 | 3749 |
| e1_c4 | 34.6 M | 1 | 1 | 4 | edges | default | OK | 6.06 s | 21.5 ms | 31.8 GB | 6.06 | 7401 | 3701 |
| e1_c2 | 34.6 M | 1 | 1 | 2 | edges | default | OK | 6.09 s | 22.4 ms | 47.2 GB | 6.09 | 7449 | 3724 |

walps256 reference (65,536 points, 1 GCD): 0.234 s/step, 3.53 GB, data wait 1.4 ms.
