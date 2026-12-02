# 6b select check: diff6b_x_perfect

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_perfect), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## ep02: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.1072 | 0.2367 | 0.1582 | 0.2786 | 1.12 | 1.19 (0.89) | 1.22 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.02513 | 0.04029 | 0.1308 | 0.2125 | 0.59 | 0.66 (0.87) | 0.84 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 6.685 | 13.17 | 9.335 | 19.02 | 1.00 | 1.13 (0.97) | 1.10 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.2457 | 0.5105 | 0.3408 | 0.6838 | 1.11 | 1.10 (0.98) | 1.10 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1642 | 0.3002 | 0.2148 | 0.3724 | 0.84 | 0.90 (0.94) | 0.92 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1656 | 0.3094 | 0.2174 | 0.3781 | 0.86 | 0.91 (0.94) | 0.94 (0.93) |

pr: raw negative values member 37.8%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 11.0%; mean wet intensity 1.23 / 1.20 / 1.11 mm/h; p99.9 9.74 / 9.72 / 8.75 mm/h.

## ep04: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.08582 | 0.1687 | 0.1582 | 0.2225 | 0.93 | 0.93 (0.89) | 0.97 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.02143 | 0.04122 | 0.1308 | 0.2122 | 1.04 | 1.19 (0.87) | 1.07 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 5.38 | 10.13 | 9.335 | 15.13 | 0.90 | 0.93 (0.97) | 0.94 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1943 | 0.3667 | 0.3408 | 0.5252 | 0.91 | 0.92 (0.98) | 0.94 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1336 | 0.2565 | 0.2148 | 0.3156 | 0.91 | 0.92 (0.94) | 0.93 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.136 | 0.256 | 0.2174 | 0.3187 | 0.86 | 0.90 (0.94) | 0.91 (0.93) |

pr: raw negative values member 28.0%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.7%; mean wet intensity 1.23 / 1.20 / 1.20 mm/h; p99.9 9.74 / 9.72 / 10.33 mm/h.

## ep06: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.0828 | 0.1813 | 0.1582 | 0.222 | 1.08 | 1.09 (0.89) | 1.10 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.02037 | 0.0402 | 0.1308 | 0.1964 | 0.88 | 0.96 (0.87) | 1.03 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 5.201 | 10.55 | 9.335 | 14.74 | 0.96 | 1.02 (0.97) | 1.04 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1726 | 0.3479 | 0.3408 | 0.4741 | 1.00 | 0.98 (0.98) | 0.99 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1252 | 0.2702 | 0.2148 | 0.3099 | 1.09 | 1.09 (0.94) | 1.08 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1304 | 0.2833 | 0.2174 | 0.3226 | 1.10 | 1.12 (0.94) | 1.10 (0.93) |

pr: raw negative values member 41.4%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.1%; mean wet intensity 1.23 / 1.20 / 1.21 mm/h; p99.9 9.74 / 9.72 / 9.67 mm/h.

## ep08: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.08244 | 0.1862 | 0.1582 | 0.2255 | 1.17 | 1.13 (0.89) | 1.16 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01999 | 0.03804 | 0.1308 | 0.1933 | 0.75 | 0.81 (0.87) | 0.98 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 5.162 | 9.468 | 9.335 | 14.56 | 0.84 | 0.99 (0.97) | 1.00 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1704 | 0.3445 | 0.3408 | 0.4953 | 1.07 | 0.98 (0.98) | 0.99 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1281 | 0.2548 | 0.2148 | 0.3076 | 0.94 | 0.99 (0.94) | 1.00 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1268 | 0.2552 | 0.2174 | 0.305 | 0.96 | 0.97 (0.94) | 0.99 (0.93) |

pr: raw negative values member 57.2%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.4%; mean wet intensity 1.23 / 1.20 / 1.17 mm/h; p99.9 9.74 / 9.72 / 9.29 mm/h.

## ep10: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.07304 | 0.1485 | 0.1582 | 0.1978 | 1.02 | 0.98 (0.89) | 1.01 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01913 | 0.03553 | 0.1308 | 0.1825 | 0.86 | 0.92 (0.87) | 0.97 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 4.582 | 8.749 | 9.335 | 13.03 | 0.91 | 1.03 (0.97) | 1.03 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1427 | 0.2844 | 0.3408 | 0.4084 | 0.98 | 0.97 (0.98) | 0.98 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1121 | 0.2185 | 0.2148 | 0.2702 | 0.93 | 0.95 (0.94) | 0.96 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1135 | 0.2234 | 0.2174 | 0.2744 | 0.94 | 0.96 (0.94) | 0.97 (0.93) |

pr: raw negative values member 18.7%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.5%; mean wet intensity 1.23 / 1.20 / 1.20 mm/h; p99.9 9.74 / 9.72 / 9.97 mm/h.

## ep12: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.07108 | 0.1465 | 0.1582 | 0.1912 | 1.00 | 1.04 (0.89) | 1.05 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.02539 | 0.05742 | 0.1308 | 0.2788 | 1.32 | 1.76 (0.87) | 1.55 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 4.297 | 8.241 | 9.335 | 12.33 | 0.94 | 0.99 (0.97) | 0.99 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1361 | 0.273 | 0.3408 | 0.3876 | 1.00 | 1.03 (0.98) | 1.03 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1114 | 0.2231 | 0.2148 | 0.2746 | 0.98 | 1.06 (0.94) | 1.04 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1127 | 0.2272 | 0.2174 | 0.2774 | 0.99 | 1.06 (0.94) | 1.04 (0.93) |

pr: raw negative values member 53.0%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 9.6%; mean wet intensity 1.23 / 1.20 / 1.30 mm/h; p99.9 9.74 / 9.72 / 12.91 mm/h.

## ep14: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.06814 | 0.1413 | 0.1582 | 0.1891 | 1.06 | 1.05 (0.89) | 1.05 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01805 | 0.0343 | 0.1308 | 0.1754 | 0.86 | 0.92 (0.87) | 0.99 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 4.179 | 8.052 | 9.335 | 11.81 | 0.90 | 1.02 (0.97) | 1.03 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1302 | 0.2585 | 0.3408 | 0.3742 | 0.98 | 1.00 (0.98) | 1.01 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.1038 | 0.2067 | 0.2148 | 0.2561 | 0.98 | 1.00 (0.94) | 1.01 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1053 | 0.2094 | 0.2174 | 0.2597 | 0.98 | 1.01 (0.94) | 1.01 (0.93) |

pr: raw negative values member 10.0%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.3%; mean wet intensity 1.23 / 1.20 / 1.22 mm/h; p99.9 9.74 / 9.72 / 9.71 mm/h.

## ep16: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.0659 | 0.1363 | 0.1582 | 0.1817 | 1.02 | 1.00 (0.89) | 1.02 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01776 | 0.03378 | 0.1308 | 0.1767 | 0.78 | 0.87 (0.87) | 0.99 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 3.882 | 7.806 | 9.335 | 11.07 | 0.96 | 1.01 (0.97) | 1.01 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1209 | 0.243 | 0.3408 | 0.3548 | 0.98 | 1.00 (0.98) | 1.00 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.09849 | 0.2026 | 0.2148 | 0.2472 | 1.02 | 1.01 (0.94) | 1.01 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.1002 | 0.2066 | 0.2174 | 0.2512 | 1.03 | 1.02 (0.94) | 1.02 (0.93) |

pr: raw negative values member 45.3%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.3%; mean wet intensity 1.23 / 1.20 / 1.22 mm/h; p99.9 9.74 / 9.72 / 9.62 mm/h.

## ep18: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.06414 | 0.1303 | 0.1582 | 0.1776 | 1.00 | 1.00 (0.89) | 1.01 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01695 | 0.0324 | 0.1308 | 0.1704 | 0.83 | 0.90 (0.87) | 0.99 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 3.935 | 7.656 | 9.335 | 11.42 | 0.91 | 1.03 (0.97) | 1.03 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1177 | 0.2354 | 0.3408 | 0.354 | 0.99 | 1.00 (0.98) | 1.00 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.09571 | 0.1932 | 0.2148 | 0.2392 | 0.98 | 0.99 (0.94) | 1.00 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.09695 | 0.1958 | 0.2174 | 0.2422 | 0.98 | 0.99 (0.94) | 1.00 (0.93) |

pr: raw negative values member 20.4%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.2%; mean wet intensity 1.23 / 1.20 / 1.23 mm/h; p99.9 9.74 / 9.72 / 9.74 mm/h.

## ep20: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.09276 | 0.1952 | 0.06367 | 0.1314 | 0.1582 | 0.1774 | 1.03 | 1.01 (0.89) | 1.03 (0.89) |
| pr [mm/h] | 0.0223 | 0.03974 | 0.01683 | 0.03226 | 0.1308 | 0.17 | 0.82 | 0.88 (0.87) | 0.97 (0.91) |
| psl [Pa] | 5.361 | 18.05 | 3.672 | 7.283 | 9.335 | 10.57 | 0.95 | 1.01 (0.97) | 1.01 (0.96) |
| tas [K] | 0.1925 | 0.8588 | 0.1155 | 0.233 | 0.3408 | 0.3474 | 1.00 | 1.00 (0.98) | 1.00 (0.97) |
| uas [m/s] | 0.1411 | 0.4054 | 0.09451 | 0.1915 | 0.2148 | 0.2374 | 0.99 | 0.99 (0.94) | 1.00 (0.93) |
| vas [m/s] | 0.1429 | 0.4181 | 0.09573 | 0.1941 | 0.2174 | 0.2402 | 0.99 | 0.99 (0.94) | 1.00 (0.93) |

pr: raw negative values member 24.5%, 6a det 35.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 10.4%, member 10.2%; mean wet intensity 1.23 / 1.20 / 1.22 mm/h; p99.9 9.74 / 9.72 / 9.67 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| ep02 | 40 | 7.56 | 7.56 | 1.05e-03 | 1.0 | 18.6 |
| ep04 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.3 |
| ep06 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.5 |
| ep08 | 40 | 7.58 | 7.58 | 1.05e-03 | 1.0 | 17.7 |
| ep10 | 40 | 7.55 | 7.55 | 1.05e-03 | 1.0 | 18.4 |
| ep12 | 40 | 7.56 | 7.56 | 1.05e-03 | 1.0 | 18.4 |
| ep14 | 40 | 7.59 | 7.59 | 1.05e-03 | 1.0 | 17.9 |
| ep16 | 40 | 7.59 | 7.59 | 1.05e-03 | 1.0 | 19.0 |
| ep18 | 40 | 7.55 | 7.55 | 1.05e-03 | 1.0 | 17.8 |
| ep20 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.6 |

Extrapolated with ep02: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
