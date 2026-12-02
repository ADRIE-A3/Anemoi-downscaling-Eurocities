# 6b test12v2 check: diff6b_smoke

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_perfect), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## smoke40: 48 hours (2022-07-18T00:00:00 .. 2022-08-18T23:00:00), 5 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.1249 | 0.2676 | 0.1558 | 0.3431 | 0.2064 | 0.3782 | 1.13 | 1.07 (0.90) | 1.18 (0.91) |
| pr [mm/h] | 0.03831 | 0.06073 | 0.03718 | 0.07658 | 0.2255 | 0.3325 | 0.99 | 1.06 (0.87) | 1.17 (0.92) |
| psl [Pa] | 5.717 | 29.29 | 7.81 | 15.93 | 9.436 | 19.8 | 1.06 | 1.01 (0.99) | 1.02 (0.98) |
| tas [K] | 0.197 | 0.8995 | 0.2806 | 0.6254 | 0.3238 | 0.7001 | 1.19 | 1.07 (0.99) | 1.09 (0.98) |
| uas [m/s] | 0.197 | 0.5128 | 0.3212 | 0.6894 | 0.3025 | 0.7408 | 1.10 | 1.10 (0.91) | 1.11 (0.92) |
| vas [m/s] | 0.1971 | 0.5351 | 0.3293 | 0.7054 | 0.3067 | 0.7731 | 1.09 | 1.07 (0.92) | 1.10 (0.92) |

pr: raw negative values member 36.2%, 6a det 38.5% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 8.5%, 6a det 8.6%, member 8.9%; mean wet intensity 2.79 / 2.74 / 2.68 mm/h; p99.9 16.10 / 15.87 / 16.28 mm/h.

## smoke20: 48 hours (2022-07-18T00:00:00 .. 2022-08-18T23:00:00), 5 members, steps 20; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.1249 | 0.2676 | 0.1567 | 0.3505 | 0.2064 | 0.3812 | 1.15 | 1.09 (0.90) | 1.21 (0.91) |
| pr [mm/h] | 0.03831 | 0.06073 | 0.03739 | 0.07786 | 0.2255 | 0.3343 | 1.00 | 1.08 (0.87) | 1.19 (0.92) |
| psl [Pa] | 5.717 | 29.29 | 7.827 | 16.24 | 9.436 | 19.93 | 1.08 | 1.01 (0.99) | 1.02 (0.98) |
| tas [K] | 0.197 | 0.8995 | 0.2824 | 0.6407 | 0.3238 | 0.7072 | 1.22 | 1.07 (0.99) | 1.10 (0.98) |
| uas [m/s] | 0.197 | 0.5128 | 0.3223 | 0.7023 | 0.3025 | 0.7452 | 1.13 | 1.12 (0.91) | 1.14 (0.92) |
| vas [m/s] | 0.1971 | 0.5351 | 0.3304 | 0.7185 | 0.3067 | 0.7781 | 1.11 | 1.10 (0.92) | 1.13 (0.92) |

pr: raw negative values member 36.4%, 6a det 38.5% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 8.5%, 6a det 8.6%, member 8.9%; mean wet intensity 2.79 / 2.74 / 2.68 mm/h; p99.9 16.10 / 15.87 / 16.31 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| smoke40 | 40 | 7.54 | 7.54 | 1.05e-03 | 1.0 | 18.3 |
| smoke20 | 20 | 3.78 | 3.78 | 5.25e-04 | 1.0 | 14.4 |

Extrapolated with smoke40: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.0 GPU-h per model; one member for all of 2022 9.2 GPU-h.
