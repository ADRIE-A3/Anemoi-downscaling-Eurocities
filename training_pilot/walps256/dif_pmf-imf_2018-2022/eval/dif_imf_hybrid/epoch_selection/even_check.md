# 6b even check: diff6b_hybrid_x_parent

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_parent), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## fin_ep04: 252 hours (2022-02-01T00:00:00 .. 2022-12-31T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6538 | 0.7773 | 0.5003 | 0.7909 | 0.9551 | 1.012 | 0.62 | 0.71 (0.70) | 1.06 (0.66) |
| pr [mm/h] | 0.1232 | 0.1248 | 0.07984 | 0.1236 | 0.5759 | 0.5968 | 0.46 | 0.69 (0.53) | 0.94 (0.53) |
| psl [Pa] | 90.44 | 102.8 | 78.52 | 103.4 | 119.1 | 132.4 | 0.38 | 0.75 (0.84) | 0.97 (0.86) |
| tas [K] | 1.015 | 1.693 | 0.7571 | 1.21 | 1.46 | 1.537 | 0.62 | 0.91 (0.86) | 0.98 (0.89) |
| uas [m/s] | 0.8558 | 1.042 | 0.5657 | 0.9535 | 1.367 | 1.393 | 0.65 | 0.73 (0.64) | 0.97 (0.50) |
| vas [m/s] | 0.8375 | 1.073 | 0.5627 | 0.9538 | 1.3 | 1.363 | 0.67 | 0.76 (0.67) | 0.97 (0.51) |

pr: raw negative values member 21.6%, 6a det 30.2% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 9.1%, 6a det 18.1%, member 10.2%; mean wet intensity 1.10 / 0.52 / 0.82 mm/h; p99.9 8.45 / 4.12 / 4.70 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| fin_ep04 | 40 | 7.59 | 7.59 | 1.05e-03 | 1.0 | 19.5 |

Extrapolated with fin_ep04: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
