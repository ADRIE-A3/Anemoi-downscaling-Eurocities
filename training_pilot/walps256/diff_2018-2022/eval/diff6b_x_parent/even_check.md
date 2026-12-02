# 6b even check: diff6b_x_parent

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_parent), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## fin_ep20: 252 hours (2022-02-01T00:00:00 .. 2022-12-31T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6538 | 0.7773 | 0.4598 | 0.8303 | 0.9551 | 0.9925 | 0.84 | 0.91 (0.70) | 1.04 (0.66) |
| pr [mm/h] | 0.1232 | 0.1248 | 0.07881 | 0.1411 | 0.5759 | 0.63 | 0.72 | 0.89 (0.53) | 1.13 (0.53) |
| psl [Pa] | 90.44 | 102.8 | 70.17 | 108.9 | 119.1 | 128.1 | 0.61 | 1.01 (0.84) | 0.96 (0.86) |
| tas [K] | 1.015 | 1.693 | 0.7258 | 1.261 | 1.46 | 1.53 | 0.73 | 0.95 (0.86) | 0.99 (0.89) |
| uas [m/s] | 0.8558 | 1.042 | 0.5473 | 1.028 | 1.367 | 1.415 | 0.85 | 0.91 (0.64) | 0.97 (0.50) |
| vas [m/s] | 0.8375 | 1.073 | 0.5401 | 1.014 | 1.3 | 1.357 | 0.87 | 0.92 (0.67) | 0.96 (0.51) |

pr: raw negative values member 22.8%, 6a det 30.2% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 9.1%, 6a det 18.1%, member 9.8%; mean wet intensity 1.10 / 0.52 / 1.00 mm/h; p99.9 8.45 / 4.12 / 6.69 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| fin_ep20 | 40 | 7.58 | 7.58 | 1.05e-03 | 1.0 | 18.9 |

Extrapolated with fin_ep20: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
