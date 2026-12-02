# 6b even check: diff6b_xperf_on_x_parent

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_parent), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## fin_ep20: 252 hours (2022-02-01T00:00:00 .. 2022-12-31T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6538 | 0.7773 | 0.7203 | 0.8004 | 0.9551 | 1.139 | 0.19 | 0.33 (0.70) | 1.03 (0.66) |
| pr [mm/h] | 0.1232 | 0.1248 | 0.1148 | 0.1275 | 0.5759 | 0.6928 | 0.17 | 0.24 (0.53) | 0.79 (0.53) |
| psl [Pa] | 90.44 | 102.8 | 94.63 | 101.1 | 119.1 | 137.3 | 0.14 | 0.49 (0.84) | 1.09 (0.86) |
| tas [K] | 1.015 | 1.693 | 1.349 | 1.524 | 1.46 | 2.139 | 0.23 | 0.59 (0.86) | 0.89 (0.89) |
| uas [m/s] | 0.8558 | 1.042 | 0.9414 | 1.078 | 1.367 | 1.618 | 0.20 | 0.43 (0.64) | 1.09 (0.50) |
| vas [m/s] | 0.8375 | 1.073 | 0.9704 | 1.11 | 1.3 | 1.626 | 0.21 | 0.46 (0.67) | 1.10 (0.51) |

pr: raw negative values member 29.6%, 6a det 30.2% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 9.1%, 6a det 18.1%, member 10.5%; mean wet intensity 1.10 / 0.52 / 0.97 mm/h; p99.9 8.45 / 4.12 / 7.69 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| fin_ep20 | 40 | 7.55 | 7.55 | 1.05e-03 | 1.0 | 18.3 |

Extrapolated with fin_ep20: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.0 GPU-h per model; one member for all of 2022 9.2 GPU-h.
