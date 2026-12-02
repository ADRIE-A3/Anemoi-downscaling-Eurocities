# 6b even check: diff6b_x_perfect

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_perfect), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## fin_ep20: 252 hours (2022-02-01T00:00:00 .. 2022-12-31T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.0938 | 0.1977 | 0.06467 | 0.1337 | 0.1595 | 0.1798 | 1.04 | 1.01 (0.90) | 1.03 (0.90) |
| pr [mm/h] | 0.02067 | 0.03383 | 0.01535 | 0.02917 | 0.1409 | 0.172 | 0.81 | 0.88 (0.84) | 0.96 (0.89) |
| psl [Pa] | 5.495 | 19.3 | 3.799 | 7.305 | 9.999 | 11.4 | 0.89 | 0.98 (0.96) | 0.99 (0.95) |
| tas [K] | 0.1917 | 0.8531 | 0.1163 | 0.2322 | 0.343 | 0.3526 | 0.97 | 0.99 (0.98) | 1.00 (0.97) |
| uas [m/s] | 0.1408 | 0.4073 | 0.09489 | 0.1904 | 0.2186 | 0.2423 | 0.97 | 0.98 (0.93) | 0.99 (0.93) |
| vas [m/s] | 0.1427 | 0.4208 | 0.09621 | 0.1931 | 0.2236 | 0.2495 | 0.97 | 0.98 (0.93) | 0.99 (0.93) |

pr: raw negative values member 22.4%, 6a det 34.6% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 9.1%, 6a det 9.3%, member 9.2%; mean wet intensity 1.10 / 1.08 / 1.10 mm/h; p99.9 8.45 / 8.37 / 8.37 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| fin_ep20 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.7 |

Extrapolated with fin_ep20: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
