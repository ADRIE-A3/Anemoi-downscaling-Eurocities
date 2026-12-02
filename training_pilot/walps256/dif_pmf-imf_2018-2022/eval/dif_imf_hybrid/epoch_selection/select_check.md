# 6b select check: diff6b_hybrid_x_parent

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_parent), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## ep01: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.857 | 1.123 | 0.9661 | 1.464 | 0.39 | 0.74 (0.69) | 1.08 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1588 | 0.2239 | 0.6737 | 0.9026 | 0.31 | 0.57 (0.59) | 1.61 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 122.6 | 145.3 | 130.9 | 189.7 | 0.25 | 0.76 (0.85) | 1.10 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.945 | 1.386 | 1.32 | 1.659 | 0.57 | 0.92 (0.87) | 0.98 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.6879 | 1.243 | 1.379 | 1.678 | 0.79 | 0.97 (0.64) | 1.10 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.7453 | 1.312 | 1.326 | 1.8 | 0.75 | 1.07 (0.66) | 1.11 (0.52) |

pr: raw negative values member 7.5%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 23.6%; mean wet intensity 1.23 / 0.62 / 0.89 mm/h; p99.9 9.74 / 5.17 / 10.32 mm/h.

## ep02: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.5496 | 0.8052 | 0.9661 | 1.077 | 0.51 | 0.63 (0.69) | 1.07 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1028 | 0.1381 | 0.6737 | 0.7355 | 0.38 | 0.60 (0.59) | 0.80 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 104.8 | 125.2 | 130.9 | 169 | 0.25 | 0.76 (0.85) | 1.18 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.8573 | 1.285 | 1.32 | 1.528 | 0.60 | 0.92 (0.87) | 1.02 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.7305 | 1.135 | 1.379 | 1.639 | 0.56 | 0.74 (0.64) | 1.09 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.8474 | 1.234 | 1.326 | 1.757 | 0.49 | 0.83 (0.66) | 1.08 (0.52) |

pr: raw negative values member 44.7%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 8.0%; mean wet intensity 1.23 / 0.62 / 1.01 mm/h; p99.9 9.74 / 5.17 / 4.91 mm/h.

## ep03: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.5225 | 0.7836 | 0.9661 | 1.024 | 0.55 | 0.67 (0.69) | 1.02 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1043 | 0.1481 | 0.6737 | 0.7411 | 0.38 | 0.65 (0.59) | 0.90 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 96.6 | 118.6 | 130.9 | 161.3 | 0.28 | 0.71 (0.85) | 0.98 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.8437 | 1.259 | 1.32 | 1.556 | 0.58 | 0.91 (0.87) | 1.00 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.6123 | 0.9855 | 1.379 | 1.452 | 0.60 | 0.72 (0.64) | 0.96 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5911 | 0.9648 | 1.326 | 1.411 | 0.62 | 0.72 (0.66) | 0.97 (0.52) |

pr: raw negative values member 6.4%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 10.0%; mean wet intensity 1.23 / 0.62 / 0.94 mm/h; p99.9 9.74 / 5.17 / 4.96 mm/h.

## ep04: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.5085 | 0.7934 | 0.9661 | 1.044 | 0.59 | 0.71 (0.69) | 1.05 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1009 | 0.1484 | 0.6737 | 0.7341 | 0.41 | 0.68 (0.59) | 0.91 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 90.97 | 115.9 | 130.9 | 155.7 | 0.33 | 0.75 (0.85) | 1.00 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.7247 | 1.169 | 1.32 | 1.409 | 0.68 | 0.92 (0.87) | 0.99 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.5829 | 0.975 | 1.379 | 1.429 | 0.64 | 0.73 (0.64) | 0.97 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5733 | 0.9657 | 1.326 | 1.39 | 0.66 | 0.76 (0.66) | 0.97 (0.52) |

pr: raw negative values member 21.2%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 10.5%; mean wet intensity 1.23 / 0.62 / 0.94 mm/h; p99.9 9.74 / 5.17 / 5.21 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| ep01 | 40 | 7.58 | 7.58 | 1.05e-03 | 1.0 | 19.1 |
| ep02 | 40 | 7.58 | 7.58 | 1.05e-03 | 1.0 | 17.5 |
| ep03 | 40 | 7.60 | 7.60 | 1.06e-03 | 1.0 | 17.9 |
| ep04 | 40 | 7.58 | 7.58 | 1.05e-03 | 1.0 | 18.2 |

Extrapolated with ep01: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
