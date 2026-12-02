# 6b select check: diff6b_x_parent

Scores on exactly the same hours for the 6a deterministic twin (det6a_x_parent), bilinear and the 6b members. Units: huss g/kg, pr mm/h, psl Pa, tas K, wind m/s. Script: scripts/12_smoke_check_6b.py.


## ep02: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 1.087 | 1.491 | 0.9661 | 1.842 | 0.45 | 0.89 (0.69) | 1.57 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1182 | 0.1412 | 0.6737 | 0.7373 | 0.25 | 0.41 (0.59) | 0.71 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 210.3 | 250.5 | 130.9 | 287.3 | 0.28 | 1.05 (0.85) | 1.66 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.612 | 2.458 | 1.32 | 2.767 | 0.64 | 1.19 (0.87) | 1.29 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.7775 | 1.283 | 1.379 | 1.617 | 0.63 | 0.68 (0.64) | 1.03 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.8961 | 1.446 | 1.326 | 1.765 | 0.64 | 0.76 (0.66) | 1.01 (0.52) |

pr: raw negative values member 49.6%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 5.2%; mean wet intensity 1.23 / 0.62 / 1.26 mm/h; p99.9 9.74 / 5.17 / 7.27 mm/h.

## ep04: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.8188 | 1.16 | 0.9661 | 1.467 | 0.49 | 0.74 (0.69) | 1.16 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1144 | 0.1945 | 0.6737 | 0.753 | 0.61 | 1.08 (0.59) | 1.61 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 105.9 | 139 | 130.9 | 174.8 | 0.40 | 1.12 (0.85) | 1.09 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.02 | 1.618 | 1.32 | 1.887 | 0.68 | 0.89 (0.87) | 0.94 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.8189 | 1.349 | 1.379 | 1.872 | 0.62 | 1.01 (0.64) | 0.96 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.7202 | 1.22 | 1.326 | 1.603 | 0.69 | 0.79 (0.66) | 0.93 (0.52) |

pr: raw negative values member 33.5%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 14.9%; mean wet intensity 1.23 / 0.62 / 0.75 mm/h; p99.9 9.74 / 5.17 / 5.99 mm/h.

## ep06: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.7024 | 1.088 | 0.9661 | 1.332 | 0.60 | 0.91 (0.69) | 1.25 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1084 | 0.1532 | 0.6737 | 0.7358 | 0.52 | 0.98 (0.59) | 0.84 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 155.9 | 194.6 | 130.9 | 233.1 | 0.33 | 1.04 (0.85) | 1.23 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.72 | 2.379 | 1.32 | 2.719 | 0.50 | 0.94 (0.87) | 0.98 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.7135 | 1.293 | 1.379 | 1.734 | 0.77 | 1.05 (0.64) | 1.12 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.7964 | 1.487 | 1.326 | 1.963 | 0.82 | 1.36 (0.66) | 1.24 (0.52) |

pr: raw negative values member 79.0%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 6.8%; mean wet intensity 1.23 / 0.62 / 0.86 mm/h; p99.9 9.74 / 5.17 / 5.40 mm/h.

## ep08: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.5681 | 0.8861 | 0.9661 | 1.114 | 0.61 | 0.83 (0.69) | 1.20 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1058 | 0.1353 | 0.6737 | 0.695 | 0.30 | 0.65 (0.59) | 0.58 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 228.7 | 252.2 | 130.9 | 285.2 | 0.17 | 0.75 (0.85) | 1.14 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.654 | 2.179 | 1.32 | 2.551 | 0.45 | 0.97 (0.87) | 1.09 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.7704 | 1.206 | 1.379 | 1.629 | 0.59 | 0.75 (0.64) | 0.85 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.7269 | 1.126 | 1.326 | 1.583 | 0.55 | 0.76 (0.66) | 0.83 (0.52) |

pr: raw negative values member 28.5%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 6.5%; mean wet intensity 1.23 / 0.62 / 0.74 mm/h; p99.9 9.74 / 5.17 / 3.88 mm/h.

## ep10: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.5386 | 0.8397 | 0.9661 | 1.046 | 0.61 | 0.76 (0.69) | 0.94 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.101 | 0.1404 | 0.6737 | 0.6918 | 0.37 | 0.69 (0.59) | 0.72 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 86.91 | 117.4 | 130.9 | 152.6 | 0.42 | 0.93 (0.85) | 1.08 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.297 | 1.831 | 1.32 | 2.188 | 0.52 | 0.97 (0.87) | 0.98 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.7001 | 1.097 | 1.379 | 1.574 | 0.60 | 0.89 (0.64) | 0.82 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.7214 | 1.084 | 1.326 | 1.542 | 0.54 | 0.84 (0.66) | 0.85 (0.52) |

pr: raw negative values member 15.0%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 9.6%; mean wet intensity 1.23 / 0.62 / 0.67 mm/h; p99.9 9.74 / 5.17 / 3.86 mm/h.

## ep12: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.6555 | 1.074 | 0.9661 | 1.321 | 0.69 | 1.06 (0.69) | 1.17 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.438 | 0.7515 | 0.6737 | 2.094 | 0.62 | 3.14 (0.59) | 4.64 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 156.7 | 201 | 130.9 | 255.1 | 0.35 | 1.30 (0.85) | 1.10 (0.89) |
| tas [K] | 0.9733 | 1.651 | 1.056 | 1.659 | 1.32 | 1.968 | 0.63 | 1.03 (0.87) | 0.98 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.6942 | 1.204 | 1.379 | 1.718 | 0.72 | 0.99 (0.64) | 0.97 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.6453 | 1.173 | 1.326 | 1.55 | 0.83 | 0.96 (0.66) | 1.00 (0.52) |

pr: raw negative values member 17.6%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 24.8%; mean wet intensity 1.23 / 0.62 / 3.23 mm/h; p99.9 9.74 / 5.17 / 20.74 mm/h.

## ep14: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.4981 | 0.8766 | 0.9661 | 1.047 | 0.81 | 0.96 (0.69) | 1.07 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1035 | 0.2136 | 0.6737 | 0.8594 | 0.90 | 1.22 (0.59) | 1.87 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 88.62 | 126.1 | 130.9 | 158.3 | 0.47 | 1.02 (0.85) | 1.05 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.8306 | 1.384 | 1.32 | 1.583 | 0.75 | 1.00 (0.87) | 1.01 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.6225 | 1.112 | 1.379 | 1.523 | 0.78 | 0.96 (0.64) | 1.03 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5985 | 1.088 | 1.326 | 1.477 | 0.81 | 0.92 (0.66) | 1.05 (0.52) |

pr: raw negative values member 43.5%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 12.9%; mean wet intensity 1.23 / 0.62 / 1.30 mm/h; p99.9 9.74 / 5.17 / 12.79 mm/h.

## ep16: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.4995 | 0.8587 | 0.9661 | 1.058 | 0.76 | 0.90 (0.69) | 1.02 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.1106 | 0.2288 | 0.6737 | 0.7984 | 0.87 | 1.15 (0.59) | 1.95 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 84.2 | 116.7 | 130.9 | 149.9 | 0.43 | 0.91 (0.85) | 0.95 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.7762 | 1.296 | 1.32 | 1.535 | 0.73 | 0.95 (0.87) | 0.99 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.5811 | 1.074 | 1.379 | 1.465 | 0.82 | 0.92 (0.64) | 0.99 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5884 | 1.093 | 1.326 | 1.461 | 0.86 | 0.98 (0.66) | 0.98 (0.52) |

pr: raw negative values member 32.3%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 15.4%; mean wet intensity 1.23 / 0.62 / 1.26 mm/h; p99.9 9.74 / 5.17 / 9.92 mm/h.

## ep18: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.4792 | 0.872 | 0.9661 | 1.041 | 0.83 | 0.94 (0.69) | 1.05 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.09965 | 0.1875 | 0.6737 | 0.7897 | 0.82 | 1.04 (0.59) | 1.45 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 75.63 | 118.3 | 130.9 | 144.9 | 0.57 | 1.09 (0.85) | 1.00 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.7021 | 1.272 | 1.32 | 1.418 | 0.85 | 0.99 (0.87) | 0.99 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.5683 | 1.098 | 1.379 | 1.47 | 0.89 | 0.97 (0.64) | 0.99 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5806 | 1.097 | 1.326 | 1.466 | 0.87 | 0.97 (0.66) | 0.98 (0.52) |

pr: raw negative values member 34.5%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 11.3%; mean wet intensity 1.23 / 0.62 / 1.25 mm/h; p99.9 9.74 / 5.17 / 10.14 mm/h.

## ep20: 256 hours (2022-01-01T00:00:00 .. 2022-11-28T18:00:00), 4 members, steps 40; masked pixel-hours 0

| var [unit] | MAE 6a det | MAE bilinear | CRPS ens | MAE 1 member | RMSE 6a det | RMSE ens mean | spread-skill | fine-std ratio member (det) | grad ratio member (det) |
|---|---|---|---|---|---|---|---|---|---|
| huss [g/kg] | 0.6535 | 0.7682 | 0.4721 | 0.8416 | 0.9661 | 1.024 | 0.80 | 0.92 (0.69) | 1.04 (0.67) |
| pr [mm/h] | 0.1495 | 0.1541 | 0.09813 | 0.1631 | 0.6737 | 0.7546 | 0.66 | 0.81 (0.59) | 1.05 (0.51) |
| psl [Pa] | 93.37 | 118.7 | 74.65 | 115.3 | 130.9 | 143.1 | 0.56 | 1.03 (0.85) | 0.98 (0.89) |
| tas [K] | 0.9733 | 1.651 | 0.691 | 1.216 | 1.32 | 1.4 | 0.80 | 0.97 (0.87) | 0.99 (0.89) |
| uas [m/s] | 0.8687 | 1.057 | 0.5691 | 1.055 | 1.379 | 1.462 | 0.82 | 0.91 (0.64) | 0.97 (0.51) |
| vas [m/s] | 0.8483 | 1.08 | 0.5604 | 1.037 | 1.326 | 1.414 | 0.84 | 0.91 (0.66) | 0.97 (0.52) |

pr: raw negative values member 23.0%, 6a det 30.9% (clipped at 0 for all scores). Wet-hour frequency (>= 0.1 mm/h) target 10.1%, 6a det 18.2%, member 9.9%; mean wet intensity 1.23 / 0.62 / 1.11 mm/h; p99.9 9.74 / 5.17 / 7.97 mm/h.

## Sampling cost (per GCD; LUMI bills 1 GPU-h per 2 GCD-h)

| label | steps | s per call (1 member) | s per member-hour | GPU-h per member-hour | peak GPU memory [GB] | first call [s] |
|---|---|---|---|---|---|---|
| ep02 | 40 | 7.60 | 7.60 | 1.06e-03 | 1.0 | 18.6 |
| ep04 | 40 | 7.64 | 7.64 | 1.06e-03 | 1.0 | 19.3 |
| ep06 | 40 | 7.60 | 7.60 | 1.06e-03 | 1.0 | 17.7 |
| ep08 | 40 | 7.61 | 7.61 | 1.06e-03 | 1.0 | 18.2 |
| ep10 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.3 |
| ep12 | 40 | 7.59 | 7.59 | 1.05e-03 | 1.0 | 19.3 |
| ep14 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.4 |
| ep16 | 40 | 7.57 | 7.57 | 1.05e-03 | 1.0 | 18.0 |
| ep18 | 40 | 7.60 | 7.60 | 1.06e-03 | 1.0 | 18.4 |
| ep20 | 40 | 7.56 | 7.56 | 1.05e-03 | 1.0 | 18.3 |

Extrapolated with ep02: selection subset (240 h x 4 members) 1.0 GPU-h per checkpoint; final blocks (4 x 14 d x 24 h x 5 members) 7.1 GPU-h per model; one member for all of 2022 9.2 GPU-h.
