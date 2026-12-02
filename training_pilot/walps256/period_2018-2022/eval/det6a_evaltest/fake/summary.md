# 6a evaluation: det6a_evaltest (fake), 2022 (8,759 h)

Checkpoint `FAKE (y+M.x)/2` (md5 none). Masked 4 corrupt target pixel-hours (D6a-8).

Checks: A grid PASS, B time PASS, C beats bilinear for all variables PASS, D vs training validation ok.

| var | RMSE emulator | RMSE bilinear | ratio | bias emulator | DJF ratio | JJA ratio | city ratio | mountain ratio |
|---|---|---|---|---|---|---|---|---|
| huss [kg/kg] | 0.0001572 | 0.0003144 | 0.500 | 3.5e-07 | 0.500 | 0.500 | 0.500 | 0.500 |
| pr [kg m-2 s-1] | 2.945e-05 | 5.889e-05 | 0.500 | 2.03e-09 | 0.500 | 0.500 | 0.500 | 0.500 |
| psl [Pa] | 17.92 | 35.83 | 0.500 | 0.00108 | 0.500 | 0.500 | 0.500 | 0.500 |
| tas [K] | 0.7508 | 1.502 | 0.500 | 0.000145 | 0.500 | 0.500 | 0.500 | 0.500 |
| uas [m/s] | 0.3048 | 0.6096 | 0.500 | 0.000163 | 0.500 | 0.500 | 0.500 | 0.500 |
| vas [m/s] | 0.3144 | 0.6287 | 0.500 | 2.57e-05 | 0.500 | 0.500 | 0.500 | 0.500 |

pr: 0.0% of emulator values < 0; RMSE after clipping at 0: 2.945e-05.
Files: metrics_*.csv, tails.csv, extremes.csv, coherence.csv, maps_rmse.png, spectra.png, samples_*.png, region_masks.png, eval.json
