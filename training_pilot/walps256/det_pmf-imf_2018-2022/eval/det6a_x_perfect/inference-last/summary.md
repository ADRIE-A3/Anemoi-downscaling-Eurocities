# 6a evaluation: det6a_x_perfect (inference-last), 2022 (8,759 h)

Checkpoint `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/output/det6a_x_perfect/checkpoint/126ae57d9bf441af8c87e3cc9e521bfc/inference-last.ckpt` (md5 8a0854c9dbb9bb81ef6518265c75642e). Masked 4 corrupt target pixel-hours (D6a-8).

Checks: A grid PASS, B time PASS, C beats bilinear for all variables PASS, D vs training validation ok.

| var | RMSE emulator | RMSE bilinear | ratio | bias emulator | DJF ratio | JJA ratio | city ratio | mountain ratio |
|---|---|---|---|---|---|---|---|---|
| huss [kg/kg] | 0.0001507 | 0.0003144 | 0.479 | 3.44e-08 | 0.462 | 0.488 | 0.409 | 0.470 |
| pr [kg m-2 s-1] | 3.33e-05 | 5.889e-05 | 0.565 | -1e-08 | 0.543 | 0.624 | 0.566 | 0.590 |
| psl [Pa] | 9.384 | 35.83 | 0.262 | -0.00694 | 0.364 | 0.144 | 0.229 | 0.255 |
| tas [K] | 0.3405 | 1.502 | 0.227 | -0.000217 | 0.258 | 0.205 | 0.166 | 0.223 |
| uas [m/s] | 0.213 | 0.6096 | 0.349 | -0.000131 | 0.307 | 0.394 | 0.418 | 0.272 |
| vas [m/s] | 0.2159 | 0.6287 | 0.343 | 1.22e-05 | 0.300 | 0.385 | 0.408 | 0.267 |

pr: 35.1% of emulator values < 0; RMSE after clipping at 0: 3.328e-05.

## Sharpness (smoothing) vs the target

| var | effective resolution emu / bilinear [km] | gradient ratio emu / bilinear | variance kept 5-10 km emu / bil | 10-25 km | 25-50 km |
|---|---|---|---|---|---|
| huss | 5 / 49 | 0.89 / 0.45 | 0.67 / 0.00 | 0.82 / 0.04 | 0.99 / 0.31 |
| pr | 5 / 53 | 0.94 / 0.43 | 0.65 / 0.00 | 0.75 / 0.04 | 0.98 / 0.30 |
| psl | 5 / 49 | 0.95 / 0.40 | 0.91 / 0.00 | 0.95 / 0.03 | 0.99 / 0.31 |
| tas | 5 / 49 | 0.97 / 0.34 | 0.91 / 0.00 | 0.98 / 0.03 | 1.00 / 0.31 |
| uas | 5 / 53 | 0.93 / 0.31 | 0.84 / 0.00 | 0.87 / 0.02 | 0.99 / 0.29 |
| vas | 5 / 53 | 0.93 / 0.31 | 0.84 / 0.00 | 0.87 / 0.02 | 0.99 / 0.30 |

pr placement (FSS useful scale, emulator / bilinear): 0.1 mm/h 2.5 / 2.5 km; 1 mm/h 2.5 / 2.5 km; 5 mm/h 2.5 / 2.5 km
pr cells >= 1 mm/h (per hour, mean area): target (ALARO 2.5 km) 33.7, 325 km2; emulator 26.8, 408 km2; bilinear M·x 4.0, 2731 km2

Files: metrics_*.csv, tails.csv, extremes.csv, coherence.csv, sharpness.csv, pr_fss.csv, maps_rmse.png, spectra.png, spectral_ratio.png, pr_structure.png, samples_*.png, region_masks.png, region_masks.npz, eval.json
