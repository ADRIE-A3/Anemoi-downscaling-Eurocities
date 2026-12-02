# 6a evaluation: det6a_x_parent (inference-last), 2022 (8,759 h)

Checkpoint `/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/period_2018-2022/output/det6a_x_parent/checkpoint/cd2f0dcc0c3347288cb1a04414f7cc4a/inference-last.ckpt` (md5 a5d3a8db22236dcd969fc8f610bbb030). Masked 4 corrupt target pixel-hours (D6a-8).

Checks: A grid PASS, B time PASS, C beats bilinear for all variables PASS, D vs training validation ok.

| var | RMSE emulator | RMSE bilinear | ratio | bias emulator | DJF ratio | JJA ratio | city ratio | mountain ratio |
|---|---|---|---|---|---|---|---|---|
| huss [kg/kg] | 0.0009821 | 0.001142 | 0.860 | 5.27e-05 | 0.831 | 0.890 | 0.895 | 0.704 |
| pr [kg m-2 s-1] | 0.0001515 | 0.0001739 | 0.871 | -1.05e-06 | 0.876 | 0.819 | 0.875 | 0.852 |
| psl [Pa] | 126.9 | 151 | 0.840 | -4.02 | 0.817 | 0.895 | 0.863 | 0.770 |
| tas [K] | 1.418 | 2.419 | 0.586 | -0.23 | 0.528 | 0.670 | 0.519 | 0.464 |
| uas [m/s] | 1.391 | 1.61 | 0.864 | 0.00891 | 0.838 | 0.855 | 0.824 | 0.677 |
| vas [m/s] | 1.313 | 1.582 | 0.830 | -0.00066 | 0.793 | 0.833 | 0.807 | 0.620 |

pr: 31.0% of emulator values < 0; RMSE after clipping at 0: 0.0001514.

## Sharpness (smoothing) vs the target

| var | effective resolution emu / bilinear [km] | gradient ratio emu / bilinear | variance kept 5-10 km emu / bil | 10-25 km | 25-50 km |
|---|---|---|---|---|---|
| huss | 49 / 46 | 0.66 / 0.44 | 0.37 / 0.00 | 0.48 / 0.03 | 0.52 / 0.32 |
| pr | 640 / 64 | 0.61 / 0.37 | 0.07 / 0.00 | 0.07 / 0.01 | 0.06 / 0.18 |
| psl | 8 / 80 | 0.88 / 0.32 | 0.59 / 0.00 | 0.74 / 0.00 | 0.79 / 0.04 |
| tas | 8 / 46 | 0.89 / 0.32 | 0.70 / 0.00 | 0.91 / 0.01 | 0.95 / 0.24 |
| uas | 80 / 40 | 0.51 / 0.35 | 0.16 / 0.00 | 0.28 / 0.01 | 0.39 / 0.41 |
| vas | 80 / 40 | 0.52 / 0.35 | 0.18 / 0.00 | 0.32 / 0.02 | 0.42 / 0.58 |

pr placement (FSS useful scale, emulator / bilinear): 0.1 mm/h 7.5 / 2.5 km; 1 mm/h 22.5 / 42.5 km; 5 mm/h inf / 162.5 km
pr cells >= 1 mm/h (per hour, mean area): target (ALARO 2.5 km) 33.7, 325 km2; emulator 13.3, 626 km2; bilinear M·x 2.8, 3931 km2

Files: metrics_*.csv, tails.csv, extremes.csv, coherence.csv, sharpness.csv, pr_fss.csv, maps_rmse.png, spectra.png, spectral_ratio.png, pr_structure.png, samples_*.png, region_masks.png, region_masks.npz, eval.json
