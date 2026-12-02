# pmf_cityfree: a pmf (perfect-model) training input without the EUROCITIES urban (TEB) signal

Folder: /dodrio/scratch/projects/2022_200/project_output/RMIB-UGent/vsc45381_leon/GIS/analysis/ANEMOI_downscaling/pmf_cityfree
Thread: ANEMOI_downscaling, step 6c design (LUMI report docs/report_6b_baseline.md, section 9 and conceptual insight 2).

## Why
The pmf diffusion model applied to EUR-12 (dif_pmf_on_parent) adds about +1 K of night urban warming inside the
12.5 km cell, but not the warming of the city's 12.5 km cell itself: in training that was always already in the
coarsened EUROCITIES input (TEB warming averaged into the cell). EUR-12 has TEB but with weak settings at 12 km, and
the EURO-CORDEX RCMs treat cities differently (scheme / none / parameterisation). Idea (option A1): coarsen a
city-free field, so the model must learn the whole urban effect from the 2.5 km urban fraction (sfturf).

City-free field per variable (town tile replaced by the nature tile, f_town = sfturf/100):
    x_cityfree = x_grid + f_town * (x_isba - x_teb)          (grid = fraction-weighted tile mean, TEB_T2M_fix D2)

## Data
| variable | grid | town tile | nature tile |
|---|---|---|---|
| tas | output_tebfix/tas | output_tebfix/tas_teb | output/tas_isba (2018-2022, exists) |
| huss | output_tebfix/huss | output_tebfix/huss_teb | output/huss_isba (converted here, step 1) |
Wind, pressure and rain have no 2 m tile split; they stay as they are.

## Scripts (scripts/)
| script | what | writes |
|---|---|---|
| 01_convert_huss_isba.py + .sbatch | FA -> CF of SFX.Q2M_ISBA with readFA (copy of TEB_T2M_fix 16b) | CF_output/.../output/huss_isba/; reports/01_convert_YYYYMM.json |

## Run log
- 2026-12-01: folder created; step 1 pilot 2018-02, then the other 59 months in 3 jobs (afterok on the pilot).
