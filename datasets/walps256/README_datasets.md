# datasets/walps256 -- what is in this folder (written 2026-12-02)
Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256
walps256 = the 256 x 256 px (640 km) W-Alps / Po / Gulf of Lion sub-domain. Zarrs are packed into squashfs images (.sqsh) so that
one file sits on Lustre instead of ~44,000 (project file quota). Jobs copy an image into node RAM and mount it (e.g. /walps256_sqsh).

Naming: walps256_zarr_<period>.sqsh = a BUNDLE of the 4 zarrs (y target, x-perfect input, x-parent input, f forcings);
        walps256_x_..., walps256_y_... = an image with ONE extra zarr only (an alternative input x or target y).
Each image has <name>.sqsh.md5 (md5 of the image file) and <name>.manifest.md5 (md5 of every file inside, checked after mounting).

| file | contents | used by |
|---|---|---|
| walps256_zarr_201907.sqsh | pilot July 2019, 4 zarrs | step 4 / 6a pilot |
| walps256_zarr_2018-2022.sqsh | 2018-2022, 4 zarrs, ORIGINAL EUROCITIES (with the TEB 2 m spikes) | 6a, 6b runs |
| walps256_zarr_2018-2022-tebfix.sqsh | 2018-2022, 4 zarrs, TEB-2m-corrected EUROCITIES (y tas/huss fixed, x-perfect re-coarsened; x-parent, f unchanged) | all 6c runs (DATA_SQSH) |
| walps256_x_cityfree_2018-2022-tebfix.sqsh | 1 zarr: eurocities-x-perfect-cityfree-walps256-2018-2022-tebfix.zarr = coarsened TEB-fixed EUROCITIES with the town tile replaced by the nature tile for tas/huss (Tier-1 GIS/analysis/ANEMOI_downscaling/pmf_cityfree) | diff6c_pmf_cityfree (EXTRA_SQSH, mount /cityfree_sqsh) |
| walps256_y_df_2018-2022-tebfix.sqsh | 1 zarr: eurocities-y-df-walps256-2018-2022-tebfix.zarr = DRIFT-FREE target y - LP_100km(y - M.x_parent), pr unchanged (diff_2018-2022/scripts/22_make_ydf_zarr.py) | diff6c_imf_df_x_parent (EXTRA_SQSH, mount /dfy_sqsh) |

Folders:
- data/side/sub_walps256/ : grid side files (interp_x_to_y.npz = bilinear M, grids.npz, indices.json, edge distances, orography, residual statistics)
- data/zarr/ : the UNPACKED July 2019 pilot zarrs (from before the squashfs images; same content as walps256_zarr_201907.sqsh)
- recipes/, reports/ : provenance of the Tier-1 dataset builds (anemoi recipes, check reports)
- pmf_cityfree/ : provenance of the city-free input (README, recipe, reports 01_convert_*, 02_cityfree_*, 03_check_cityfree_zarr.json)
- build_ydf/ : TEMPORARY unpacked build of the drift-free target (to be removed after its image is checked)
- md5_recheck_20261127.log : md5 re-check of the 2018-2022 image (2026-11-27)
