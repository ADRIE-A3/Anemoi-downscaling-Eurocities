# datasets/walps256 -- what is in this folder (v2, 2026-12-02, after the reorganisation)
Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256
walps256 = the 256 x 256 px (640 km) W-Alps / Po / Gulf of Lion sub-domain. Zarrs are packed into squashfs images (.sqsh): one file on Lustre
instead of ~44,000 (file quota). Jobs copy an image into node RAM and mount it (e.g. /walps256_sqsh).

Layout: side/ (shared grid files) + ONE SUBFOLDER PER DATASET, each with the image, <name>.sqsh.md5 (md5 of the image), <name>.manifest.md5
(md5 of every file inside, checked after mounting), README.md and provenance/ (recipes, build/check reports).
Image naming: walps256_zarr_<period>.sqsh = BUNDLE of 4 zarrs (y target, x-perfect input, x-parent input, f forcings);
walps256_x_... / walps256_y_... = ONE alternative input x or target y, used together with a bundle.

| folder | image | contents | mount point in jobs | used by (run tag) |
|---|---|---|---|---|
| 201907_pilot/ | walps256_zarr_201907.sqsh | July 2019, 4 zarrs | /walps256_sqsh | det_pmf_201907 |
| 2018-2022_orig/ | walps256_zarr_2018-2022.sqsh | 2018-2022, 4 zarrs, original EUROCITIES (TEB 2 m spikes) | /walps256_sqsh | det6a_*, diff6b_* |
| 2018-2022_tebfix/ | walps256_zarr_2018-2022-tebfix.sqsh | 2018-2022, 4 zarrs, TEB-2m-corrected (y tas/huss fixed, x-perfect re-coarsened; x-parent, f unchanged) | /walps256_sqsh (DATA_SQSH) | all diff6c_* |
| 2018-2022_tebfix_x_cityfree/ | walps256_x_cityfree_2018-2022-tebfix.sqsh | x-perfect with town tile -> nature tile for tas/huss (built on Tier-1, GIS/analysis/ANEMOI_downscaling/pmf_cityfree) | /cityfree_sqsh | diff6c_pmf_cityfree |
| 2018-2022_tebfix_x_urbaug/ | walps256_x_urbaug_2018-2022-tebfix.sqsh | x_cf + a*(x_std - x_cf) for tas/huss; 20 % a=0, 20 % a=1, 60 % smooth field (sigma 3 cells, U(0,1.25)) (dif_pmf-imf_2018-2022/scripts/26_make_urbaug_x_zarr.py) | /urbaug_sqsh | diff6c_pmf_urbaug |
| 2018-2022_tebfix_y_driftfree/ | walps256_y_df_2018-2022-tebfix.sqsh | drift-free target y - LP_100km(y - M.x_parent), pr unchanged (dif_pmf-imf_2018-2022/scripts/22_make_ydf_zarr.py) | /dfy_sqsh | diff6c_imf_df_x_parent |

side/ : interp_x_to_y.npz (bilinear M), grids.npz, indices.json, edge distances, orog_fine_sub.npy, residual statistics (was data/side/sub_walps256).

Compatibility symlinks (2026-12-02): the old flat image paths datasets/walps256/walps256_*.sqsh / .sqsh.md5 / .manifest.md5 and
data/side/sub_walps256 point to the new places. The unpacked July-2019 zarrs (data/zarr) were deleted: identical to walps256_zarr_201907.sqsh
(diff -rq, 3080 files). 201907_pilot has an image md5 (made 2026-12-02) but no manifest.
New images: Tier-1 transfer scripts (dataset_generation/scripts/10_transfer_to_lumi.sh, pmf_cityfree/scripts/04_transfer_to_lumi.sh) and
scripts 22/26 still write to the flat folder; move a new image into its own subfolder after its md5 check.
