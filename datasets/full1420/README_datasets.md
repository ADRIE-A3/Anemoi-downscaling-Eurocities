# datasets/full1420 -- what is in this folder (v1, 2026-12-02)
Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420
full1420 = the full Eurocities domain at 2.5 km (1420 x 1420 fine cells; x on EUR-12 cells 98-384). Same layout as datasets/walps256.

| folder | image | contents | used by |
|---|---|---|---|
| 201907_pilot/ | full1420_zarr_201907.sqsh (55 GB) | July 2019, 4 zarrs (y, x-perfect, x-parent, f) | training_pilot/full1420/det_memtest_201907 |

side/ : grid_fine1420.nc, grid_fine1440.nc, grid_coarse287.nc, coarsening matrices, edge distance (was data/side).
provenance/ : anemoi recipes and the build/check reports from Tier-1 dataset_generation (05_inspect_*, 06_check_zarrs_*, 07_*).
Compatibility symlinks: full1420_zarr_201907.* and data/side point to the new places.
