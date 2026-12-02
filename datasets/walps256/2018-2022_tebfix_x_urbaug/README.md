# datasets/walps256/2018-2022_tebfix_x_urbaug

ONE zarr: urban-augmented x-perfect, x_cf + a*(x_std - x_cf) for tas/huss (20 % of hours a=0, 20 % a=1, 60 % a smooth random field, sigma 3 coarse cells, U(0,1.25); mean a 0.58). Built on LUMI by training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/26_make_urbaug_x_zarr.py (slurm/make_urbaug_zarr.sbatch); report in provenance/. Mount /urbaug_sqsh; used by diff6c_pmf_urbaug.

Files: image (.sqsh), <name>.sqsh.md5, <name>.manifest.md5 (if present), provenance/. Overview: ../README_datasets.md (written 2026-12-02).
