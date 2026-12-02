# datasets/walps256/2018-2022_tebfix_y_driftfree

ONE zarr: eurocities-y-df-walps256-2018-2022-tebfix.zarr = drift-free target y_df = y - LP_100km(y - M.x_parent) (DCT low-pass; pr unchanged). Built on LUMI by training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/22_make_ydf_zarr.py (slurm/make_ydf_zarr.sbatch); consistency check scripts/27_check_ydf_consistency.py (eval/summary/ydf_consistency.json); report in provenance/. Mount /dfy_sqsh; used by diff6c_imf_df_x_parent and as the drift-free scoring target.

Files: image (.sqsh), <name>.sqsh.md5, <name>.manifest.md5 (if present), provenance/. Overview: ../README_datasets.md (written 2026-12-02).
