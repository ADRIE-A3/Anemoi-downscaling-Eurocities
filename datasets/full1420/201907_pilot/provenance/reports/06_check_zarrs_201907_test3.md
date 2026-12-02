# 06 zarr checks — 201907 (TEST, 3 dates)

Script: scripts/06_check_zarrs.py; runtime 19 s; overall: **PASS**

| id | check | result | detail |
|---|---|---|---|
| C1 | dates | PASS | 744 dates 2019-07-01T01:00:00 .. 2019-08-01T00:00:00, steps(s)=[np.int64(3600)], identical in all 4=True |
| C2 | variables/metadata | PASS | y/x variables=['huss', 'pr', 'psl', 'tas', 'uas', 'vas']; f variables=['cos_julian_day', 'cos_latitude', 'cos_local_time', 'cos_longitude', 'insolation', 'land_fraction_nolakes', 'orog', 'orog_diff', 'sea_fraction', 'sfturf', 'sin_julian_day', 'sin_latitude', 'sin_local_time', 'sin_longitude']; missing_dates empty; field_shapes y [1420, 1420] x [287, 287] |
| C3 | grid / point order | PASS | max /diff/ deg: y_vs_grid=0.00e+00, y_vs_staging=0.00e+00, f_vs_y=0.00e+00, xperf_vs_grid=0.00e+00, xpar_vs_xperf=0.00e+00 |
| C4 | interpolation matrix | PASS | shape (2016400, 82369), nnz/row 4.00, row sums 1.000000..1.000000, max /interp(x lat/lon) - y lat/lon/ = 2.47e-11 deg (bilinear of lat/lon on a Lambert grid: small but not 0) |
| C5 | values (NaN, negative pr/huss) | PASS | 3 dates x 3 datasets checked; problems: none |
| C6 | zarr statistics vs recomputed | PASS | skipped in test mode (needs all dates) |
| C7 | zarr == staging (bit for bit) | PASS | sample dates ['2019-07-01T01:00:00', '2019-07-01T02:00:00']; mismatches: none |
| C8 | f static + forcings | PASS | land_fraction_nolakes: constant=True, ==staging=True; orog: constant=True, ==staging=True; orog_diff: constant=True, ==staging=True; sea_fraction: constant=True, ==staging=True; sfturf: constant=True, ==staging=True; land -5.96e-06..100.0000, sea 0.00e+00..100.0000, inland water (100-land-sea) -5.72e-06..100.0000; forcings out of range: none |

## Recomputed statistics (native units)

| dataset | variable | min | max | mean | stdev |
|---|---|---|---|---|---|
| y | huss | 0.001731 | 0.01733 | 0.008522 | 0.002547 |
| y | pr | 0 | 0.002613 | 2.494e-06 | 2.734e-05 |
| y | psl | 1.002e+05 | 1.036e+05 | 1.019e+05 | 578.7 |
| y | tas | 267.1 | 305.8 | 290.7 | 5.286 |
| y | uas | -18.03 | 15.86 | 1.715 | 4.095 |
| y | vas | -17.35 | 12.48 | -0.6058 | 3.157 |
| x-perfect | huss | 0.002196 | 0.01715 | 0.008516 | 0.002533 |
| x-perfect | pr | 0 | 0.001647 | 2.533e-06 | 2.426e-05 |
| x-perfect | psl | 1.002e+05 | 1.033e+05 | 1.019e+05 | 584.8 |
| x-perfect | tas | 271.9 | 305.6 | 290.6 | 5.256 |
| x-perfect | uas | -16.27 | 15.29 | 1.717 | 4.071 |
| x-perfect | vas | -15.61 | 11.11 | -0.615 | 3.149 |
| x-parent | huss | 0.002429 | 0.01805 | 0.00897 | 0.00268 |
| x-parent | pr | 0 | 0.003043 | 2.919e-06 | 4.44e-05 |
| x-parent | psl | 1.002e+05 | 1.032e+05 | 1.019e+05 | 573.5 |
| x-parent | tas | 270.8 | 304.5 | 291 | 5.477 |
| x-parent | uas | -13.96 | 15.08 | 1.474 | 4.065 |
| x-parent | vas | -15.86 | 10.03 | -0.6547 | 3.195 |
