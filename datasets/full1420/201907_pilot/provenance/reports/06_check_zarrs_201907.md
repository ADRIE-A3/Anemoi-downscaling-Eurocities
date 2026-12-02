# 06 zarr checks — 201907

Script: scripts/06_check_zarrs.py; runtime 268 s; overall: **PASS**

| id | check | result | detail |
|---|---|---|---|
| C1 | dates | PASS | 744 dates 2019-07-01T01:00:00 .. 2019-08-01T00:00:00, steps(s)=[np.int64(3600)], identical in all 4=True |
| C2 | variables/metadata | PASS | y/x variables=['huss', 'pr', 'psl', 'tas', 'uas', 'vas']; f variables=['cos_julian_day', 'cos_latitude', 'cos_local_time', 'cos_longitude', 'insolation', 'land_fraction_nolakes', 'orog', 'orog_diff', 'sea_fraction', 'sfturf', 'sin_julian_day', 'sin_latitude', 'sin_local_time', 'sin_longitude']; missing_dates empty; field_shapes y [1420, 1420] x [287, 287] |
| C3 | grid / point order | PASS | max /diff/ deg: y_vs_grid=0.00e+00, y_vs_staging=0.00e+00, f_vs_y=0.00e+00, xperf_vs_grid=0.00e+00, xpar_vs_xperf=0.00e+00 |
| C4 | interpolation matrix | PASS | shape (2016400, 82369), nnz/row 4.00, row sums 1.000000..1.000000, max /interp(x lat/lon) - y lat/lon/ = 2.47e-11 deg (bilinear of lat/lon on a Lambert grid: small but not 0) |
| C5 | values (NaN, negative pr/huss) | PASS | 744 dates x 3 datasets checked; problems: none |
| C6 | zarr statistics vs recomputed | PASS | y (period 2019-07-01T01:00:00..2019-07-25T19:00:00): max/min/max diff/=0.00e+00, max/mean diff//stdev=9.8e-14, max rel stdev diff=1.0e-11 [vs all 744 dates: max/mean diff//stdev=0.12]; x-perfect (period 2019-07-01T01:00:00..2019-07-25T19:00:00): max/min/max diff/=0.00e+00, max/mean diff//stdev=7.3e-14, max rel stdev diff=8.2e-12 [vs all 744 dates: max/mean diff//stdev=0.11]; x-parent (period 2019-07-01T01:00:00..2019-07-25T19:00:00): max/min/max diff/=0.00e+00, max/mean diff//stdev=4.8e-14, max rel stdev diff=1.3e-11 [vs all 744 dates: max/mean diff//stdev=0.12] |
| C7 | zarr == staging (bit for bit) | PASS | sample dates ['2019-07-01T01:00:00', '2019-07-16T21:00:00', '2019-07-20T17:00:00', '2019-07-27T07:00:00', '2019-08-01T00:00:00']; mismatches: none |
| C8 | f static + forcings | PASS | land_fraction_nolakes: constant=True, ==staging=True; orog: constant=True, ==staging=True; orog_diff: constant=True, ==staging=True; sea_fraction: constant=True, ==staging=True; sfturf: constant=True, ==staging=True; land -5.96e-06..100.0000, sea 0.00e+00..100.0000, inland water (100-land-sea) -5.72e-06..100.0000; forcings out of range: none |

## Recomputed statistics (native units)

| dataset | variable | min | max | mean | stdev |
|---|---|---|---|---|---|
| y | huss | 0.000988 | 0.02583 | 0.00939 | 0.003319 |
| y | pr | 0 | 0.02619 | 1.097e-05 | 9.647e-05 |
| y | psl | 9.818e+04 | 1.036e+05 | 1.014e+05 | 608.4 |
| y | tas | 254.8 | 323.8 | 293 | 6.772 |
| y | uas | -19.06 | 23.1 | 0.3232 | 3.356 |
| y | vas | -24.26 | 23.37 | -0.9049 | 3.483 |
| x-perfect | huss | 0.00122 | 0.02111 | 0.009389 | 0.003306 |
| x-perfect | pr | 0 | 0.01071 | 1.107e-05 | 8.766e-05 |
| x-perfect | psl | 9.819e+04 | 1.034e+05 | 1.014e+05 | 610 |
| x-perfect | tas | 266.9 | 322.9 | 293 | 6.755 |
| x-perfect | uas | -17.03 | 20.64 | 0.3212 | 3.314 |
| x-perfect | vas | -23.43 | 18.7 | -0.9096 | 3.451 |
| x-parent | huss | 0.0007299 | 0.02282 | 0.00943 | 0.003349 |
| x-parent | pr | 0 | 0.01177 | 1.015e-05 | 7.624e-05 |
| x-parent | psl | 9.822e+04 | 1.034e+05 | 1.014e+05 | 618 |
| x-parent | tas | 261.4 | 323 | 293.2 | 7.011 |
| x-parent | uas | -17.01 | 22.4 | 0.2955 | 3.304 |
| x-parent | vas | -20.44 | 18.38 | -0.874 | 3.409 |
