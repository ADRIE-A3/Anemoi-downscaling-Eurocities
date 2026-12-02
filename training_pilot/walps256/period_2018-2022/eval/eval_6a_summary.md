# Step 6a summary (walps256, train 2018-2021, evaluated on 2022; label inference-last)

## Held-out 2022 RMSE (corrupt huss pixel-hours masked, D6a-8)

| var | bilinear (perfect) | x_perfect | ratio | bilinear (parent) | x_parent | ratio | x_parent / x_perfect RMSE |
|---|---|---|---|---|---|---|---|
| huss | 0.0003144 | 0.0001507 | 0.479 | 0.001142 | 0.0009821 | 0.860 | 6.52 |
| pr | 5.889e-05 | 3.33e-05 | 0.565 | 0.0001739 | 0.0001515 | 0.871 | 4.55 |
| psl | 35.83 | 9.384 | 0.262 | 151 | 126.9 | 0.840 | 13.53 |
| tas | 1.502 | 0.3405 | 0.227 | 2.419 | 1.418 | 0.586 | 4.16 |
| uas | 0.6096 | 0.213 | 0.349 | 1.61 | 1.391 | 0.864 | 6.53 |
| vas | 0.6287 | 0.2159 | 0.343 | 1.582 | 1.313 | 0.830 | 6.08 |

## RMSE ratio emulator / bilinear by season and region

| var | input | DJF | MAM | JJA | SON | city | suburban | rural_lowland | mountain | coast | sea | edge 0-10 km | edge >=100 km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| huss | x_perfect | 0.462 | 0.448 | 0.488 | 0.498 | 0.409 | 0.483 | 0.555 | 0.470 | 0.330 | 0.415 | 0.521 | 0.468 |
| huss | x_parent | 0.831 | 0.859 | 0.890 | 0.792 | 0.895 | 0.882 | 0.938 | 0.704 | 0.878 | 0.863 | 0.900 | 0.819 |
| pr | x_perfect | 0.543 | 0.591 | 0.624 | 0.504 | 0.566 | 0.569 | 0.552 | 0.590 | 0.544 | 0.515 | 0.618 | 0.575 |
| pr | x_parent | 0.876 | 0.904 | 0.819 | 0.890 | 0.875 | 0.861 | 0.867 | 0.852 | 0.892 | 0.894 | 0.871 | 0.887 |
| psl | x_perfect | 0.364 | 0.330 | 0.144 | 0.284 | 0.229 | 0.220 | 0.322 | 0.255 | 0.275 | 0.614 | 0.335 | 0.252 |
| psl | x_parent | 0.817 | 0.795 | 0.895 | 0.895 | 0.863 | 0.855 | 0.891 | 0.770 | 0.855 | 0.866 | 0.886 | 0.818 |
| tas | x_perfect | 0.258 | 0.215 | 0.205 | 0.228 | 0.166 | 0.175 | 0.306 | 0.223 | 0.225 | 0.252 | 0.274 | 0.221 |
| tas | x_parent | 0.528 | 0.514 | 0.670 | 0.594 | 0.519 | 0.541 | 0.768 | 0.464 | 0.714 | 0.807 | 0.719 | 0.519 |
| uas | x_perfect | 0.307 | 0.336 | 0.394 | 0.335 | 0.418 | 0.407 | 0.461 | 0.272 | 0.316 | 0.390 | 0.449 | 0.321 |
| uas | x_parent | 0.838 | 0.883 | 0.855 | 0.881 | 0.824 | 0.830 | 0.862 | 0.677 | 0.819 | 0.916 | 0.879 | 0.825 |
| vas | x_perfect | 0.300 | 0.336 | 0.385 | 0.331 | 0.408 | 0.405 | 0.441 | 0.267 | 0.328 | 0.402 | 0.417 | 0.322 |
| vas | x_parent | 0.793 | 0.847 | 0.833 | 0.847 | 0.807 | 0.798 | 0.851 | 0.620 | 0.817 | 0.900 | 0.886 | 0.774 |

## Checks

- det6a_x_perfect: A grid True, B time True, C beats bilinear (all vars) True, D vs training validation warn=False; masked pixel-hours 4
- det6a_x_parent: A grid True, B time True, C beats bilinear (all vars) True, D vs training validation warn=False; masked pixel-hours 4

## Overfitting check (O12 rule in the script header) from the per-epoch validation RMSE

- det6a_x_perfect huss: best 0.0002178 at step 43799, last 0.0002178 (+0.0%), 0 validations after the best -> not confirmed
- det6a_x_perfect pr: best 3.317e-05 at step 39419, last 3.331e-05 (+0.4%), 1 validations after the best -> not confirmed
- det6a_x_perfect psl: best 9.385 at step 43799, last 9.385 (+0.0%), 0 validations after the best -> not confirmed
- det6a_x_perfect tas: best 0.3405 at step 43799, last 0.3405 (+0.0%), 0 validations after the best -> not confirmed
- det6a_x_perfect uas: best 0.2131 at step 43799, last 0.2131 (+0.0%), 0 validations after the best -> not confirmed
- det6a_x_perfect vas: best 0.216 at step 43799, last 0.216 (+0.0%), 0 validations after the best -> not confirmed
- det6a_x_parent huss: best 0.0009444 at step 13139, last 0.0009953 (+5.4%), 7 validations after the best -> OVERFITS
- det6a_x_parent pr: best 0.0001498 at step 30659, last 0.0001515 (+1.2%), 3 validations after the best -> not confirmed
- det6a_x_parent psl: best 123.7 at step 30659, last 127 (+2.7%), 3 validations after the best -> not confirmed
- det6a_x_parent tas: best 1.401 at step 35039, last 1.418 (+1.2%), 2 validations after the best -> not confirmed
- det6a_x_parent uas: best 1.371 at step 35039, last 1.391 (+1.4%), 2 validations after the best -> not confirmed
- det6a_x_parent vas: best 1.304 at step 35039, last 1.313 (+0.7%), 2 validations after the best -> not confirmed
