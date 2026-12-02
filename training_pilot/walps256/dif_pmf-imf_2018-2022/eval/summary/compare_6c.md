## A. Hour-by-hour scores, even months 2022 (vs drift-free target; raw-target CRPS in brackets)

| model | CRPS tas K | CRPS psl Pa | CRPS huss g/kg | CRPS uas m/s | CRPS pr mm/h | spread/skill tas | spread/skill huss | sc100 tas K |
|---|---|---|---|---|---|---|---|---|
| dif_imf (6b) | 0.663 (0.726) | 47.7 (70.2) | 0.323 (0.460) | 0.458 (0.547) | 0.075 (0.079) | 0.83 | 1.12 | 1.315 |
| imf drift-free (6c) | 0.283 (1.051) | 10.0 (88.7) | 0.188 (0.593) | 0.301 (0.690) | 0.077 (0.076) | 0.97 | 1.02 | 0.129 |
| dif_pmf on EUR-12 (6b) | 0.691 (1.349) | 19.2 (94.6) | 0.309 (0.720) | 0.558 (0.941) | 0.099 (0.115) | 0.38 | 0.38 | 0.078 |
| pmf control on EUR-12 | 0.687 (1.344) | 19.1 (94.4) | 0.308 (0.718) | 0.555 (0.938) | 0.099 (0.115) | 0.39 | 0.39 | 0.077 |
| pmf city-free on EUR-12 | 0.688 (1.339) | 19.1 (94.4) | 0.307 (0.718) | 0.555 (0.938) | 0.099 (0.115) | 0.39 | 0.39 | 0.121 |
| pmf urban-aug on EUR-12 | 0.680 (1.336) | 19.0 (94.4) | 0.307 (0.718) | 0.555 (0.938) | 0.099 (0.115) | 0.39 | 0.39 | 0.103 |
| pmf control, own input | - (0.116) | - (3.8) | - (0.064) | - (0.094) | - (0.015) | 0.99 | 1.07 | 0.075 |
| pmf city-free, own input | - (0.116) | - (3.8) | - (0.065) | - (0.094) | - (0.015) | 0.99 | 1.07 | 0.118 |
| pmf urban-aug, own input | - (0.117) | - (3.8) | - (0.065) | - (0.094) | - (0.015) | 0.99 | 1.07 | 0.084 |

Own-input rows have no drift-free set (no drift by construction): raw-target scores and raw spread/skill only.

## B. Time statistics, 20 summer days (jja20, vs raw TEB-fixed target)

| model | hourly change tas | hourly change huss | tas lag-1 (target) | Tmin bias K | Tmax bias K | tropical nights (target) | daily pr q99.9 mm (target) | wet spell h (target) | tas var 5-10 km | pr var 5-10 km |
|---|---|---|---|---|---|---|---|---|---|---|
| dif_imf (6b) | 1.47 | 3.34 | 0.35 (0.86) | -1.28 | +0.08 | 5.9 (7.6) | 23.5 (30.6) | 1.42 (2.25) | 1.08 | 0.72 |
| imf drift-free (6c) | 1.06 | 1.89 | 0.35 (0.86) | +0.75 | +0.46 | 8.3 (7.6) | 19.9 (30.6) | 1.33 (2.25) | 1.09 | 0.67 |
| dif_pmf on EUR-12 (6b) | 1.05 | 1.38 | 0.45 (0.86) | +0.83 | +0.47 | 8.3 (7.6) | 37.0 (30.6) | 2.57 (2.25) | 1.19 | 0.59 |
| pmf control on EUR-12 | 1.05 | 1.39 | 0.45 (0.86) | +0.82 | +0.48 | 8.3 (7.6) | 37.1 (30.6) | 2.55 (2.25) | 1.19 | 0.62 |
| pmf city-free on EUR-12 | 1.05 | 1.38 | 0.45 (0.86) | +0.88 | +0.52 | 8.3 (7.6) | 37.1 (30.6) | 2.55 (2.25) | 1.20 | 0.62 |
| pmf urban-aug on EUR-12 | 1.05 | 1.38 | 0.45 (0.86) | +0.86 | +0.51 | 8.3 (7.6) | 37.2 (30.6) | 2.55 (2.25) | 1.20 | 0.64 |
| pmf control, own input | 1.03 | 1.13 | 0.53 (0.68) | -0.05 | +0.06 | 7.5 (7.6) | 29.2 (30.6) | 2.01 (2.25) | 1.07 | 0.84 |
| pmf city-free, own input | 1.03 | 1.13 | 0.53 (0.68) | -0.05 | +0.07 | 7.5 (7.6) | 29.2 (30.6) | 2.01 (2.25) | 1.08 | 0.85 |
| pmf urban-aug, own input | 1.03 | 1.13 | 0.53 (0.68) | -0.04 | +0.08 | 7.5 (7.6) | 29.3 (30.6) | 2.01 (2.25) | 1.08 | 0.86 |
| dif_imf, AR(1) 6 h | 0.99 | 1.37 | 0.85 (0.86) | -0.56 | -0.48 | 6.8 (7.6) | 33.8 (30.6) | 2.75 (2.25) | 1.02 | 0.59 |
| imf drift-free, AR(1) 6 h | 0.89 | 0.98 | 0.83 (0.86) | +1.00 | +0.18 | 8.5 (7.6) | 28.8 (30.6) | 2.52 (2.25) | 1.01 | 0.54 |
| dif_pmf on EUR-12, AR(1) 6 h | 0.94 | 1.11 | 0.79 (0.86) | +0.98 | +0.33 | 8.4 (7.6) | 37.9 (30.6) | 2.87 (2.25) | 1.13 | 0.53 |

hourly change = rms hour-to-hour change of members / of target (1 = right); var 5-10 km = member / target variance at 5-10 km scales.

## C. Night UHI 03 UTC, jja20, 15 cities (city - rural tas, K)

| model | MAE vs target | mean bias | mean member UHI | mean target UHI | mean input UHI |
|---|---|---|---|---|---|
| dif_imf (6b) | 0.28 | +0.27 | 2.45 | 2.18 | 0.56 |
| imf drift-free (6c) | 0.28 | +0.00 | 2.18 | 2.18 | 0.56 |
| pmf control on EUR-12 | 0.51 | -0.31 | 1.86 | 2.18 | 0.56 |
| pmf city-free on EUR-12 | 0.60 | +0.55 | 2.73 | 2.18 | 0.56 |
| pmf urban-aug on EUR-12 | 0.41 | +0.15 | 2.33 | 2.18 | 0.56 |
| pmf control, own input | 0.08 | +0.07 | 2.25 | 2.18 | 0.78 |
| pmf city-free, own input | 0.14 | +0.14 | 2.32 | 2.18 | 0.26 |
| pmf urban-aug, own input | 0.26 | +0.26 | 2.44 | 2.18 | 0.78 |
| imf drift-free, AR(1) 6 h | 0.28 | -0.06 | 2.12 | 2.18 | 0.56 |

Per city: member UHI minus target UHI (K); target UHI in the last column

| city | dif_imf (6b) | imf drift-free (6c) | pmf control on EUR-12 | pmf city-free on EUR-12 | pmf urban-aug on EUR-12 | pmf control, own input | pmf city-free, own input | pmf urban-aug, own input | imf drift-free, AR(1) 6 h | target |
|---|---|---|---|---|---|---|---|---|---|---|
| milan | +0.22 | -0.05 | +0.19 | +1.27 | +0.67 | +0.05 | +0.22 | +0.38 | -0.18 | 2.42 |
| turin | +0.44 | +0.50 | -0.83 | +0.52 | -0.05 | +0.01 | +0.14 | +0.28 | +0.41 | 2.88 |
| lyon | +0.50 | +0.32 | -0.59 | +0.82 | +0.19 | +0.03 | +0.14 | +0.25 | +0.15 | 2.78 |
| marseille | -0.01 | -0.50 | -0.80 | +0.27 | -0.36 | -0.03 | +0.03 | +0.10 | -0.57 | 2.10 |
| genoa | +0.44 | -0.44 | -0.36 | +0.30 | -0.12 | +0.12 | +0.17 | +0.26 | -0.40 | 3.15 |
| zurich | +0.37 | +0.15 | +0.16 | +1.22 | +1.03 | +0.12 | +0.22 | +0.29 | +0.17 | 2.32 |
| geneva | +0.36 | -0.11 | -0.82 | -0.08 | -0.44 | +0.16 | +0.27 | +0.38 | -0.23 | 2.53 |
| nice | +0.15 | -0.17 | -0.64 | +0.16 | -0.28 | -0.00 | +0.03 | +0.13 | -0.22 | 2.12 |
| grenoble | +0.26 | +0.15 | -1.46 | -0.28 | -0.55 | +0.05 | +0.07 | +0.15 | -0.07 | 3.09 |
| bergamo | +0.18 | +0.15 | +0.42 | +1.04 | +0.80 | +0.09 | +0.11 | +0.29 | +0.18 | 1.32 |
| brescia | +0.28 | -0.40 | -0.23 | +0.78 | +0.18 | +0.04 | +0.12 | +0.28 | -0.37 | 1.64 |
| verona | +0.30 | -0.34 | +0.39 | +0.98 | +0.65 | +0.08 | +0.16 | +0.36 | -0.42 | 1.38 |
| bern | +0.18 | +0.30 | +0.18 | +0.75 | +0.44 | +0.24 | +0.34 | +0.40 | +0.20 | 2.42 |
| toulon | +0.22 | -0.06 | -0.48 | +0.18 | -0.10 | +0.07 | +0.12 | +0.26 | -0.15 | 1.45 |
| avignon | +0.24 | +0.53 | +0.16 | +0.33 | +0.23 | +0.04 | +0.03 | +0.07 | +0.55 | 1.08 |

## D. Humidity consistency of the members (script 29; targets on the same hours)

| set | RH>1.02 members | RH>1.02 target y | RH>1.02 drift-free y_df | RH>1.10 members | dry rain members | dry rain y | dry rain y_df |
|---|---|---|---|---|---|---|---|
| imf drift-free / jja20 | 0.74 % | 0.00 % | 0.80 % | 0.184 % | 11.3 % | 3.7 % | 10.9 % |
| imf drift-free / jja20_ar6 | 0.66 % | 0.00 % | 0.80 % | 0.153 % | 9.6 % | 3.7 % | 10.9 % |
| imf drift-free / even20 | 2.32 % | 0.00 % | 2.30 % | 0.251 % | 2.3 % | 1.4 % | 4.4 % |
| dif_imf / jja20 | 0.02 % | 0.00 % | 0.80 % | 0.000 % | 3.4 % | 3.7 % | 10.9 % |
| dif_imf / jja20_ar6 | 0.02 % | 0.00 % | 0.80 % | 0.000 % | 3.0 % | 3.7 % | 10.9 % |
| dif_imf / fin_ep20 | 0.09 % | 0.00 % | 2.30 % | 0.000 % | 1.3 % | 1.4 % | 4.4 % |
| pmf control on EUR-12 / jja20 | 0.13 % | 0.00 % | 0.80 % | 0.003 % | 0.3 % | 3.7 % | 10.9 % |
| pmf control on EUR-12 / even20 | 0.29 % | 0.00 % | 2.30 % | 0.002 % | 0.7 % | 1.4 % | 4.4 % |

dry rain = share of rain pixel-hours (>= 1 mm/h) with RH < 0.7. Sets: jja20 = 2022-07-23..08-05 hourly, 5 members; even20 / fin_ep20 = even months 2022, 252 h, 4 members; _ar6 = AR(1) sampling.

