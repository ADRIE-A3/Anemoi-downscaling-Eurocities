# Noise tests, drift-free v3, cross test (summer block 2022-07-23..08-05, 5 members, vs TEB-fixed target)

Source: LUMI eval/summary/coherent_summary_*.json, member_saturation.json, uhi_cities_6c.json; even months from eval/<model>/even_tf*/summary.json. Extracted 2026-12-03.

Hourly change = std of hourly change, member / target (1 = right). Target values: tas lag-1 0.86, huss lag-1 0.88, pr daily q99.9 30.6 mm, wet spell 2.25 h, tropical nights 7.6.

## A. Sampler (noise) tests and target versions

| setup | hourly chg tas | huss | uas | pr | lag-1 tas | lag-1 huss | pr q99.9 | wet spell h | pr var 5–10 km | CRPS tas (K) | CRPS huss (g/kg) | Tmin bias (K) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2, AR(1) τ 6 h | 0.89 | 1.47 | 0.71 | 0.72 | 0.82 | 0.85 | 32.1 | 2.87 | 0.64 | 1.035 | 0.870 | +1.00 |
| v2, per-variable τ | 0.89 | 1.33 | 0.78 | 0.93 | 0.82 | 0.87 | 24.6 | 2.09 | 0.62 | 1.035 | 0.867 | +1.00 |
| v2, AR(1) τ 6 h + churn 2.5 | 1.05 | 3.35 | 1.15 | 1.21 | 0.38 | 0.39 | 23.6 | 1.50 | 0.81 | 1.021 | 0.958 | +0.77 |
| v2, per-variable τ + churn 2.5 | 1.05 | 3.33 | 1.15 | 1.22 | 0.38 | 0.39 | 22.8 | 1.49 | 0.80 | 1.021 | 0.957 | +0.77 |
| v1, AR(1) τ 6 h | 0.89 | 0.98 | 0.70 | 0.73 | 0.82 | 0.81 | 28.8 | 2.52 | 0.54 | 1.037 | 0.877 | +1.00 |
| v3, AR(1) τ 6 h | 0.89 | 1.06 | 0.70 | 0.81 | 0.82 | 0.82 | 31.9 | 2.56 | 0.64 | 1.038 | 0.860 | +1.00 |
| v3, per-variable τ | 0.89 | 1.01 | 0.78 | 1.03 | 0.82 | 0.84 | 23.9 | 1.79 | 0.64 | 1.038 | 0.860 | +1.00 |

## B. Cross test (input = EUROCITIES coarsened to 12.5 km, AR(1) τ 6 h, summer block); target-detail lag-1 here: tas 0.68, huss 0.56

| model | CRPS tas | spread/skill tas | Tmin bias | Tmax bias | lag-1 tas | pr q99.9 | night UHI MAE / bias (15 cities) |
|---|---|---|---|---|---|---|---|
| dif_imf on coarsened | 0.811 | 0.75 | -1.55 | -0.57 | 0.85 | 24.8 | 0.28 / +0.28 |
| drift-free v2 on coarsened | 0.308 | 0.83 | -0.02 | -0.04 | 0.81 | 24.3 | 0.19 / +0.12 |
| dif_pmf (control) on coarsened, indep. noise | 0.122 | 0.96 | -0.05 | +0.06 | 0.53 | 29.2 | 0.08 / +0.07 (own input, indep. noise) |

Even months 2022 (4 members, independent noise), CRPS tas / huss (g/kg) and large-scale tas departure sc100:

| model / input | CRPS tas | CRPS huss | spread/skill tas | sc100 tas |
|---|---|---|---|---|
| dif_imf on coarsened | 0.559 | 0.292 | 0.97 | 1.17 |
| drift-free v2 on coarsened | 0.269 | 0.313 | 1.02 | 0.13 |
| dif_pmf on coarsened | 0.116 | 0.064 | 0.99 | 0.07 |

## C. Humidity of the drift-free versions

| version | RH>1.02 summer / even | dry rain (RH<0.7 at ≥1 mm/h) summer / even | sc100 huss even (g/kg) | huss hourly chg (AR6) | CRPS huss (g/kg) vs drift-free target (even) | night UHI MAE / bias (AR6) |
|---|---|---|---|---|---|---|
| v1 | 0.66 % / 2.32 % | 9.6 % / 2.3 % | 0.09 | 0.98 | 0.188 | 0.28 / −0.06 |
| v2 | 0.02 % / 0.11 % | 2.3 % / 1.2 % | 0.78 | 1.47 | 0.338 | 0.28 / −0.06 |
| v3 | 0.09 % / 0.36 % | 10.4 % / 2.5 % | 0.10 | 1.06 | 0.195 | 0.28 / −0.09 |
| target y (EUROCITIES) | 0 % / 0 % | 3.7 % (summer) | – | 1 | – | – |

Note: the CRPS vs drift-free target uses the v1 drift-free target for all three rows (only huss differs between versions).
