# Scorecard of the fine-tune round (script 31, v1 2026-12-02)

Errors: 0 = like the target. Ranked rows: spread/skill, time statistics, daily statistics, small-scale variance, UHI, humidity (where available). CRPS rows are shown, not ranked.

## (a) imf models (trained on EUR-12 input)

| metric | dif_imf | dif_imf AR(1) | imf drift-free | imf drift-free AR(1) |
|---|---|---|---|---|
| CRPS tas vs drift-free [K] * | 0.663 | 0.663 | 0.283 | 0.283 |
| CRPS tas vs TEB-fixed [K] * | 0.726 | 0.726 | 1.05 | 1.05 |
| CRPS huss vs drift-free [g/kg] * | 0.323 | 0.323 | 0.188 | 0.188 |
| CRPS huss vs TEB-fixed [g/kg] * | 0.46 | 0.46 | 0.593 | 0.593 |
| CRPS psl vs drift-free [Pa] * | 47.7 | 47.7 | 9.98 | 9.98 |
| CRPS psl vs TEB-fixed [Pa] * | 70.2 | 70.2 | 88.7 | 88.7 |
| CRPS uas vs drift-free [m/s] * | 0.458 | 0.458 | 0.301 | 0.301 |
| CRPS uas vs TEB-fixed [m/s] * | 0.547 | 0.547 | 0.69 | 0.69 |
| CRPS pr vs drift-free [mm/h] * | 0.0752 | 0.0752 | 0.0775 | 0.0775 |
| CRPS pr vs TEB-fixed [mm/h] * | 0.0788 | 0.0788 | 0.0761 | 0.0761 |
| spread/skill tas vs drift-free | 0.827 | 0.827 | 0.975 | 0.975 |
| spread/skill huss vs drift-free | 1.12 | 1.12 | 1.02 | 1.02 |
| spread/skill pr vs drift-free | 0.871 | 0.871 | 0.793 | 0.793 |
| hourly change tas (ratio) | 1.47 | 0.992 | 1.06 | 0.888 |
| hourly change huss (ratio) | 3.34 | 1.37 | 1.89 | 0.979 |
| hourly change uas (ratio) | 1.74 | 0.797 | 1.17 | 0.703 |
| hourly change pr (ratio) | 1.33 | 0.817 | 1.2 | 0.727 |
| lag-1 tas | 0.347 | 0.85 | 0.349 | 0.825 |
| lag-1 huss | 0.239 | 0.847 | 0.196 | 0.811 |
| Tmin bias [K] | -1.28 | -0.559 | 0.753 | 0.999 |
| Tmax bias [K] | 0.0779 | -0.48 | 0.461 | 0.184 |
| tropical nights | 5.92 | 6.82 | 8.32 | 8.47 |
| daily pr q99.9 [mm] | 23.5 | 33.8 | 19.9 | 28.8 |
| wet-spell length [h] | 1.42 | 2.75 | 1.33 | 2.52 |
| pr variance 5-10 km (ratio) | 0.723 | 0.589 | 0.668 | 0.541 |
| tas variance 5-10 km (ratio) | 1.08 | 1.02 | 1.09 | 1.01 |
| night UHI MAE, 15 cities [K] | 0.277 | 0.208 | 0.279 | 0.284 |
| night UHI bias [K] | 0.275 | 0.185 | 0.00224 | -0.0626 |
| RH > 1.02 [% px-h] | 0.0182 | 0.0162 | 0.742 | 0.662 |
| **score (lower = better)** | **0.65** | **0.32** | **0.54** | **0.35** |

## (b) pmf models applied to EUR-12 input

| metric | dif_pmf on EUR-12 | dif_pmf on EUR-12 AR(1) | pmf control on EUR-12 | pmf city-free on EUR-12 | pmf urban-aug on EUR-12 | pmf urban-aug on EUR-12 AR(1) |
|---|---|---|---|---|---|---|
| CRPS tas vs drift-free [K] * | 0.691 | 0.691 | 0.687 | 0.688 | 0.68 | 0.68 |
| CRPS tas vs TEB-fixed [K] * | 1.35 | 1.35 | 1.34 | 1.34 | 1.34 | 1.34 |
| CRPS huss vs drift-free [g/kg] * | 0.309 | 0.309 | 0.308 | 0.307 | 0.307 | 0.307 |
| CRPS huss vs TEB-fixed [g/kg] * | 0.72 | 0.72 | 0.718 | 0.718 | 0.718 | 0.718 |
| CRPS psl vs drift-free [Pa] * | 19.2 | 19.2 | 19.1 | 19.1 | 19 | 19 |
| CRPS psl vs TEB-fixed [Pa] * | 94.6 | 94.6 | 94.4 | 94.4 | 94.4 | 94.4 |
| CRPS uas vs drift-free [m/s] * | 0.558 | 0.558 | 0.555 | 0.555 | 0.555 | 0.555 |
| CRPS uas vs TEB-fixed [m/s] * | 0.941 | 0.941 | 0.938 | 0.938 | 0.938 | 0.938 |
| CRPS pr vs drift-free [mm/h] * | 0.0993 | 0.0993 | 0.0991 | 0.0991 | 0.0991 | 0.0991 |
| CRPS pr vs TEB-fixed [mm/h] * | 0.115 | 0.115 | 0.115 | 0.115 | 0.115 | 0.115 |
| spread/skill tas vs drift-free | 0.376 | 0.376 | 0.389 | 0.39 | 0.394 | 0.394 |
| spread/skill huss vs drift-free | 0.379 | 0.379 | 0.394 | 0.393 | 0.394 | 0.394 |
| spread/skill pr vs drift-free | 0.206 | 0.206 | 0.209 | 0.209 | 0.212 | 0.212 |
| hourly change tas (ratio) | 1.05 | 0.936 | 1.05 | 1.05 | 1.05 | 0.936 |
| hourly change huss (ratio) | 1.38 | 1.11 | 1.39 | 1.38 | 1.38 | 1.11 |
| hourly change uas (ratio) | 1.03 | 0.894 | 1.03 | 1.03 | 1.03 | 0.896 |
| hourly change pr (ratio) | 1.08 | 1 | 1.09 | 1.09 | 1.09 | 1.01 |
| lag-1 tas | 0.45 | 0.787 | 0.448 | 0.448 | 0.446 | 0.787 |
| lag-1 huss | 0.301 | 0.731 | 0.3 | 0.3 | 0.301 | 0.731 |
| Tmin bias [K] | 0.826 | 0.976 | 0.823 | 0.882 | 0.865 | 1.01 |
| Tmax bias [K] | 0.473 | 0.326 | 0.477 | 0.521 | 0.508 | 0.356 |
| tropical nights | 8.28 | 8.38 | 8.28 | 8.32 | 8.31 | 8.41 |
| daily pr q99.9 [mm] | 37 | 37.9 | 37.1 | 37.1 | 37.2 | 38.2 |
| wet-spell length [h] | 2.57 | 2.87 | 2.55 | 2.55 | 2.55 | 2.86 |
| pr variance 5-10 km (ratio) | 0.594 | 0.531 | 0.62 | 0.622 | 0.643 | 0.586 |
| tas variance 5-10 km (ratio) | 1.19 | 1.13 | 1.19 | 1.2 | 1.2 | 1.14 |
| night UHI MAE, 15 cities [K] | 0.51 | 0.508 | 0.514 | 0.598 | 0.405 | 0.386 |
| night UHI bias [K] | -0.316 | -0.345 | -0.314 | 0.551 | 0.151 | 0.0887 |
| RH > 1.02 [% px-h] | 0.131 | 0.121 | 0.132 | 0.126 | 0.119 | 0.109 |
| **score (lower = better)** | **0.61** | **0.54** | **0.61** | **0.64** | **0.58** | **0.50** |

## (c) best imf vs best pmf

| metric | dif_imf AR(1) | pmf urban-aug on EUR-12 AR(1) |
|---|---|---|
| CRPS tas vs drift-free [K] * | 0.663 | 0.68 |
| CRPS tas vs TEB-fixed [K] * | 0.726 | 1.34 |
| CRPS huss vs drift-free [g/kg] * | 0.323 | 0.307 |
| CRPS huss vs TEB-fixed [g/kg] * | 0.46 | 0.718 |
| CRPS psl vs drift-free [Pa] * | 47.7 | 19 |
| CRPS psl vs TEB-fixed [Pa] * | 70.2 | 94.4 |
| CRPS uas vs drift-free [m/s] * | 0.458 | 0.555 |
| CRPS uas vs TEB-fixed [m/s] * | 0.547 | 0.938 |
| CRPS pr vs drift-free [mm/h] * | 0.0752 | 0.0991 |
| CRPS pr vs TEB-fixed [mm/h] * | 0.0788 | 0.115 |
| spread/skill tas vs drift-free | 0.827 | 0.394 |
| spread/skill huss vs drift-free | 1.12 | 0.394 |
| spread/skill pr vs drift-free | 0.871 | 0.212 |
| hourly change tas (ratio) | 0.992 | 0.936 |
| hourly change huss (ratio) | 1.37 | 1.11 |
| hourly change uas (ratio) | 0.797 | 0.896 |
| hourly change pr (ratio) | 0.817 | 1.01 |
| lag-1 tas | 0.85 | 0.787 |
| lag-1 huss | 0.847 | 0.731 |
| Tmin bias [K] | -0.559 | 1.01 |
| Tmax bias [K] | -0.48 | 0.356 |
| tropical nights | 6.82 | 8.41 |
| daily pr q99.9 [mm] | 33.8 | 38.2 |
| wet-spell length [h] | 2.75 | 2.86 |
| pr variance 5-10 km (ratio) | 0.589 | 0.586 |
| tas variance 5-10 km (ratio) | 1.02 | 1.14 |
| night UHI MAE, 15 cities [K] | 0.208 | 0.386 |
| night UHI bias [K] | 0.185 | 0.0887 |
| RH > 1.02 [% px-h] | 0.0162 | 0.109 |
| **score (lower = better)** | **0.32** | **0.50** |

* = shown, not ranked. AR(1) rows reuse the hour-by-hour scores of the same model with independent noise.
best imf: dif_imf AR(1); best pmf: pmf urban-aug on EUR-12 AR(1)
