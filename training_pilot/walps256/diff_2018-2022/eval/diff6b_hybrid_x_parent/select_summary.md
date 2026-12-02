# Epoch selection diff6b_hybrid_x_parent (D6b-10)

Selection set: odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members. S = mean over variables of CRPS(epoch) / CRPS(last epoch); lower is better.

**Chosen epoch: 4** (best 4, S = 1.0000; last 4; rule: best only if S < 0.99). Checkpoint: `output/diff6b_hybrid_x_parent/checkpoint/e9eb19c4d6f549338bbb695b6a8abd06/inference-anemoi-by_epoch-epoch_003-step_017520.ckpt`

| epoch | S | CRPS/6a MAE huss | CRPS/6a MAE pr | CRPS/6a MAE psl | CRPS/6a MAE tas | CRPS/6a MAE uas | CRPS/6a MAE vas |
|---|---|---|---|---|---|---|---|
| 1 | 1.3983 | 1.311 | 1.062 | 1.313 | 0.971 | 0.792 | 0.879 |
| 2 | 1.1943 | 0.841 | 0.688 | 1.123 | 0.881 | 0.841 | 0.999 |
| 3 | 1.0613 | 0.799 | 0.697 | 1.035 | 0.867 | 0.705 | 0.697 |
| 4 | 1.0000 | 0.778 | 0.675 | 0.974 | 0.745 | 0.671 | 0.676 |

| var | best epoch (own CRPS) | CRPS/6a MAE chosen | CRPS/6a MAE last | spread-skill chosen | fine-std ratio chosen |
|---|---|---|---|---|---|
| huss | 4 | 0.778 | 0.778 | 0.59 | 0.71 |
| pr | 4 | 0.675 | 0.675 | 0.41 | 0.68 |
| psl | 4 | 0.974 | 0.974 | 0.33 | 0.75 |
| tas | 4 | 0.745 | 0.745 | 0.68 | 0.92 |
| uas | 4 | 0.671 | 0.671 | 0.64 | 0.73 |
| vas | 4 | 0.676 | 0.676 | 0.66 | 0.76 |

CRPS/6a MAE < 1: the ensemble beats the 6a deterministic twin on the same hours (CRPS of one value = MAE).
