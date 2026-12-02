# Epoch selection diff6b_x_perfect (D6b-10)

Selection set: odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members. S = mean over variables of CRPS(epoch) / CRPS(last epoch); lower is better.

**Chosen epoch: 20** (best 20, S = 1.0000; last 20; rule: best only if S < 0.99). Checkpoint: `output/diff6b_x_perfect/checkpoint/e37220f88c564eebaf2df4c332c400f9/inference-anemoi-by_epoch-epoch_019-step_087600.ckpt`

| epoch | S | CRPS/6a MAE huss | CRPS/6a MAE pr | CRPS/6a MAE psl | CRPS/6a MAE tas | CRPS/6a MAE uas | CRPS/6a MAE vas |
|---|---|---|---|---|---|---|---|
| 2 | 1.7650 | 1.155 | 1.127 | 1.247 | 1.276 | 1.164 | 1.159 |
| 4 | 1.4338 | 0.925 | 0.961 | 1.004 | 1.009 | 0.947 | 0.952 |
| 6 | 1.3514 | 0.893 | 0.913 | 0.970 | 0.897 | 0.887 | 0.913 |
| 8 | 1.3407 | 0.889 | 0.897 | 0.963 | 0.885 | 0.908 | 0.887 |
| 10 | 1.1897 | 0.787 | 0.858 | 0.855 | 0.741 | 0.795 | 0.794 |
| 12 | 1.2216 | 0.766 | 1.139 | 0.802 | 0.707 | 0.790 | 0.789 |
| 14 | 1.1010 | 0.735 | 0.809 | 0.780 | 0.676 | 0.735 | 0.737 |
| 16 | 1.0470 | 0.710 | 0.796 | 0.724 | 0.628 | 0.698 | 0.701 |
| 18 | 1.0218 | 0.692 | 0.760 | 0.734 | 0.612 | 0.678 | 0.678 |
| 20 | 1.0000 | 0.686 | 0.755 | 0.685 | 0.600 | 0.670 | 0.670 |

| var | best epoch (own CRPS) | CRPS/6a MAE chosen | CRPS/6a MAE last | spread-skill chosen | fine-std ratio chosen |
|---|---|---|---|---|---|
| huss | 20 | 0.686 | 0.686 | 1.03 | 1.01 |
| pr | 20 | 0.755 | 0.755 | 0.82 | 0.88 |
| psl | 20 | 0.685 | 0.685 | 0.95 | 1.01 |
| tas | 20 | 0.600 | 0.600 | 1.00 | 1.00 |
| uas | 20 | 0.670 | 0.670 | 0.99 | 0.99 |
| vas | 20 | 0.670 | 0.670 | 0.99 | 0.99 |

CRPS/6a MAE < 1: the ensemble beats the 6a deterministic twin on the same hours (CRPS of one value = MAE).
