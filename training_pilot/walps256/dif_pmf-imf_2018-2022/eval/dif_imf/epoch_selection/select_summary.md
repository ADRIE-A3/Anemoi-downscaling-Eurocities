# Epoch selection diff6b_x_parent (D6b-10)

Selection set: odd months of 2022, days 1,4,7,..., 00/06/12/18 UTC (256 h), 4 members. S = mean over variables of CRPS(epoch) / CRPS(last epoch); lower is better.

**Chosen epoch: 20** (best 20, S = 1.0000; last 20; rule: best only if S < 0.99). Checkpoint: `output/diff6b_x_parent/checkpoint/fd23399c0f324572a8981529ffd97cee/inference-anemoi-by_epoch-epoch_019-step_087600.ckpt`

| epoch | S | CRPS/6a MAE huss | CRPS/6a MAE pr | CRPS/6a MAE psl | CRPS/6a MAE tas | CRPS/6a MAE uas | CRPS/6a MAE vas |
|---|---|---|---|---|---|---|---|
| 2 | 1.9370 | 1.663 | 0.791 | 2.253 | 1.656 | 0.895 | 1.056 |
| 4 | 1.4197 | 1.253 | 0.765 | 1.134 | 1.048 | 0.943 | 0.849 |
| 6 | 1.6407 | 1.075 | 0.725 | 1.669 | 1.767 | 0.821 | 0.939 |
| 8 | 1.7316 | 0.869 | 0.708 | 2.449 | 1.700 | 0.887 | 0.857 |
| 10 | 1.2882 | 0.824 | 0.676 | 0.931 | 1.333 | 0.806 | 0.850 |
| 12 | 1.9752 | 1.003 | 2.929 | 1.679 | 1.085 | 0.799 | 0.761 |
| 14 | 1.1102 | 0.762 | 0.692 | 0.949 | 0.853 | 0.717 | 0.705 |
| 16 | 1.0846 | 0.764 | 0.740 | 0.902 | 0.797 | 0.669 | 0.694 |
| 18 | 1.0157 | 0.733 | 0.666 | 0.810 | 0.721 | 0.654 | 0.684 |
| 20 | 1.0000 | 0.722 | 0.656 | 0.800 | 0.710 | 0.655 | 0.661 |

| var | best epoch (own CRPS) | CRPS/6a MAE chosen | CRPS/6a MAE last | spread-skill chosen | fine-std ratio chosen |
|---|---|---|---|---|---|
| huss | 20 | 0.722 | 0.722 | 0.80 | 0.92 |
| pr | 20 | 0.656 | 0.656 | 0.66 | 0.81 |
| psl | 20 | 0.800 | 0.800 | 0.56 | 1.03 |
| tas | 20 | 0.710 | 0.710 | 0.80 | 0.97 |
| uas | 18 | 0.655 | 0.655 | 0.82 | 0.91 |
| vas | 20 | 0.661 | 0.661 | 0.84 | 0.91 |

CRPS/6a MAE < 1: the ensemble beats the 6a deterministic twin on the same hours (CRPS of one value = MAE).
