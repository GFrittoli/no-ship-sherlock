# Calibration and temperature scaling (validation, mean ± sd over 5 seeds)

T fitted per seed on the calibration dates; ECE in %, 15 bins; ece_reference = a perfectly calibrated model on the same ships. Argmax (and so every class score) is unchanged by T.

| run | T | log-loss | → after T | Brier | → after T | ECE | → after T | ECE reference | log-loss, prior + T | ECE, prior + T |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet18_ssl_v2 | 1.20 | 0.84 | 0.83 | 0.45 | 0.46 | 8.6 | 8.5 | 7.5 | 0.79 | 7.7 |
| resnet18_scratch_v2 | 1.38 | 0.95 | 0.90 | 0.50 | 0.49 | 10.9 | 7.7 | 7.8 | 0.86 | 8.7 |
| resnet18_imagenet_v2 | 2.07 | 1.03 | 0.89 | 0.53 | 0.49 | 17.2 | 6.1 | 8.0 | 0.87 | 7.7 |
| cnn_v2 | 1.20 | 0.95 | 0.94 | 0.51 | 0.51 | 7.8 | 10.4 | 7.8 | 0.87 | 7.4 |
| ladder_forest_v2 | 0.92 | 0.95 | 0.95 | 0.52 | 0.52 | 5.4 | 5.8 | 7.7 | 0.94 | 6.5 |
