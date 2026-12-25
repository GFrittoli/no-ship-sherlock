# Pipeline ablations (3 seeds) and learning curve, plan v2 (validation)

| ablation | validation ships | shared with final | final, macro-F1 on shared | ablation, macro-F1 on shared | Δ (pts) [95%] |
|---|---|---|---|---|---|
| abl_v2_chip48 | 197 | 196 | 64.0 | 62.0 | -2.0 [-5.6, +1.3] |
| abl_v2_chip96 | 195 | 195 | 64.0 | 61.2 | -2.8 [-6.5, +0.5] |
| abl_v2_keep_static | 204 | 196 | 64.0 | 64.1 | +0.1 [-3.8, +3.3] |
| abl_v2_radius_matcher | 198 | 196 | 64.0 | 62.8 | -1.2 [-4.8, +2.3] |

| model | training ships | macro-F1 (mean of subsets) | spread over subsets |
|---|---|---|---|
| self-supervised ResNet | 335 | 54.4 | 52.9 – 57.4 |
| self-supervised ResNet | 777 | 61.2 | 57.7 – 63.6 |
| self-supervised ResNet | 1588 | 65.1 | 62.4 – 67.3 |
| self-supervised ResNet: power-law fit at 2× the data | 3176 | 67.8 (extrapolated, 3 points) | |
| random forest | 335 | 49.0 | 45.9 – 52.5 |
| random forest | 777 | 50.7 | 49.8 – 51.2 |
| random forest | 1588 | 52.5 | 51.0 – 54.2 |
| random forest: power-law fit at 2× the data | 3176 | 53.9 (extrapolated, 3 points) | |
