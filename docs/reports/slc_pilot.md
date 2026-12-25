# SLC pilot result (plan v2 §9), 2026-12-25

10 SLC images (7 training, 3 validation dates; none sealed), 257 AIS-paired ships present in both products. Leave-one-date-out
cross-validation over the 10 dates; paired date-cluster bootstrap of SLC − GRD.

| arm | product | macro-F1 | balanced acc. | length MdAPE |
|---|---|---|---|---|
| random forest on 9 features (5 seeds) | GRD | 50.7 | 51.6 | 16.3% |
| | SLC | 46.8 | 47.5 | 23.8% |
| | SLC + sub-look features | 45.9 | 46.4 | 22.4% |
| self-supervised ResNet, fine-tuned (3 seeds) | GRD (10 m) | 54.3 | 57.0 | 18.4% |
| | SLC (intensity on a 5 m grid) | 54.1 | 56.7 | 18.6% |

* Forest: SLC − GRD macro-F1 −3.9 points [−9.4, +0.6]; length error 46% worse. SLC + sub-look −4.7 [−11.1, +0.6].
* ResNet: SLC − GRD −0.2 points [−3.8, +3.6]; length error 1% worse.
* **Decision rule (fixed before the run): not met in either arm.** No full SLC download; new data will be GRD.
* Reading: at ~2.3 × 14 m a single look is very speckled; averaging it to 10 m (GRD) loses little that these models use. The
  ResNet's backbone was pretrained on 10 m GRD chips, which may favour GRD; a network pretrained on SLC was not tried (it would
  need a large unlabelled SLC set, i.e. the download this pilot was meant to justify).
