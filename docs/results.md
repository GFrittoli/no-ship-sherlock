# Results

**Every score on this page is a validation score.** The sealed test sets have not been scored. The November validation dates were used
to compare more than 20 configurations in the first round and all of plan v2, so the best numbers here are optimistic (see
[evaluation-protocol.md](evaluation-protocol.md) §1).

| stage | status |
|---|---|
| First round: 46 images, 998 training ships | done, below |
| Plan v2: 1,588 training ships, equal tuning budget per model, ablations, SLC pilot | done, in [Plan v2](#plan-v2) |
| More training images, then retraining | planned |
| Sealed test: Øresund in even months, and the Great Belt | not scored; results go in [Sealed test](#sealed-test) |

## First round

Models were trained on 998 ships (August–October 2026) and scored on the same 198 ships from 9 November 2026 dates.

### Doppler shift

![Observed against predicted Doppler shift](figures/doppler_predicted_vs_observed.png)

**Figure 1. The Doppler formula explains where moving ships appear.** x: along-track shift predicted from AIS speed, −R·v_r/V (m). y: measured
offset between detection and AIS position along the track (m). Blue dots: 1,306 ships in 46 images. Orange crosses: 74 outliers, most likely
wrong pairs (10 lie beyond the axes and are drawn at the edge). Dashed: 1:1. Solid: robust (Theil–Sen) fit. *How to read it:* points on the 1:1 line mean the
formula is right.

The slope is 1.02 (95% interval 1.01–1.04, resampling images). Removing the shift reduces the along-track scatter from 122 m to 30 m (robust sd), close to
the 24 m across the track, where Doppler has no effect. Inverting the shift gives the line-of-sight speed from the image with an RMSE of
0.31 m/s (0.6 kn), outliers excluded.

On the first 11 images the Doppler-aware matcher made 281 pairs against 295 for the nearest-within-1-km rule. It moved 8 ships to a better detection and
dropped 14 pairs outside the gate. No detection was given a different ship.

### Detection

![Detections and AIS on one image](figures/detection_map.png)

**Figure 2. One image of the Øresund, 2026-11-20 05:23 UTC.** Axes: UTM 33N easting and northing (km). Grey: VV amplitude, 20·log10(DN) (dB, uncalibrated). Blue tint: land and
coast, not searched. Green circles: detections paired with an AIS ship (25). Red circles: detections without AIS (64), before fixed objects are removed;
the dense group near northing 6,155 km is the Lillgrund wind farm. Yellow crosses: AIS ships that were missed (3).

| images | paired | without AIS | missed | precision (lower bound) | recall | F1 | AP |
|---|---|---|---|---|---|---|---|
| all 46 (Aug–Nov 2026) | 1,214 | 1,135 | 716 | 51.7% | 62.9% | 0.57 | 0.56 |
| 9 validation dates | 200 | 134 | 33 | 59.9% | 85.8% | 0.71 | 0.77 |

![Precision-recall curve](figures/detection_pr_curve.png)

**Figure 3. Detector precision and recall.** x: share of open-sea AIS ships detected. y: share of detections that have AIS, a lower bound because real ships without AIS
count as errors. Each curve keeps only detections brighter than a moving threshold and ends where all are kept. Blue: all 46 images; orange: 9 validation dates. AP: area under the curve.

![Recall by ship length](figures/detection_recall_by_length.png)

**Figure 4. Recall depends on ship size.** x: AIS length band (m). y: share of open-sea AIS ships detected; labels give the recall and the number of ships. About 94% of ships
over 50 m are found, against 23% under 25 m, which are close to the image resolution.

### Ship type and length

![Example chips](figures/chip_examples.png)

**Figure 5. What the classifier sees.** Six chips per type (rows), 640 m × 640 m, north up, titled with the AIS length. Grey: calibrated VV brightness, (σ⁰ in dB + 15) / 10,
so 0 is −15 dB and 1 is 10 dB brighter. The bright crosses are radar sidelobes. *How to read it:* size differs clearly between ships, type much less.

| model | macro-F1 (%) | balanced accuracy (%) | accuracy (%) | median length error (m) |
|---|---|---|---|---|
| ResNet-18, self-supervised | **53.6** ± 1.4 [46.5, 59.2] | **55.3** ± 1.3 [50.5, 60.9] | **61.4** ± 1.2 [57.4, 65.1] | **9.7** ± 0.7 [7.8, 12.1] |
| ResNet-18, ImageNet | 51.6 ± 2.9 [46.7, 55.3] | 52.1 ± 3.0 [47.9, 56.1] | 60.7 ± 2.9 [58.5, 62.9] | 17.6 ± 1.1 [15.5, 20.3] |
| ShipNet (small CNN) | 50.2 ± 1.4 [44.8, 54.6] | 51.7 ± 1.5 [47.1, 56.2] | 56.0 ± 2.6 [52.0, 60.3] | 16.4 ± 1.6 [14.7, 18.3] |
| ResNet-18, random start | 49.8 ± 1.7 [43.0, 55.0] | 50.7 ± 1.8 [44.2, 56.6] | 58.2 ± 1.3 [51.4, 64.2] | 10.3 ± 0.8 [9.7, 11.6] |
| gradient boosting, 9 numbers | 48.3 [38.6, 56.9] | 48.3 [39.2, 57.9] | 57.6 [51.7, 63.8] | 13.3 [11.0, 15.2] |
| random forest, 9 numbers | 47.7 ± 0.4 [39.2, 55.2] | 48.2 ± 0.4 [40.7, 56.3] | 56.8 ± 0.6 [52.1, 61.5] | 11.6 ± 0.1 [9.9, 14.7] |
| logistic regression, 9 numbers | 44.3 [35.3, 52.0] | 47.6 [37.8, 56.2] | 48.5 [41.9, 55.1] | 15.8 [13.1, 19.8] |
| length rule (depth-2 tree) | 34.3 [30.2, 37.5] | 42.4 [37.4, 46.5] | 42.4 [39.7, 44.9] | 22.2 [19.5, 27.2] |
| always Cargo / always the median length | – | 25.0 | 53.5 | 28.5 |

Mean over 5 seeds ± seed sd (omitted where it is 0) [95% interval, resampling whole dates]. With 9 dates, read these as roughly 90% intervals.

![Model comparison](figures/model_comparison.png)

**Figure 6. Models on the same 198 validation ships.** Panels: accuracy, balanced accuracy, median length error (m, lower is better). Bars: mean of 5 seeds. Red dots: single
seeds. Black lines: 95% intervals resampling *ships*, so they differ from the date-based ones in the table. Dashed: the rule that needs no learning. `s0_vvvh_abs` is
ShipNet; `ladder_*` are the simple models.

![Confusion matrix and predicted length](figures/ssl_validation_results.png)

**Figure 7. The self-supervised ResNet-18 on validation.** Left: rows are the true type, columns the prediction, cells the share of that type's ships (5 seeds
together); the diagonal is recall. Right: predicted against AIS length (m) for seed 0; dashed is a perfect prediction. Points below the line at the right are long
ships predicted too short.

What the first round supports:

- **The advantage of self-supervised pretraining is not established.** In macro-F1 it is +3.8 points over a random start [−1.4, +10.1] and +6.0 over the random forest [−1.1, +12.2].
  Both intervals include zero.
- **Accuracy is only modestly above always answering Cargo**: +7.9 points for the best model [−1.2, +17.3].
- **Passenger ships are the weak spot** (recall 23%; 45% are called tankers). Tanker recall is 71%, at 41% precision.
- **Absolute brightness matters.** Calibrated σ⁰ with a fixed reference improved ShipNet over raw, median-normalised input by 6.8 points of balanced accuracy [1.9, 11.8] and 5.3 m of
  length error [2.3, 8.2] (paired, resampling ships).
- **No memorisation is visible, but the check is weak.** 84 of the 198 validation ships were vessels already in training. The best model's macro-F1 is 0.53 on the 114
  new vessels and 0.47 on the 84 seen ones.

### More data or a better model?

![Learning curve](figures/learning_curve.png)

**Figure 8. Learning curve.** x: number of training ships. y: accuracy, balanced accuracy, and median length error (m) on the 198 validation ships. Points: mean over 3 random subsets of
training dates (the last point uses all dates); bars: their spread. Dashed: the rule that needs no learning. *How to read it:* the CNN (blue) is still improving at the right edge, most clearly in length,
while the tree models are nearly flat. That is why plan v2 added images.

### Uncertainty for each ship

![Conformal prediction](figures/conformal_cnn.png)

**Figure 9. Conformal prediction with ShipNet**, calibrated on 170 ships from 7 October dates. Left: requested confidence (x) against achieved coverage on validation (y); dashed is the target, grey its ±2
standard errors. Middle: mean number of types in the answer. Right: coverage per true type at 90%. Blue: one threshold for all types; orange: one per type; green: length intervals.

At 90% requested, type sets cover 85.9% of ships and hold 2.3 of the 4 types on average; length intervals cover 96.0%, within a factor of 1.73 either way. A single
threshold covers only 36% of passenger ships, one per type 68%.

### Detections without AIS

![Map of detections without AIS](figures/dark_map.png)

**Figure 10. The 1,135 moving detections without AIS in 46 images.** Axes: UTM 33N easting and northing (km). Blue-grey: sea. Colour: the first ordinary explanation that applies. Red: the 544 that none
explains ("dark candidates").

![Azimuth ambiguities](figures/dark_ambiguity_offsets.png)

**Figure 11. Radar ghosts appear where theory puts them.** Offsets from each faint detection without AIS to every detection at least 10 dB brighter within 9 km. Left: along-track (x) and across-track (y) offset in km; colour is the number of
pairs per 200 m cell. Right: pairs within 300 m across track, counted along track in 100 m bins; red dashed lines are the predicted ambiguity distances. The two spikes at ±4.75 km are ghosts of bright ships.

When the AIS of 1,214 paired ships is hidden, 82% survive the same tests. How many candidates are real ships is unknown without independent ground truth. Most look like small craft near the coast.

## Plan v2

Trained on 1,588 ships from the training dates of [experiment-plan-v2.md](experiment-plan-v2.md), scored on 196 ships from the same 9 November dates. Every model family got the same tuning budget (12
settings, cross-validated on training dates only). The random-start and ImageNet ResNets reuse the settings tuned for the self-supervised one, as planned. The full tables are in [validation_report_v2.md](reports/validation_report_v2.md). These are **validation** scores.

### Ship type and length

| model | macro-F1 (%) | macro-F1, new vessels, 3 types (%) | balanced accuracy (%) | accuracy (%) | median length error (%) | median length error (m) |
|---|---|---|---|---|---|---|
| ResNet-18, self-supervised | **65.1** ± 2.0 [59.3, 70.7] | **70.0** ± 2.1 [55.0, 76.4] | **67.2** ± 1.7 [62.2, 72.4] | **67.7** ± 1.8 [63.9, 71.4] | 11.2 ± 0.5 [9.7, 13.5] | 10.9 ± 0.5 [9.5, 13.6] |
| ShipNet (small CNN) | 59.2 ± 1.7 [54.3, 64.1] | 62.8 ± 2.1 [45.5, 69.6] | 62.2 ± 1.7 [57.8, 66.9] | 62.4 ± 2.3 [58.8, 66.0] | 15.0 ± 1.3 [14.2, 16.0] | 14.3 ± 0.9 [13.1, 15.9] |
| ResNet-18, random start | 58.9 ± 2.5 [50.3, 67.5] | 61.0 ± 2.9 [45.7, 67.5] | 60.0 ± 3.2 [52.0, 68.6] | 63.5 ± 1.9 [56.6, 70.4] | 11.4 ± 0.2 [9.8, 13.0] | **10.4** ± 0.1 [9.1, 11.8] |
| ResNet-18, ImageNet | 57.4 ± 3.0 [51.0, 62.2] | 59.3 ± 2.6 [47.3, 64.9] | 58.0 ± 3.2 [52.4, 62.9] | 61.9 ± 2.6 [57.5, 66.1] | 14.6 ± 1.6 [12.5, 16.8] | 14.2 ± 0.9 [12.3, 16.5] |
| random forest, 9 numbers | 52.5 ± 1.2 [44.3, 59.5] | 59.2 ± 1.5 [44.6, 67.7] | 53.0 ± 1.3 [45.9, 59.8] | 58.5 ± 1.1 [53.6, 62.0] | **11.1** ± 0.3 [9.4, 12.9] | 11.4 ± 0.3 [9.0, 13.3] |
| gradient boosting, 9 numbers | 52.4 [43.7, 60.2] | 56.7 [42.5, 65.3] | 51.7 [44.0, 59.1] | 61.7 [56.7, 66.8] | 11.2 [9.7, 12.5] | 10.8 [9.4, 13.3] |
| logistic regression, 5 numbers | 49.6 [41.0, 56.4] | 55.0 [42.0, 61.5] | 53.1 [43.8, 61.6] | 53.6 [45.1, 60.5] | 16.1 [13.1, 21.0] | 16.4 [12.7, 21.3] |
| logistic regression, 9 numbers | 48.5 [39.5, 56.0] | 56.9 [40.2, 66.3] | 52.0 [42.5, 60.3] | 51.5 [42.3, 59.0] | 15.2 [13.1, 20.0] | 15.9 [11.8, 21.2] |
| k-nearest neighbours | 40.1 [31.9, 47.1] | 51.2 [34.2, 58.8] | 41.4 [35.6, 46.2] | 60.7 [53.4, 67.0] | 12.3 [7.9, 14.2] | 10.4 [7.5, 13.5] |
| length rule | 34.1 [29.2, 38.5] | 36.0 [22.4, 40.7] | 43.0 [37.4, 48.4] | 41.8 [38.4, 45.3] | 25.8 [24.1, 27.0] | 23.9 [20.7, 29.7] |
| always Cargo | – | – | 25.0 | 54.1 | – | – |

Validation. Mean over 5 seeds ± seed sd (omitted where it is 0) [95% interval, resampling whole dates; read as roughly 90% with 9 dates]. *New vessels* are the 109 ships (91 vessels) never seen in training;
only one of them is a passenger ship, so that column averages the other three types.

The comparisons declared before the runs, as candidate minus reference on the same ships:

| candidate − reference | macro-F1 (points) | p | length error (points of %) |
|---|---|---|---|
| self-supervised − random start | +6.2 [+1.3, +12.4] | 0.006 | −0.2 [−1.1, +1.2] |
| self-supervised − ImageNet | +7.7 [+4.3, +12.4] | < 0.001 | −3.4 [−5.3, −1.4] |
| self-supervised − random forest | +12.6 [+6.2, +19.6] | < 0.001 | +0.1 [−2.4, +2.5] |
| self-supervised − logistic regression (5 numbers) | +15.5 [+11.4, +22.4] | < 0.001 | −4.9 [−9.7, −1.4] |
| ShipNet − random forest | +6.7 [+1.0, +13.0] | 0.016 | +4.0 [+1.9, +5.6] |
| random forest − length rule | +18.4 [+12.9, +23.8] | < 0.001 | −14.8 [−16.9, −11.9] |

All six macro-F1 differences pass Benjamini–Hochberg control at 10%.

Precision / recall / F1 (%) of the self-supervised ResNet, by type:

| ships | Cargo | Tanker | Passenger | Other |
|---|---|---|---|---|
| all 196 | 83 / 68 / 75 (106) | 47 / 68 / 55 (38) | 53 / 65 / 58 (22) | 78 / 67 / 72 (30) |
| 109 of new vessels | 93 / 72 / 81 (72) | 57 / 78 / 66 (26) | 0 / 0 / 0 (1) | 65 / 62 / 63 (10) |

In brackets: number of ships.

What this supports, on validation:

- **Self-supervised pretraining helps ship type**, which the first round could not establish. It does not improve length. The random-start and ImageNet
  networks were not tuned separately, so part of the gap could come from settings that suit the pretrained one.
- **For length, nine measured numbers are enough**: the random forest is level with the best networks.
- **Passenger performance on unknown ships is not known.** 21 of the 22 passenger ships are vessels that were also in training, and the one new passenger ship was missed.
- **The rise since the first round has several causes at once** (more images, equal tuning, a slightly different set of 196 instead of 198 ships), so it is not a measure of what more data alone brings.

### What matters in the pipeline

Each row changes one thing in the self-supervised ResNet. Reports: [model](reports/ablations_v2_model.md), [pipeline](reports/ablations_v2_pipeline.md).

| change | macro-F1 (points) |
|---|---|
| no pretraining | −6.2 [−12.4, −1.3] |
| no class weights | −5.9 [−10.3, −1.3] |
| VV only, without VH | −5.6 [−11.3, +0.3] |
| median instead of absolute brightness | −1.3 [−5.1, +2.2] |
| label smoothing 0.1 | −1.2 [−2.0, −0.5] |
| no length output | −0.8 [−2.4, +0.9] |
| no augmentation | +0.7 [−4.5, +6.0] |
| 96 px chips instead of 64 | −2.8 [−6.5, +0.5] |
| 48 px chips instead of 64 | −2.0 [−5.6, +1.3] |
| old radius matcher for the labels | −1.2 [−4.8, +2.3] |
| fixed objects kept | +0.1 [−3.8, +3.3] |

Validation, change minus final model, [95% interval, resampling dates]. The last four rows use 3 seeds and only the ships both versions share.

Only pretraining, class weights and leaving out label smoothing have intervals that exclude zero. **VH is not established as helping**, since its interval touches zero, and neither is
absolute brightness, which had helped the small CNN in the first round.

### Learning curve

![Learning curve, plan v2](figures/learning_curve_v2.png)

**Figure 12. More training ships still help the network.** x: number of training ships (25%, 50% and 100% of the training dates). y: macro-F1 on the 196 validation ships, as a fraction. Blue:
self-supervised ResNet; orange: random forest. Dots: means; bars: lowest to highest over 3 subsets of dates, or over seeds at 100%. Dashed: power-law fits a − b·n^(−c). *How to read it:* the network is still
rising at the last dot, the forest is almost flat. The fits give 67.8% (network) and 53.9% (forest) at twice the data, but three points fix a three-parameter curve exactly, so these are rough guides, not forecasts.

### Are the probabilities honest?

![Reliability diagrams](figures/reliability_v2.png)

**Figure 13. Confidence against accuracy on the 196 validation ships.** x: mean probability given to the predicted type, per bin. y: share of those ships predicted correctly. Dashed: perfect calibration; dots
above it are under-confident, below it over-confident. Left: self-supervised ResNet, one seed, before (blue) and after (orange) temperature scaling. Right: five models after scaling, one colour each. With about
20 ships per bin, a dot moves by about ±0.1 by chance.

The self-supervised ResNet needs little correction: its calibration error (ECE) is 8.6%, and a perfectly calibrated model would show about 7.5% on this many ships. The ImageNet network was the most over-confident
(ECE 17.2%, down to 6.1% after scaling with T = 2.07). Scaling never changes the predicted type. Report: [calibration_v2.md](reports/calibration_v2.md).

### Detector threshold, and the pipeline end to end

![Detector threshold sweep](figures/detector_sweep_v2.png)

**Figure 14. Detection threshold on the 9 validation images.** x: recall, the share of open-sea AIS ships detected. y: precision, the share of detections with AIS, a lower bound. Each dot is one CFAR threshold k; the
pipeline uses k = 12. *How to read it:* a higher threshold removes many false alarms and loses few ships.

From k = 8 to k = 16, detections without AIS fall from 12.7 to 2.9 per 1,000 km² while recall falls from 86.7% to 81.5%. At k = 12, precision is 63.3% and recall 85.0%. These differ slightly from the first-round
numbers above because the detections were rebuilt after more images were added.

**End to end, of the 233 open-sea AIS ships on these dates, 57% are detected and given the right type, and 61% are detected and sized within 20%.** Ships whose AIS type is unknown count as misses for type. Report:
[detector_sweep_v2.md](reports/detector_sweep_v2.md).

### Label checks

| check on 1,949 labelled chips | share flagged |
|---|---|
| the same vessel has another type, or a length more than 20% different, on another date | 0.3% |
| a forest that never saw that date is confident of another type | 27.3% |

The first is a floor: crews repeat the same wrong entry. The second is not an error rate, because a weak model also flags correct labels. **The real rate of wrong labels is still unknown.** A sheet of 200 chips was
prepared for checking against a ship register, but the check was not completed because the register blocks automated lookups. Counts: [label_noise_v2.json](reports/label_noise_v2.json).

### SLC pilot

Does full-resolution radar data (SLC, about 2.3 × 14 m) beat the standard 10 m images (GRD)? 257 ships in 10 images (7 training and 3 validation dates), leaving out one date at a time:

| model | data | macro-F1 (%) | median length error (%) |
|---|---|---|---|
| random forest | GRD | 50.7 | 16.3 |
| | SLC | 46.8 | 23.8 |
| | SLC and sub-look features | 45.9 | 22.4 |
| self-supervised ResNet | GRD | 54.3 | 18.4 |
| | SLC | 54.1 | 18.6 |

SLC minus GRD is −3.9 points of macro-F1 [−9.4, +0.6] for the forest and −0.2 [−3.8, +3.6] for the ResNet. **The decision rule fixed in advance was not met by either model, so there is no full SLC download.** One caveat: the
network was pretrained on GRD chips, which may favour GRD. Report: [slc_pilot.md](reports/slc_pilot.md).

### Next

Before the sealed test, 65 more GRD images from November 2024 to October 2025 will be added to training, and the models retrained. The selection rule was fixed before any download (amendment of 2026-12-25 in
[experiment-plan-v2.md](experiment-plan-v2.md)).

## Sealed test

*Not scored.* This section will hold the four pre-registered hypotheses (H1–H4) of [evaluation-protocol.md](evaluation-protocol.md) §7, scored once with `scripts/evaluation/evaluate_test.py` and
reported whatever the outcome.
