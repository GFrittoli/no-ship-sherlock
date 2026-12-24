# Results

**Every score on this page is a validation score.** The sealed test sets have not been scored. The November validation dates were used
to compare more than 20 configurations, so the best numbers here are optimistic (see
[evaluation-protocol.md](evaluation-protocol.md) §1).

| stage | status |
|---|---|
| First round: 46 images, 998 training ships | done, below |
| Plan v2: 74 non-sealed dates with ships, 1,588 training ships, equal tuning budget per model | running; results go in [Plan v2](#plan-v2) |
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
while the tree models are nearly flat. That is why plan v2 adds images.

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

*Pending.* This section will hold the report produced by `scripts/training/run_plan_v2.sh`: all models tuned with the same budget, scores for new and seen vessels, and the pre-declared comparisons of
[experiment-plan-v2.md](experiment-plan-v2.md) §6. These will also be validation scores.

## Sealed test

*Not scored.* This section will hold the four pre-registered hypotheses (H1–H4) of [evaluation-protocol.md](evaluation-protocol.md) §7, scored once with `scripts/evaluation/evaluate_test.py` and
reported whatever the outcome.
