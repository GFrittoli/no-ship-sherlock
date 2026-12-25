# Experiment plan v2: retraining on the enlarged data, and the SLC pilot

Written 2026-12-24, **before** any of these runs. It fixes the full evaluation (metrics, baselines, ablations, seeds,
uncertainty, significance tests) in advance, so the first result is reported with all of it. It works inside the frozen
protocol (docs/evaluation-protocol.md, tag `protocol-v1`): every number below is a **validation** number; the sealed test is
scored once, later, by `scripts/evaluate_test.py`. Gaps from docs/research-practice-audit.md are closed where they affect these
runs (§10 lists what stays open). Changes to this plan after a result is seen are recorded in §11 with the date and the reason.

## 1. Data

| split | dates | ships (expected) |
|---|---|---|
| train | 30 Aug–Oct 2026 dates + 29 odd-month dates (Nov 2025, Jan, Mar, May, Jul 2026) | ~1 700 |
| calibration | 7 October 2026 dates | 170 |
| validation | 9 November 2026 dates | 198 |
| sealed | even months 2025-12..2026-06, Great Belt | not touched |

Chips: `make_chips.py --source s0 --pols vv vh --norm absolute` (sealed dates are excluded by the script). Unlabelled pool for
self-supervised pretraining: `make_unlabelled_chips.py` on training dates only (expected ~6 000 chips).

## 2. Models (every one is reported, not only the winner)

No learning: majority class, chance, length rule (depth-2 tree on length). Classical, on the 9 hand-made features: logistic
regression, **k-nearest neighbours** (new: also a memorisation probe, §5), random forest, gradient boosting. Networks: small CNN,
ResNet-18 from random weights, from ImageNet, and self-supervised (SimCLR on the enlarged pool).

## 3. Hyperparameter tuning (equal budget, audit §6)

* Search spaces and budget are written in `configs/search_v2.toml` before any trial: **12 random trials per family** for
  logistic regression, kNN, forest, boosting, small CNN and self-supervised ResNet-18.
* Each trial is scored by **grouped 3-fold cross-validation over training dates** (each fold holds out whole dates), on
  macro-F1, single seed. Validation is **not** used for tuning, so validation numbers stay honest for comparing families.
* ResNet-18 scratch and ImageNet reuse the self-supervised run's tuned settings (they are ablations of the starting weights).
* Every trial is logged in `outputs/tuning/<family>.jsonl`.

## 4. Final runs

5 seeds per model, `--deterministic`, all seed weights saved (`models/<tag>/seed*.pt` + `recipe.json`), a manifest per run (git
commit, dirty flag, SHA-256 of the chips file and configs, arguments, library and GPU versions, times). Run folders are never
overwritten (tags end in `_v2`).

## 5. Metrics (all of them, every run)

**Type:** accuracy, balanced accuracy, **macro-F1 (primary)**, per-class precision / recall / F1, MCC, Cohen's κ, log-loss,
Brier score, ECE (15 bins), confusion matrix as counts, row and column fractions.
**Length:** median and mean absolute error, RMSE, bias (mean signed error), **median absolute percentage error (primary)**, R²,
errors by length band (< 50, 50–100, 100–200, > 200 m).
**Vessels:** every score for all ships, **new vessels** (MMSI not in training; headline) and seen vessels. A kNN that does much
better on seen than on new vessels measures memorisation.
**Calibration:** reliability diagram; temperature scaling fitted on the calibration dates; scores before and after.
**Conformal:** coverage and mean set size at 90%, marginal and per class, per date.

## 6. Uncertainty and significance

* Seed spread (sd and the 5 values) and a **cluster bootstrap over dates** (10 000 draws; 9 validation dates, so intervals are
  wide and coverage may be a little short: said next to every table). The ship-level bootstrap is also shown for comparison.
* **Pre-declared comparisons** (paired: same ships, same resampled dates; plus an exact McNemar test on correct/incorrect):
  1. self-supervised ResNet vs ResNet from random weights
  2. self-supervised ResNet vs ImageNet ResNet
  3. self-supervised ResNet vs random forest (tuned equally)
  4. small CNN vs random forest
  5. random forest vs length rule
  6. kNN new-vessel vs seen-vessel macro-F1 (memorisation)
  7. self-supervised ResNet vs logistic regression on five measured numbers (amendment, §11)

  Benjamini–Hochberg at 10% false discovery rate across these (they are exploratory). Effect sizes with intervals are the result;
  "significant" is secondary.

## 7. Ablations (final network, validation, 5 seeds each)

One change at a time from the final model: without self-supervised pretraining; median instead of absolute normalisation;
VV only; without augmentation; without class weights; without the length head; with label smoothing 0.1 (noise robustness).
Pipeline ablations, 3 seeds each: chip size 48 and 96 px; labels from the radius matcher instead of the Doppler-aware one; without
the fixed-object filter.

**Learning curve** with the larger data: 25%, 50%, 100% of training dates × 3 date subsets, for the self-supervised ResNet and
the forest; a power-law fit of macro-F1 against the number of training ships, with the split-to-split spread as error bar.

## 8. Labels and detection

* **Label noise:** MMSIs whose class or length changes between dates; pairs near the matcher gate; confident-learning flags
  (out-of-fold probabilities). A 100 + 100 chip manual-audit sheet is prepared for Gullo (ship-register check), giving a label
  error rate with a binomial interval.
* **Detector (validation dates):** precision–recall curve by sweeping CFAR k (8–16), AP, F1 at k = 12 with the 200 m match rule,
  recall by length and by distance to shore, false alarms per 1 000 km² of sea, injection-test recall.
* **End to end:** of all open-sea AIS ships, the share detected *and* correctly typed, and detected *and* sized within 20%.

## 9. SLC pilot (exploratory, decides whether SLC is worth a full download)

10 SLC images on dates that already have GRD (7 training, 3 validation; none sealed). For every AIS-paired ship in them,
chips are cut from both products, so the **same ships** are compared.

* Inputs: GRD σ0 chips (10 m) vs SLC chips (single-look complex, ~2.3 m range × 14 m azimuth; intensity, plus phase-derived
  features: sub-look coherence and the spread of the azimuth spectrum).
* Model: random forest on each product's hand-made features (one family, so the difference is the data), plus the self-supervised
  ResNet fine-tuned on each.
* Evaluation: **leave-one-date-out cross-validation over the 10 dates**, paired between products; macro-F1 and median absolute
  percentage length error; cluster bootstrap over dates; a few ship chips side by side (GRD vs SLC) for a visual check.
* **Decision rule, fixed now:** propose a full SLC download only if SLC improves macro-F1 by at least 0.05 with the paired 95%
  interval above 0, or improves length error by at least 20%. Otherwise report the null result and stay with GRD.

## 10. What a reviewer would still ask, and what stays open

Raised now and included above: equal tuning (§3), new-vessel scores (§5), date-clustered intervals (§6), calibration (§5),
label noise (§8), end-to-end score (§8), all models reported (§2).
Also planned for the sealed test (protocol-v1 §7): **domain-shift measures** for the Great Belt reported next to its scores
(class mix, length distribution, sea σ0 level, incidence angle), and a **per-date** score table, since one stormy date can dominate.
Still open, with reasons: nested cross-validation for the validation numbers (the validation set is separate from the tuning
folds, so not needed); a comparison with published SAR ship-type results (OpenSARShip, xView3) is only qualitative, since their
classes, resolution and areas differ: it will be stated as such.

## 11. Changes and clarifications

* 2026-12-24, before any v2 result: during tuning, the self-supervised backbone is pretrained once on the unlabelled chips of
  **all** training dates, including the fold being scored (unlabelled, so no label leakage, but transductive). Re-pretraining per
  fold would triple the cost. The validation and sealed dates are never in the pool.
* 2026-12-24, before any v2 result: comparison 6 (kNN new vs seen vessels) is reported from the new/seen split of the kNN run
  rather than as a paired test, since the two groups are different ships.
* 2026-12-24, before any v2 result (amendment): added baseline **logistic regression on five measured numbers** (log length,
  log width, VV and VH ship peak brightness, VV sea level; `ladder_logreg5`), with class weights, the same 12-trial tuning budget
  and the same validation ships. Reason: in vessel-grouped cross-validation on the old training rows it already reached balanced
  accuracy 0.55, so the networks must be shown to beat it. Added comparison 7: logreg5 vs self-supervised ResNet.
* 2026-12-24 (amendment): every report also gives **accuracy minus the always-Cargo rate**, with the same date-cluster
  bootstrap, since plain accuracy is not established as better than the majority rule.
* 2026-12-24, before any v2 result: `ladder_logreg5` already enters length and width as logarithms (`log_length`, `log_width`),
  the version found better in vessel-grouped cross-validation (balanced accuracy 0.58 vs 0.55 linear). No change needed.
* 2026-12-24, before any v2 result (amendment): every report gives log-loss, Brier and ECE both as trained and after the
  **prior correction** for class weights (p_k / w_k, renormalised), next to temperature scaling (§5).
* 2026-12-24, before any SLC comparison result: the SLC features were checked on the ships of one **training** date (2026-08-03)
  only. (a) Single-look sidelobes inflate the blob, so a pixel counts as ship only if it is also within 12 dB of the local peak.
  (b) Sub-look intensity correlation is ~0.6 on open sea in these images (white noise gives 0, so the code is right; the data's
  looks are not independent, likely TOPS azimuth steering and range weighting), so each ship's value minus that of a sea strip of
  the same chip is used. Azimuth spectrum spread is dropped: TOPS steering makes it depend on the position in the burst.
* 2026-12-24, before any v2 result (amendments from a review of the evaluation code on the old validation predictions):
  (1) the class set is fixed across bootstrap draws (a draw missing a class is redrawn; the redrawn share is reported); ship counts
  and per-type precision / recall / F1 are printed beside every all / new / seen table; an extra **macro-F1 over the types with at
  least 10 ships** in that subset (cut-off fixed now) is reported, labelled `macro_f1_enough`. "New vessel" means MMSI absent from the
  model's **training** dates (calibration dates are not training). (2) Class decisions stay the argmax of the class-weighted model;
  the prior correction is applied to probabilities only (log-loss, Brier, ECE), since it costs ~0.11 balanced accuracy as a decision
  rule. (3) ECE is printed with `ece_reference`, the ECE of a perfectly calibrated model on the same ships (≈ 0.08 for 198 ships).
  (4) The report states that date-cluster intervals over 9 dates cover about 90%, not 95%.
* 2026-12-24, before any v2 result had been seen (only tuning-fold scores on training dates existed), on the sealed-test report;
  the frozen hypotheses and their verdict rules in docs/evaluation-protocol.md are unchanged, these are additions to the report:
  (1) **Power of H1.** The test report will state the smallest true macro-F1 difference H1 can detect with 80% power, from the
  paired bootstrap SE on the test set itself (old validation noise suggests SE ≈ 0.024 over 19 dates, i.e. ≈ 0.067 at α = 0.05 and
  ≈ 0.08 at the strictest Holm level α = 0.0125). A non-significant H1 will be reported as "no difference larger than that excluded",
  never as "no difference". (2) **H2 interval.** Beside the frozen point-estimate verdict (Great Belt ≥ validation − 0.05), the report
  gives the paired-by-model drop (validation − Great Belt) with its 95% bootstrap interval (dates resampled independently in each set)
  and the chance that a model that did not get worse fails the rule. Checked: the Great Belt sealed set has **15** usable dates
  (2025-12: 3, 2026-02: 3, 2026-04: 5, 2026-06: 4; coverage ≥ 0.6 with AIS), not 19, so its intervals are wider than the estimate above.
  (3) **Fold order.** No code uses StratifiedGroupKFold or a single fixed fold: scripts/tune.py partitions training dates at random
  (seeded) into 3 folds and every trial is scored by the mean over all 3.
* 2026-12-25, before any download: **more training data (plan v3 data rule).** Gullo chose to add data before the sealed test.
  (1) Window: 2024-11-01 to 2025-10-31, i.e. before the current training months; its last day is more than 30 days before the
  first sealed date (2025-12), so no ship at anchor can link a new image to a sealed one on neighbouring days. Validation,
  calibration and both sealed sets are unchanged; the Great Belt is not downloaded. (2) Images: every IW GRDH scene over the
  Øresund area in that window from Sentinel-1C with area coverage ≥ 0.9 (34 scenes, March–October 2025) and from Sentinel-1A with
  coverage ≥ 0.8 (31 scenes); 65 scenes, ~116 GB. Sentinel-1A only covers 60–82% of the area box, so after the AIS overlay a
  scene is kept only if it covers ≥ 0.6 of the area's sea (the Great Belt rule). (3) No selection by content: all scenes are taken,
  so passenger-rich summer dates are included without picking them by their labels. (4) All new dates are training dates. (5)
  Retraining: chips v3 = v2 + new dates; the same equal-budget tuning (7 families × 12 trials, grouped 3-fold CV over training
  dates), 5-seed final runs, the v2 report on the same 9 validation dates. The final model is the self-supervised ResNet unless
  tuning CV ranks another family first; one extra pre-declared comparison: ResNet v3 vs ResNet v2 on validation.
* 2026-12-25, SLC pilot result: the decision rule was not met (forest arm: SLC − GRD macro-F1 −0.039 [−0.094, +0.006], length
  error 46% worse); no full SLC download. The additional data are regular GRD images.
* 2026-12-25, before any v3 result: the v3 runs keep the **v2 self-supervised backbone** (pretrained on the v2 training dates
  only), so the v3 − v2 comparison isolates the added labelled images; tuning restarts from scratch with the same spaces and budget
  (configs/search_v3.toml, outputs/tuning_v3/). Each new image's raw file is replaced by its metadata after processing (approved);
  old detections, the sea mask, validation and calibration sets are unchanged. Seen/new vessels in the v3 report are counted against
  the v3 training set for every model, including the v2 one.
* The whole stage-1 sequence is scripted in `scripts/run_plan_v2.sh`.
