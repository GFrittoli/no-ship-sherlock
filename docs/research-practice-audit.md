# Research-practice audit of the ship detection and classification project

*Audit date: 2026-12-16. Repository state audited: commit `9bd82a1` (plus the uncommitted edits on the laptop at that time,
which only touch data preparation for the Great Belt and the SLC pilot). Nothing in the code was changed by this audit:
every fix below is a proposal.*

*Later edits (2026-12-24): wording and names only. Findings, numbers and recommendations are unchanged. The document describes the
repository as it was at that commit: "math.md" is now `docs/methods.md` and `docs/results.md` (section numbers refer to the old file), and
scripts have moved into subfolders of `scripts/`. Most P0 and several P1 items have since been addressed by
[evaluation-protocol.md](evaluation-protocol.md) and [experiment-plan-v2.md](experiment-plan-v2.md).*

This document checks the project against the standards a reviewer at an ML venue would apply. It uses three published
checklists as the yardstick:

* **REFORMS** (Kapoor et al., *Science Advances* 2024): 32 items for ML-based science, grouped into study goals,
  computational reproducibility, data quality, preprocessing, modelling, **leakage**, metrics and uncertainty, and
  generalisability.
* **The NeurIPS paper checklist** (since 2021): claims, limitations, reproducibility, experimental settings,
  **statistical significance**, compute, licences, new assets.
* **The ML Code Completeness Checklist** (Papers with Code, 2020): dependencies, training code, evaluation code,
  pretrained models, and a README with a results table and the commands that reproduce it.

Each term is defined where it first appears, usually with a physics analogue.

---

## 0. Summary

**What is already good.** The project is ahead of many student and even published projects on several points: test
images are held out by **date**, not at random; every CNN result is averaged over **5 seeds** with the spread reported;
test-set noise has a **bootstrap interval**; model comparisons use a **paired bootstrap**; there is a **baseline
ladder** (majority class, length rule, logistic regression, forest, boosting) and several **ablations** (class
weights, augmentation, VH, measured size); a **control** was run for transfer learning (same ResNet from random
weights); scalars are standardised with training statistics only; self-supervised pretraining uses training dates
only; conformal prediction uses a separate calibration set; and there is an `environment.lock.yml`.

**What undermines the headline numbers.** Four problems, in order of severity:

1. **The November test set has been used for model selection.** Since run 2B, more than twenty configurations
   (normalisation, polarisations, inputs, class weights, augmentation, four tree models, learning-curve subsets, three
   ResNet variants, SSL) were all scored on the same 198 November ships, and the "best model so far" was declared from
   those scores. The 198 ships are now a validation set, and **the project has no untouched test set**. The reported
   best (55.3% balanced accuracy, 9.7 m length error, self-supervised ResNet-18) is optimistically biased, by an amount
   that §2 estimates at a few points.
2. **The same vessel can be on both sides of the split.** Splitting by date stops the same *image* from being in
   train and test, but not the same *ship*: the Øresund ferries and regular liners cross on almost every date. A model
   can partly recognise *that ship* rather than *that kind of ship*. Nothing in the code measures or prevents this.
3. **The error bars assume independent test ships, and they are not.** The bootstrap resamples ships one by one, but
   ships on the same date share weather and sea state, and a ferry seen on several November dates appears several
   times. Both make the true uncertainty larger than reported.
4. **The metric suite is incomplete.** Classification reports accuracy, balanced accuracy and median length error,
   but no per-class precision/recall/F1, macro-F1, confusion-derived statistics or probability-quality scores
   (log-loss, Brier, calibration error). Detection has a single precision/recall point from one scene, measured
   against AIS (which misses non-AIS boats), and no precision–recall curve or average precision.

Further gaps of lower severity: no documented hyperparameter-tuning protocol (the CFAR threshold was tuned on a scene
that is now a test date, and the run-1 learning rate and epochs on a date that is now a test date); no correction for
multiple comparisons; no audit of AIS label noise; no calibration metrics; no data card or model card; no run manifest
(git commit, data hash, environment) attached to results; no deterministic-mode switch; and no pre-registered protocol
for the Great Belt and later evaluations in other straits.

**The single most urgent action** is to **seal a new test set now**, before anyone looks at the 48 Sentinel-1 scenes
that are being downloaded. Once any model has been scored on them, they cannot be used as a clean test set either.

### Priority table

| # | Priority | Item | Status | Fix (detail in the section) | Effort |
|---|---|---|---|---|---|
| 1 | **P0** | Test set reused for selection | ✗ | Demote November to validation; seal a new test set (new scenes + Great Belt) before looking at it | ½ day |
| 2 | **P0** | Vessel (MMSI) leakage across splits | ✗ unmeasured | Measure overlap; report "new-vessel" and "seen-vessel" scores; group splits by MMSI | ½ day |
| 3 | **P0** | Confidence intervals ignore clustering by date and vessel | ✗ | Cluster (block) bootstrap by date, with vessel-level resampling | ½ day |
| 4 | **P0** | Protocol frozen before the new data is seen | ✗ | Write `docs/evaluation-protocol.md` and tag it in git before scoring | 2 h |
| 5 | P1 | Classification metric suite | ◐ | Per-class P/R/F1, macro-F1, MCC, log-loss, Brier, ECE; length MAE/RMSE/bias/% error | ½ day |
| 6 | P1 | Detection metric suite | ◐ | PR curve over the CFAR threshold, AP, F1 at a match radius, per-size recall, false alarms per km², end-to-end score | 1 day |
| 7 | P1 | Hyperparameter-tuning protocol | ✗ | Tune only on validation (or grouped CV inside training dates), with an equal budget for every model | 1 day |
| 8 | P1 | Multiple comparisons | ◐ (caveat only) | Separate exploratory from confirmatory; Holm correction for the confirmatory family | 2 h |
| 9 | P1 | Seed and split variance | ◐ | Keep 5 seeds; add variance over training-date subsets/folds; report both | in #7 |
| 10 | P1 | Calibration | ◐ (conformal only) | Reliability diagrams, ECE, temperature scaling fitted on validation | ½ day |
| 11 | P1 | AIS label noise | ✗ | Per-MMSI consistency check, manual audit of ~100 chips, noise rate on the test set, cleanlab | 1 day |
| 12 | P1 | Baselines and ablations | ◐ (good start) | Add a tuned-baseline rule, ablation table for the final model, chip-size and matcher ablations | ½ day |
| 13 | P1 | Selection bias of the pipeline | ✗ | Report classification on all detections, not only AIS-paired ones; end-to-end metric | in #6 |
| 14 | P2 | Experiment tracking and run manifests | ◐ | Record git SHA, dirty flag, data hash, config, environment, hardware per run (MLflow or a JSON manifest) | ½ day |
| 15 | P2 | Determinism | ◐ | Deterministic flag (cuDNN/cuBLAS settings), seed every RNG, document what stays non-deterministic | 2 h |
| 16 | P2 | Environment pinning | ◐ | `environment.yml` unpinned except torch; generate a cross-platform lock (conda-lock) and pin `pyproject` deps | 2 h |
| 17 | P2 | Data card and model card | ✗ | `docs/data-card.md`, `docs/model-card.md` (templates in §8) | ½ day |
| 18 | P2 | ML Code Completeness | ◐ (3 of 5) | README with results table + exact commands; release weights (e.g. GitHub release) | ½ day |
| 19 | P2 | Leakage unit tests | ✗ | Tests that fail if any date or (optionally) MMSI is in two splits | 1 h |
| 20 | P2 | Pre-registration for the Great Belt and other straits | ✗ | Template in §9; tag in git before running | 2 h |

✗ missing, ◐ partial, ✓ done.

---

## 1. Vocabulary used in this document

| term | meaning | physics analogue |
|---|---|---|
| **training set** | examples the model's weights are fitted on | the data you fit a model's free parameters to |
| **hyperparameter** | a setting chosen by the researcher, not fitted by gradient descent: learning rate, number of epochs, CFAR threshold *k*, tree depth, which inputs to use, even which architecture | the analysis choices: binning, cuts, fit range |
| **validation set** | held-out examples used to *choose* hyperparameters and models | a control region / sideband used to tune cuts |
| **test set** | held-out examples used **once**, at the end, to report performance | the signal region of a **blind analysis**: you unblind once, after freezing everything |
| **data leakage** | any route by which information about the test examples reaches the model or the researcher's choices | tuning cuts while looking at the signal region |
| **grouped split** | a split in which all examples sharing a group key (a date, a ship) go to the same side | keeping all events of one run on one side |
| **baseline** | the simplest reasonable method; a result is only meaningful relative to it | the background-only expectation |
| **ablation** | removing one component from the final model to measure what it contributes | turning off one systematic correction at a time |
| **seed** | the number that starts a random-number generator; different seeds give different weight initialisations, data order, augmentation | repeating a Monte Carlo with a different random seed |
| **confidence interval (CI)** | a range that, over repeated studies, contains the true value with the stated probability | the usual frequentist interval |
| **multiple comparisons** | testing many hypotheses inflates the chance of at least one false "significant" result | the look-elsewhere effect / trials factor |
| **calibration** | whether predicted probabilities match observed frequencies (of the ships given 70%, are 70% right?) | a well-calibrated detector response |
| **label noise** | wrong labels in the data; here, wrong AIS ship types or lengths, or a detection paired with the wrong AIS ship | mis-measured truth in the calibration sample |
| **pre-registration** | writing down the hypotheses, data, metrics and analysis plan before seeing the result | blinding + an approved analysis note before unblinding |

---

## 2. P0: the test set has been used for model selection

### What the rule is

In ML the data are split three ways: **train** (fit the weights), **validation** (choose everything else), and
**test** (report, once). The reason is the same as in a blind analysis. Every decision made after looking at a score
nudges the result towards that particular sample's noise. If you try *N* models on one test set and report the best,
the best score is the maximum of *N* noisy estimates and is biased upwards even if all *N* models are equally good.
This is called the **winner's curse** or **test-set overfitting**.

How big is it here? The bootstrap standard error of balanced accuracy on 198 ships is about 3.5 points (math.md §25).
For *N* independent, equally good models, the expected maximum is roughly the mean plus σ·E[max of N standard
normals], which is +1.5σ for N = 10 and +2σ for N = 25, i.e. **+5 to +7 points**. The real bias is smaller, because the
models are scored on the same ships and their errors are correlated (the paired comparison exploits exactly that), but
it is not zero, and it cannot be computed after the fact.

### What the project did

* Run 1 did use a validation set (math.md §19: "choices were made with the test dates removed (`--drop-dates`),
  scoring on two other dates (10-31, 11-07)"). Good, but **2026-11-07 is now one of the nine November test dates**
  (`DEFAULT_TEST` in `scripts/train.py`), and 2026-10-31 is now a calibration date. The learning rate (3e-4) and the 60
  epochs were therefore tuned partly on a current test date.
* From run 2B onwards, every experiment uses `--test-dates` = the nine November dates and no validation set: steps
  1a/1b/2/3, no-class-weights, no-augmentation, four ladder rungs, 27 learning-curve runs, conformal runs, ResNet scratch,
  ResNet ImageNet, ResNet SSL. Decisions taken from those scores include: keep absolute σ0 normalisation, keep class
  weights, keep augmentation, drop the measured size, prefer ResNet-18, prefer SSL pretraining. The code even says so:
  "The same test dates are used for every experiment, so runs can be compared" (`scripts/train.py` docstring).
* `train_one` evaluates the test set **every epoch** and the training-curve plot shows test accuracy per epoch.
  Even without early stopping, a curve like this invites choosing the number of epochs by looking at test.
* The CFAR threshold `k = 12` "was tuned on the 2026-11-20 Øresund scene" (`src/no_ship_sherlock/detect.py`), and
  2026-11-20 is a November test date. The Doppler matcher's noise model was fitted on 11 scenes that include it.
  These affect which ships become labelled examples rather than the classifier directly, so the effect is small, but
  it is still a test date used for tuning.

### The fix

1. **Rename, don't delete.** The nine November dates become the **validation set**. All results so far are
   *validation* results; say so in math.md and the logbook.
2. **Seal a new test set now**, before anyone computes a score on it:
   * **Temporal test**: the newest dates among the 48 scenes being downloaded (or a whole later month), processed
     with the frozen pipeline. Choose the dates by a rule written down in advance (e.g. "all scenes from December 2026
     and later"), not by looking at them.
   * **Spatial test**: the Great Belt scenes (already planned as the unseen area).
   Store the list of test scene IDs in `configs/splits.toml`, commit it, and tag the commit (e.g. `protocol-v1`).
   **Coordination point:** the thread running the SLC pilot is processing these scenes right now; it must not score
   classifiers on the test dates.
3. **Remove test evaluation from the training loop.** Track validation loss and validation metrics per epoch;
   compute test metrics only in a separate `scripts/evaluate_test.py` that takes a frozen model hash and refuses to run
   twice for the same model unless forced (it can append to a log `outputs/test_access_log.jsonl`, which makes test
   access auditable).
4. **Use the test set once**, for the final pre-declared comparison (§9), and report every model that was scored on it,
   not only the winner.
5. If more selection is needed later, re-split: draw a *new* test block, and the old test becomes validation. Each
   unblinding consumes a test set.

---

## 3. P0: leakage through the same vessel or the same scene

### Why it matters

Leakage means the test examples are not independent of the training examples in the way the deployment situation
requires. The project's deployment is "a different strait", where **every ship is new**. A date-based split
guarantees new images but not new ships. A regular ferry crossing the Øresund on 25 training dates and 6 test dates
lets a model score points by recognising that ferry's particular radar signature, which does not transfer.
In a simulation, a pure memoriser (1-nearest-neighbour) scores about 63% balanced accuracy
with a date split when 15% of ships are repeat visitors, against 50% on genuinely new ships.

The project already knows this argument (math.md §19 uses it to justify splitting by date rather than at random), but
it only applies it to images. The `mmsi` column is saved in every `test_predictions.npz` and in the chips file, so the
check is cheap.

### Other leakage routes found

| route | where | severity |
|---|---|---|
| same MMSI in train and test | `split_by_date` groups by date only | **high**, unmeasured |
| test date used to tune CFAR *k* and fit matcher noise | `detect.py`, `calibrate_matcher.py` on 11 scenes incl. 2026-11-20 | low |
| test date (11-07) used to tune learning rate and epochs in run 1 | math.md §19 | low to medium |
| land/sea mask is the median of **all** scenes, including test | `scripts/build_sea_mask.py` | low (unlabelled, transductive) |
| fixed-object filter uses detections from all scenes, including test | `static_clutter.py` | low (unlabelled, but it decides which test detections exist) |
| standardisation of scalars | `train.py` uses training mean/sd | none ✓ |
| class weights | from training labels | none ✓ |
| SSL pretraining chips | training dates only (`make_unlabelled_chips.py`) | none ✓ |
| conformal calibration | separate October dates | none ✓ |

### The fix

1. **Measure** (proposal for a small script, `scripts/split_report.py`):

   ```python
   d = np.load("data/processed/chips/chips_s0_vvvh_abs.npz")
   test = np.isin(d["date"], TEST_DATES); train = ~test & ~np.isin(d["date"], CAL)
   seen = np.isin(d["mmsi"][test], d["mmsi"][train])
   print(f"{seen.mean():.0%} of test chips are ships also in training "
         f"({len(set(d['mmsi'][test][seen]))} distinct MMSIs)")
   # per class: ferries (Passenger) are expected to be the worst
   for c in range(4): print(CLASSES[c], seen[d["cls"][test] == c].mean())
   # repeats inside test: chips per MMSI
   print(np.bincount(np.unique(d["mmsi"][test], return_counts=True)[1]))
   ```
2. **Report two numbers** for every model: on **new vessels** (MMSI never in training) and on **seen vessels**. The
   new-vessel score is the headline for "another strait"; the seen-vessel score is relevant for monitoring a strait you
   trained on. The gap between them *is* the leakage.
3. **For model selection, split by date *and* MMSI.** In scikit-learn terms this is a `GroupKFold` or
   `StratifiedGroupKFold` with a group key that merges dates and vessels (a "connected components" grouping: two chips
   are in the same group if they share a date or an MMSI). With many repeat visitors this can make a few huge groups,
   so the practical version is: split by date, then **drop from validation/test any chip whose MMSI is in training**
   (or, to keep the test set intact, drop those MMSIs from training).
4. **Deduplicate within the test set for the headline number**: score each vessel once (e.g. average its predictions),
   or weight each chip by 1 / (number of chips of that vessel), so a ferry seen on six dates does not count six times.
5. Document the transductive steps (sea mask, static filter) in the data card, or rebuild them from training dates
   only for the sealed test.

### Measured on 2026-12-16 (chips_s0_vvvh_abs.npz)

The check in step 1 has now been run. Splits: test = the 9 November dates (`DEFAULT_TEST` in `scripts/train.py`),
calibration = the 7 October dates (`CAL` in `scripts/conformal_dates.py`), training = everything else (828 chips).
One detail matters: the three runs scored below (`resnet18_ssl`, `s0_vvvh_abs`, `ladder_forest`) were trained on
**998** chips, i.e. training *plus* the calibration dates (their `metrics.json` has `n_train = 998`), so for them a
ship "seen in training" also includes ships seen on the October calibration dates. Both views are given.

**How much overlap there is.** The test set has 198 chips of 155 distinct vessels on 9 dates. Most vessels appear
once (128 of 155); 19 appear twice, 4 three times, 1 four times, 2 five times, 1 six times.

| share of chips whose MMSI is also in training | all | Cargo | Tanker | Passenger | Other |
|---|---|---|---|---|---|
| test vs training (828 chips, cal excluded) | 30% (59/198; 45 vessels) | 24% | 28% | 32% | 52% |
| test vs training actually used by the runs (998 chips) | 42% (84/198; 56 vessels) | 30% | 41% | **91%** (20/22) | 52% |
| calibration vs training (828 chips) | 44% (74/170; 54 of 141 vessels) | 33% | 33% | 63% | 69% |

**Does seeing the ship before help?** Balanced accuracy (BA) and macro-F1, averaged over the 5 seeds, split by
whether the test chip's vessel was in the training set the run actually used (998 chips):

| run | all (n=198) BA / F1 | seen (n=84) BA / F1 | unseen (n=114) BA / F1 | seen − unseen BA, 95% CI (bootstrap over vessels) |
|---|---|---|---|---|
| resnet18_ssl | 0.553 / 0.536 | 0.484 / 0.473 | 0.540 / 0.526 | −0.30 to +0.10 |
| s0_vvvh_abs | 0.517 / 0.502 | 0.483 / 0.478 | 0.460 / 0.458 | −0.18 to +0.15 |
| ladder_forest | 0.482 / 0.477 | 0.480 / 0.472 | 0.440 / 0.430 | −0.19 to +0.19 |

(With the stricter 828-chip training set: seen n=59, unseen n=139; resnet18_ssl 0.551 vs 0.543, s0_vvvh_abs 0.529
vs 0.494, ladder_forest 0.443 vs 0.490 BA.)

**What this means.** The overlap is real and large: 4 in 10 test chips are ships the models had already been trained
on, and almost every test ferry (20 of 22 Passenger chips) is a repeat visitor. So the test set does *not* measure
"a strait with only new ships", which is the stated deployment. However, the models do **not** score clearly better
on ships they have seen: the seen-minus-unseen gap goes both ways and every confidence interval contains zero. At
this accuracy level (about 0.5 balanced accuracy on 4 classes) the models do not appear to be memorising individual
ships' radar signatures, so the headline numbers are probably not inflated much by this leakage. That is a weak
reassurance, not a clean bill: the subsets are small (the intervals are ±0.15 to ±0.2 wide), the seen and unseen
subsets have very different class mixes (seen is mostly ferries), and the leakage could start to matter as soon as a
model gets better. The fixes above (report new-vessel scores as the headline, split by date and MMSI for selection,
count each vessel once) still apply. The calibration set has the same problem (44% of its chips are training
vessels, against 30% for test with the same training set). This matters for the conformal coverage guarantee,
which assumes calibration and test chips look alike to the model; if seen ships got easier, a calibration set with
more seen ships would make the prediction sets too small on new ships.

---

## 4. P0: confidence intervals that respect the data's structure

### The issue

`no_ship_sherlock.evaluate.summarise` and `scripts/paired_compare.py` resample **ships** independently. The bootstrap is
valid only if the resampled units are independent and identically distributed. Here two kinds of dependence exist:

* **Date clustering.** All ships on one date share wind, sea state, incidence angle and the satellite's orbit. If
  November 14 was windy, many ships that day are harder. In physics terms: a correlated systematic per run.
* **Vessel clustering.** The same ferry appears on several test dates.

With positive within-cluster correlation, the effective sample size is smaller than 198 (Kish design effect
1 + (m − 1)ρ for clusters of size m and intra-cluster correlation ρ), so the intervals are too narrow and paired
differences look more significant than they are. In a simulation of 9 dates of 22 ships, the naive 95%
bootstrap covers the truth about 80% of the time; resampling whole dates brings it to about 88–90% (still a little
short, because 9 clusters is very few).

### The fix

1. **Cluster bootstrap**: resample dates with replacement, keep all ships of each drawn date; optionally resample
   vessels within dates (a two-stage bootstrap). For paired comparisons, resample the same dates for both models.
2. **More clusters**: the sealed test should contain as many dates as possible (≥ 15–20), because cluster-level
   inference with fewer than ~10 clusters is unreliable whatever method is used.
3. Report the **number of dates and distinct vessels** next to every metric, not only the number of chips.
4. Keep the existing two-part error bar (seed spread + test-sample interval), and add a third source in model
   selection (§7): variance over training-set resamples (different training-date subsets), following Bouthillier et
   al. (2021).
5. For accuracy-type paired comparisons, an exact **McNemar test** (on the 2×2 table of "A right/B wrong" vs "A wrong/B
   right") is the standard companion to the paired bootstrap, with the same caveat about clustering.

---

## 5. P1: the standard metric suite

### Classification (ship type)

Definitions, for one class *c* treated as "positive":

* **precision** P = TP / (TP + FP): of the ships *called* Tanker, the share that are tankers.
* **recall** R = TP / (TP + FN): of the real tankers, the share found. (Balanced accuracy is the mean recall over classes.)
* **F1** = 2PR / (P + R), the harmonic mean: high only if both are high.
* **macro-F1** = mean of the per-class F1s (each class counts equally; the usual headline for imbalanced classes).
  **micro-F1** pools all classes, and for single-label problems equals accuracy. **weighted-F1** weights by class size.
* **Matthews correlation coefficient (MCC)** and **Cohen's κ**: chance-corrected agreement, 0 = chance, 1 = perfect.
* **Confusion matrix**, raw counts *and* row-normalised (recall view) *and* column-normalised (precision view).
* **Probabilistic quality**: **log-loss** (cross-entropy on test, the proper scoring rule the network optimises),
  **Brier score** (mean squared error of the probability vector), **expected calibration error (ECE)** (§10).
* **Prediction-set metrics** for conformal (already there): coverage, per-class coverage, mean set size.

Report all of these per seed, then mean ± seed SD and cluster-bootstrap 95% CI. In code: `sklearn.metrics.
classification_report(output_dict=True)`, `f1_score(average="macro")`, `matthews_corrcoef`, `log_loss`,
`brier_score_loss` (per class, one-vs-rest), plus a 15-bin ECE function.

### Length regression

Currently: median absolute error. Add **mean absolute error**, **RMSE**, **bias** (mean signed error; the SAR blob
length is known to overestimate small ships, math.md §24), **median absolute percentage error** (a 10 m error matters
more on a 30 m boat than on a 300 m tanker), **R²**, and errors **binned by true length**. The xView3-SAR challenge
scores length with a relative (percentage) error; reporting one would make results comparable to that literature.

### Detection (is there a ship here?)

Currently: one precision/recall point from the 2026-11-20 scene (math.md §12), with precision counted against AIS,
which undercounts real ships (non-AIS boats look like false alarms).

Add:

1. **A match criterion**: a detection is a true positive if it lies within *r* metres of an AIS position (after the
   Doppler shift), one-to-one (the Hungarian matcher already does this). xView3 uses 200 m; state *r* and keep it fixed.
2. **Precision–recall curve** obtained by sweeping the CFAR threshold *k*, and **average precision (AP)**, the area
   under it. With a single class, **mAP** (mean AP over classes) is the same as AP; if detection and type are merged
   ("detect a tanker"), mAP averages AP over the four types.
3. **F1 at the operating point** and the threshold that maximises F1 on **validation** scenes.
4. **Recall by ship length** (small boats are the hard case) and by distance to shore (xView3 reports close-to-shore F1
   separately).
5. **False alarms per 1000 km²** of sea, the standard radar figure of merit, alongside precision (which depends on how
   many ships there are).
6. **Ground-truth caveat**: AIS-unpaired detections are a mix of false alarms and dark boats. Report precision as a
   **lower bound**, and (as already done in the dark-vessel study) use injection tests for recall. A small manually
   labelled subset (e.g. 200 unpaired detections checked by eye, or against an optical image where one exists) gives an
   estimate of the true false-alarm share.
7. **End-to-end score**: the classifier is currently evaluated only on detections that were paired with AIS, which is a
   selected, easier subset (bigger, AIS-carrying ships). Report the full pipeline's score: of all AIS ships in the
   scene, how many were detected *and* correctly typed and sized. xView3 likewise folds detection F1, close-to-shore
   detection F1, classification F1 and a length score into one aggregate. This is item 13 in the table.

---

## 6. P1: hyperparameter tuning protocol

**Hyperparameters in the project**: CFAR *k*, guard/background window sizes, the matcher's gate, chip size (64 px),
normalisation, learning rate, epochs, batch size, length-loss weight, dropout, weight decay, class weights, augmentation
set, tree depth/number of trees, SSL temperature, views and epochs.

Today they are set by hand, some on test data (§2), some by defaults, and the CNN and the tree models received
different amounts of tuning (the trees mostly scikit-learn defaults). A comparison between a tuned model and an
untuned baseline is biased in favour of the tuned one.

**Standard protocol**:

1. Declare the search space and **budget** in a config file *before* searching (e.g. 30 trials per model family).
2. Score each trial on **validation only** (the November dates, MMSI-filtered as in §3), or by **grouped
   cross-validation** over training dates (k-fold where each fold holds out whole dates).
3. Give every model family the **same budget**. Random search or a Bayesian optimiser such as Optuna is standard;
   grid search is fine for 1–2 knobs.
4. Pick the configuration by validation score, retrain on train + validation with that configuration (optional, but
   then the number of epochs must be fixed, not early-stopped), and evaluate once on test.
5. If cross-validation is used both to tune and to estimate performance, use **nested cross-validation** (an inner
   loop to tune, an outer loop to score), because tuning on the same folds you report is optimistic (Cawley & Talbot
   2010).
6. Log every trial, not only the winner.

---

## 7. P1: multiple comparisons, seeds and what counts as a finding

math.md §26 already says: "With 10 tries, one of them can show p < 0.05 by luck alone". The standard practice turns that
caveat into procedure:

* **Exploratory vs confirmatory.** Everything done on the November data so far is *exploratory*: it generated
  hypotheses (absolute σ0 helps; SSL helps; trees match CNNs on type). A *confirmatory* test is a short, pre-declared
  list of comparisons run once on the sealed test set (§9).
* **Family-wise correction** for the confirmatory list: **Holm–Bonferroni** (sort the *p*-values, compare the *i*-th
  smallest with α/(m − i + 1)) controls the probability of any false positive and is never worse than Bonferroni. For
  long exploratory tables, **Benjamini–Hochberg** controls the false-discovery rate instead.
* **Report effect sizes with intervals**, not "significant / not significant". The paired-difference tables already do
  this; keep them.
* **Seeds**: 5 seeds is a reasonable minimum for small CNNs. Report the seed SD *and* the per-seed values; never pick
  the best seed. Save the weights of every seed (only seed 0 is saved now, `models/shipnet_<tag>.pt`), or ensemble them
  and say so (the conformal script averages seeds into an ensemble, which is a different model from "one network").
* **Split variance**: one fixed train/test split hides how much the score depends on which dates were chosen. The
  learning-curve runs already contain this information (3 date subsets per fraction); make it a standard column.

---

## 8. P1/P2: other items

### 8.1 Calibration (item 10)

A classifier is **calibrated** if, among the ships it gives 70% "Cargo", about 70% are cargo ships. Neural networks
trained with cross-entropy are often over-confident (Guo et al., 2017). The project has conformal prediction, which
gives a coverage guarantee *regardless* of calibration, but calibration itself is not measured.

Add: a **reliability diagram** (confidence binned on x, accuracy in each bin on y; the diagonal is perfect), the
**expected calibration error** ECE = Σ_b (n_b/n) |acc_b − conf_b|, the Brier score and log-loss; then **temperature
scaling** (divide the logits by one scalar T fitted by minimising log-loss on validation) and report the same scores
on test after scaling. Conformal coverage should then be reported per class and per date as now.

### 8.2 AIS label noise (item 11)

The labels are not ground truth. Sources of error:

* **Self-reported ship type**: the AIS static message type code is typed in by the crew and is sometimes wrong,
  out of date or left at a default value; the mapping from ~100 AIS codes to 4 classes merges very different vessels
  into "Other".
* **Self-reported dimensions**: the A+B distances that give length are also entered by the crew.
* **Mis-pairing**: a detection paired with the wrong AIS ship takes that ship's labels. The matcher calibration
  (math.md §21) gives a gate, not a pairing-error rate.

Standard practice is to **estimate the noise rate** and say how it limits the achievable score:

1. **Consistency per MMSI**: the type and length of an MMSI should not change between dates. Count MMSIs whose
   class or length changes.
2. **Manual audit**: draw ~100 random training chips and ~100 test chips, check the MMSI's type and length against a
   public ship register, and record the error rate with a binomial CI. A 10% label-error rate on test caps measured
   accuracy at about 90% and adds noise to every comparison.
3. **Confident learning** (Northcutt et al., 2021; the `cleanlab` package): out-of-fold predicted probabilities flag
   examples whose label disagrees with the model; review the flagged ones by hand.
4. Report the number of pairs per date whose AIS–detection distance is near the gate limit (likely mis-pairs).
5. If the noise is substantial, try a noise-robust loss (label smoothing, symmetric cross-entropy) as an ablation.

### 8.3 Baselines and ablations (item 12)

The ladder (majority, chance, length rule, logistic regression, forest, boosting) is good. To complete it:

* Give the trees the same tuning budget as the CNN (§6), otherwise "trees tie the CNN" is under-stated.
* Add a **k-nearest-neighbour** baseline on the 9 features: it doubles as a memorisation probe (if it does well on
  seen vessels and badly on new ones, the vessel leakage is real).
* For the final model, a **single ablation table**: final model minus one component at a time (SSL pretraining,
  absolute σ0, VH, augmentation, class weights, length head), all on validation, 5 seeds each.
* Data-pipeline ablations that are currently untested: chip size (48/64/96 px), radius vs Doppler-aware matcher
  labels, and the static-object filter.

### 8.4 Experiment tracking (item 14)

Each `outputs/runs/<tag>/metrics.json` records arguments and scores, which is a good start, but not the code version,
the exact data, or the environment, and tags can be overwritten by re-running. A reviewer must be able to answer
"which code, which data, which environment produced this number?".

Add to every run a **manifest**: `git rev-parse HEAD`, whether the working tree was dirty (and the diff), SHA-256 of
the chips file and of `configs/*.toml`, the full argument list, `torch`/CUDA/driver versions and GPU name, start and
end time, and the random seeds. Either write it as `manifest.json` next to `metrics.json` or use **MLflow** (already
anticipated: `mlruns/` is in `.gitignore`), which stores parameters, metrics, artefacts and the git commit per run and
gives a comparison UI. Make run folders immutable (refuse to overwrite an existing tag, or add a timestamp).

### 8.5 Determinism (item 15)

`train.py` seeds `torch` and `numpy`, which fixes initialisation and data order. GPU kernels (cuDNN convolutions,
atomic additions) can still give run-to-run differences. Add a `--deterministic` flag that sets
`torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark = False`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, seeds Python's `random` and `torch.cuda.manual_seed_all`. Use it for the final runs,
and state in the README which results are bit-reproducible and which only statistically (within the seed SD).

### 8.6 Environment (item 16)

`environment.lock.yml` (exact versions) exists, which is the main thing. Remaining gaps: `environment.yml` pins only
torch/torchvision; `pyproject.toml` declares no dependencies; the lock is a Linux-x86 conda export. Use `conda-lock`
for a multi-platform lock, add dependencies to `pyproject.toml`, and record the NVIDIA driver/CUDA version in the
README.

### 8.7 Data card and model card (item 17)

A **data card** ("datasheet", Gebru et al. 2021) documents the dataset: motivation; sources and licences (Copernicus
Sentinel data licence, Danish Maritime Authority AIS terms); area and dates; processing steps (calibration, cropping,
CFAR, matching, static filter); labelling and its known errors; split definitions (dates, MMSI policy); class balance
per split; transductive steps; known biases (AIS-carrying ships only; one strait; autumn weather; IW mode 10 m pixels).

A **model card** (Mitchell et al. 2019) documents a trained model: intended use and out-of-scope uses (e.g. not for
enforcement decisions without a human); training data; metrics with CIs on validation and the sealed test, broken down
by class, length bin, date and new/seen vessel; calibration; known failure modes (small boats, Tanker vs Cargo);
ethical considerations (surveillance of small craft); and the run manifest.

### 8.8 ML Code Completeness (item 18)

| item | status |
|---|---|
| dependencies specified | ✓ (`environment.yml` + lock) |
| training code | ✓ |
| evaluation code | ✓ |
| pretrained models available | ✗ (`models/` is not versioned; attach the final weights to a GitHub release with their SHA-256) |
| README with results table and the commands to reproduce it | ✗ (README is setup only; math.md has the tables but no one-command reproduction) |

Add a `Makefile` or `scripts/reproduce.sh` that goes from raw scenes to the final table, and a results table in the
README that links to the run manifests.

### 8.9 Leakage tests (item 19)

Add to `tests/`: a test that loads `configs/splits.toml` and asserts that train, validation, calibration and test
dates are disjoint, and that test scene IDs never appear in any file used for training or for SSL pretraining; and a
reporting test that prints the MMSI overlap (failing only if a policy says it must be zero).

---

## 9. P0/P2: a proposed evaluation protocol (to freeze before unblinding)

This is the concrete plan the fixes add up to. It should be committed as `docs/evaluation-protocol.md` with the split
definitions in `configs/splits.toml`, and tagged (`git tag protocol-v1`) **before** any score on the new data is
computed. The tag's timestamp is the pre-registration.

**Splits (Øresund)**

| split | dates | used for |
|---|---|---|
| train | Aug–Oct 2026 minus calibration dates | fitting weights, SSL pretraining |
| calibration | the 7 October dates in `conformal_dates.py` | conformal thresholds, temperature scaling |
| validation | the 9 November dates (formerly "test") | all model, hyperparameter and threshold choices |
| **test (sealed)** | dates chosen by rule from the new scenes, e.g. all scenes after 2026-11-30 | reported once |
| **Great Belt (sealed)** | all Great Belt scenes, same date rule | spatial generalisation, reported once |

MMSI policy: report *all*, *new-vessel* and *seen-vessel* scores; the headline is *new-vessel*.

**Pre-registration template (Great Belt; same structure for any other strait)**

1. *Question*: does the frozen Øresund model keep its validation performance in an unseen strait?
2. *Frozen artefacts*: model weights SHA-256, code commit, pipeline configs (CFAR *k*, matcher, chip size).
3. *Data*: selection rule for scenes (dates, AOI polygon, orbit, mode), AIS source, labelling rule, exclusions
   (cloud is irrelevant for SAR; exclude scenes with missing AIS days), all written before download or before looking.
4. *Primary metrics*: macro-F1 (type), median absolute percentage error (length), detection AP and F1 at 200 m.
   Secondary: per-class P/R/F1, ECE, conformal coverage at 90%, new-vessel vs seen-vessel.
5. *Hypotheses* with directions, e.g. H1: macro-F1 on Great Belt ≥ validation macro-F1 − 5 points; H2: conformal
   coverage ≥ 85%; H3: detection recall for ships > 50 m ≥ 80%.
6. *Statistics*: cluster bootstrap by date (10 000 resamples), Holm correction across H1–H3.
7. *What happens if a hypothesis fails*: report it; any fix is new exploratory work and needs a new sealed test.
8. *Straits outside Denmark*: there is often no free historical AIS archive like the Danish one, so the ground truth must be
   arranged in advance (e.g. record live AIS during planned Sentinel-1 passes, or buy archived AIS), and the labelling
   rule written down first. Expect domain shift (different traffic mix, more fast ferries, different sea state):
   state in advance which shift measures will be reported (class mix, length distribution, σ0 sea level).

---

## 10. Mapping to the checklists

**REFORMS modules** (✓ met, ◐ partly, ✗ not yet):

| module | status | where addressed |
|---|---|---|
| 1 Study goals (population, claims, motivation) | ◐ | add to README / model card: target population = AIS-carrying vessels in straits, IW GRD |
| 2 Computational reproducibility | ◐ | §8.4–8.8 |
| 3 Data quality (provenance, label noise, sample size) | ◐ | §8.2, data card |
| 4 Data preprocessing (exclusions, transductive steps) | ◐ | §3 table, data card |
| 5 Modelling (baselines, tuning, selection) | ◐ | §6, §8.3 |
| 6 Data leakage | ✗ | §2, §3, §8.9 |
| 7 Metrics and uncertainty | ◐ | §4, §5, §7, §8.1 |
| 8 Generalisability and limitations | ✗ | §9 (Great Belt, other straits), model card |

**NeurIPS checklist items most affected**: *claims match results* (the "best model" claims are validation results);
*experimental settings/details* (splits and tuning must be fully specified); *statistical significance* (clustered
CIs, multiple comparisons); *reproducibility* (manifests, released weights); *licences* (Copernicus, DMA AIS);
*limitations* (AIS-only labels, one strait, one season).

---

## 11. Changes to route to the code (no code was changed in this audit)

In suggested order:

1. `configs/splits.toml` + `docs/evaluation-protocol.md`, tagged `protocol-v1` (before the 48 new scenes are scored).
2. `scripts/split_report.py`: date/MMSI overlap report (§3).
3. `train.py`: replace per-epoch test evaluation with validation; `--val-dates`; no test scoring inside training.
4. `scripts/evaluate_test.py`: frozen-model evaluation with a test-access log.
5. `no_ship_sherlock/evaluate.py`: full metric suite (§5), cluster bootstrap by date with optional vessel level (§4),
   new/seen-vessel breakdown, McNemar.
6. Detection evaluation script: PR curve over *k*, AP, F1 at 200 m, per-length recall, false alarms per km², end-to-end.
7. `scripts/tune.py`: equal-budget random/Optuna search on validation for CNN and trees.
8. Run manifest (or MLflow) in every script that writes `outputs/runs/`; immutable run folders; save all seeds.
9. `--deterministic` flag.
10. Label-noise audit script (per-MMSI consistency, cleanlab) and a manual-audit sheet.
11. `docs/data-card.md`, `docs/model-card.md`, README results table, `scripts/reproduce.sh`, weights release.
12. `tests/test_splits.py`.
13. Re-run the existing comparisons under the new protocol on validation, with the new metrics, and update math.md
    §29–33 with the honest labels ("validation").

---

## References

* Kapoor, S. et al. (2024). REFORMS: Consensus-based recommendations for machine-learning-based science. *Science Advances* 10, eadk3452.
* Kapoor, S. & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9).
* NeurIPS Paper Checklist guidelines (neurips.cc).
* Papers with Code (2020). ML Code Completeness Checklist (github.com/paperswithcode/releasing-research-code).
* Pineau, J. et al. (2021). Improving reproducibility in machine learning research. *JMLR* 22.
* Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40.
* Cawley, G. & Talbot, N. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 11.
* Recht, B. et al. (2019). Do ImageNet classifiers generalize to ImageNet? *ICML*.
* Dwork, C. et al. (2015). The reusable holdout: preserving validity in adaptive data analysis. *Science* 349.
* Dietterich, T. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation* 10.
* Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. *MLSys*.
* Varoquaux, G. (2018). Cross-validation failure: small sample sizes lead to large error bars. *NeuroImage* 180.
* Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
* Northcutt, C. et al. (2021). Confident learning: estimating uncertainty in dataset labels. *JAIR* 70.
* Gebru, T. et al. (2021). Datasheets for datasets. *CACM* 64(12).
* Mitchell, M. et al. (2019). Model cards for model reporting. *FAccT*.
* Paolo, F. et al. (2022). xView3-SAR: Detecting dark fishing activity using synthetic aperture radar imagery. *NeurIPS Datasets and Benchmarks*.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6.
