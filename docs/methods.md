# Methods

What each stage computes, and why. Results are in [results.md](results.md); the evaluation rules are in
[evaluation-protocol.md](evaluation-protocol.md) and [experiment-plan-v2.md](experiment-plan-v2.md).

## 1. Images

Input: Sentinel-1 IW GRDH products (C-band, 5.5 cm; 10 m pixels, about 20 m resolution; VV and VH). Each image is cropped to the
area of interest and resampled bilinearly from its ground control points to a 10 m UTM grid (`s1_crop.py`).

The detector runs on the raw amplitude in dB, 20·log10(DN). The classifiers use calibrated backscatter from the product's look-up
table A: σ⁰ = DN² / A². Calibration removes the antenna pattern and differences between satellites, so brightness means the same
thing in every image.

## 2. Detection

1. **Sea mask.** The per-pixel median over dates removes ships and leaves land and sea. Otsu's threshold on the smoothed
   median separates them; water bodies under 50 km² are dropped, and a 500 m coastal strip is excluded.
2. **CFAR.** A pixel with intensity I is flagged if I > μ + k·s, where μ and s are the mean and standard deviation in a ring around it
   (81 px box minus a 31 px guard box) and k = 12. The threshold follows the local sea state. A Gaussian sea would suggest a far
   lower k, but speckle is closer to Gamma-distributed (≈ 4.4 looks) and real sea is heavier-tailed still.
3. **Grouping.** Touching pixels form one object (at least 6 px), placed at its intensity-weighted centre.
4. **Fixed objects.** A position detected within 60 m in at least 3 images is a turbine, bridge pier or buoy, not a ship. Sealed
   images have no vote in this step or in the sea mask.

k was tuned on the 2026-11-20 image, which is a validation date.

## 3. Doppler shift and AIS matching

A SAR processor places a target along the flight track by its Doppler history. A ship with line-of-sight speed v_r (positive =
moving away) is therefore drawn displaced along the track by

$$\Delta x = -\frac{R}{V}\,v_r$$

with R the slant range and V the satellite speed: about 111 m per m/s here, so up to ±600 m for a fast ship. Nearest-neighbour
matching to AIS can then pick the wrong object. The matcher (`doppler_match.py`) instead:

1. interpolates each ship's AIS track to the moment the radar imaged that spot;
2. moves it by the predicted shift, with v_r = (**v**·**r̂**) sin θ from AIS speed and course (**r̂** = ground-range direction, θ =
   incidence angle);
3. attaches a 2 × 2 covariance Σ: position noise, the speed and course errors propagated through R/V, and the spread of the AIS time lag;
4. scores each detection–ship pair by the squared Mahalanobis distance d² plus ln(det Σ / det Σ₀), allows only d² ≤ 13.8 (99.9% of a
   χ² with 2 degrees of freedom), and solves the one-to-one assignment (Hungarian algorithm) with "leave unpaired" as an option.

The noise model was fitted by maximum likelihood on 1,306 correct pairs from 46 images. (The comment in
`configs/doppler_match.toml` says 11 images; the count is out of date, the fit is not. The file is left as frozen.) A mean AIS lag of 3.8 s (95% interval 3.2–4.3) is
clearly present, but correcting it changed the pairing of 1 detection in 1,113, so it is treated as uncertainty and not applied.

## 4. Ship chips and labels

Every AIS-paired, non-fixed detection gives a 64 × 64 px chip (640 m) in VV and VH. Labels are the AIS ship type, grouped into Cargo,
Tanker, Passenger and Other, and the AIS length. Chips are normalised as (σ⁰_dB − reference) / 10, with fixed references of −15 dB
(VV) and −25 dB (VH), so absolute brightness is kept.

The simple models use nine numbers per chip (`features.py`): log length and log width of the bright blob (√(12λ + 1) pixels, from
the eigenvalues λ of its pixel covariance), VV and VH peak, VV and VH sea level, VV contrast, VH/VV ratio, and the number of bright pixels.

## 5. Models

- **No learning:** majority class, chance, median length; a depth-2 tree on measured length.
- **Classical:** logistic regression, k-nearest neighbours, random forest, gradient boosting on the measured numbers.
- **ShipNet:** three convolutional blocks (16, 32, 64 maps), about 73,000 weights.
- **ResNet-18** on (VV, VH, VH − VV) enlarged to 128 px, started from random weights, from ImageNet, or from self-supervised pretraining.

The networks have two heads: ship type (cross-entropy with class weights w_k = N / (K n_k)) and log length (Huber loss). Log length makes the error
relative. Training uses Adam with a cosine schedule and random 90° turns and mirrors.

**Self-supervised pretraining** (SimCLR) uses unlabelled 80 px chips from training dates only. Two random views of a chip (crop, turn,
mirror, ±3 dB per layer, fresh speckle) must recognise each other among all other views in the batch (NT-Xent loss, temperature 0.2).

## 6. Scores and uncertainty

- **Type:** macro-F1 (primary), balanced accuracy, accuracy, per-class precision / recall / F1, MCC, κ, log-loss, Brier score, ECE.
- **Length:** median absolute percentage error (primary), median and mean absolute error, RMSE, bias, R².
- **Detection:** precision, recall, F1 and average precision against AIS. A real ship without AIS counts as a false alarm, so
  precision is a lower bound.
- **Seeds:** 5 per model; the spread is reported.
- **Cluster bootstrap:** whole dates are resampled, because ships in one image share weather and geometry. With 9 validation dates
  the nominal 95% intervals cover about 90% in simulation.
- **Comparisons** are paired (same ships, same resampled dates), with an exact McNemar test and Benjamini–Hochberg control at 10%
  for the exploratory set. The confirmatory tests on sealed data use Holm's correction.
- **Vessels:** scores are given for all ships, for vessels never seen in training, and for vessels seen in training.

## 7. Class weights and probabilities

Class weights make the model answer as if all types were equally common, so its probabilities overstate rare types. Reports therefore give
log-loss, Brier and ECE both as trained and after dividing each probability by w_k and renormalising. Type decisions use the
uncorrected model.

**Temperature scaling** divides the logits by one number T, fitted per seed on the calibration dates by minimising the log-loss. T > 1 makes the
model less confident. The predicted type never changes. ECE is compared with the value a perfectly calibrated model would show on the same
number of ships, because ECE is above zero by chance on small samples.

## 8. Conformal prediction

For each calibration ship the score is s = 1 − p(true type). With q the ⌈(n + 1)(1 − α)⌉-th smallest score, the set of types with
1 − p ≤ q contains the truth with probability at least 1 − α, if calibration and new ships are exchangeable. One threshold gives that
guarantee on average over ships; one per class gives it for each type. Length intervals use |log predicted − log true| the same way.

## 9. Detections without AIS

A moving detection with no AIS partner is tested against five ordinary explanations: a fragment of a brighter ship, an azimuth
ambiguity (a faint copy displaced along the track by v_g·PRF / |K_a|, 4.4–5.6 km here), an AIS ship nearby but outside the gate, the
image edge, and too few pixels. What is left is a "dark candidate". The share of real ships these tests keep is measured by hiding the
AIS of paired ships. Many small craft are not required to carry AIS, so a candidate is not evidence of wrongdoing.

## 10. SLC pilot

A small pilot compares the GRD chips with single-look complex (SLC) chips of the same ships, to decide whether the finer
SLC data are worth a full download. The decision rule was fixed in advance in [experiment-plan-v2.md](experiment-plan-v2.md) §9. It was not met,
so the project stays with GRD ([results](results.md#slc-pilot)).
