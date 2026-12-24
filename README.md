# no-ship-sherlock

**Finding ships in satellite radar images, and working out what kind of ship each one is and how long it is.**

The pipeline downloads Sentinel-1 radar images, detects ships with a classical detector, and labels them automatically by matching them to AIS, the
position reports that ships broadcast. It then trains models to predict **ship type** (Cargo, Tanker, Passenger, Other) and **length** from the
image alone. Uncertainty estimates and a pre-registered, sealed test are part of the design.

![Ship detections in the Øresund on 20 November 2026](docs/figures/detection_map.png)

*One Sentinel-1 image of the Øresund (2026-11-20, 05:23 UTC). Axes: UTM 33N easting and northing (km). Grey: radar amplitude (dB, uncalibrated); calm sea is dark, ships and
land are bright. Blue tint: land and coast, not searched. Green circles: detections matched to an AIS ship (25). Red circles: detections without AIS (64), such as wind turbines, bridge
piers and boats without AIS. Yellow crosses: AIS ships that were missed (3).*

## Status

| | |
|---|---|
| **Works today** | Sentinel-1 radar (GRD, 10 m pixels), in the Øresund between Denmark and Sweden |
| **In progress** | Retraining on more images with equal tuning for every model ([plan v2](docs/experiment-plan-v2.md)); a small pilot with finer SLC radar data |
| **Not done yet** | The sealed test, including the first test in a second strait (the Great Belt) |
| **Not supported** | Optical images or other satellites |

The code is not tied to one place: an area is a box in [`configs/dma_ais.toml`](configs/dma_ais.toml). Labels, however, need historical AIS, and the included reader covers the Danish archive.

## Results so far

> **These are validation scores, not test scores.** They come from 9 November 2026 dates that were also used to choose between more than 20 configurations, so the best numbers are
> optimistic. The sealed test sets have not been scored.

**Ship type and length**, first round: 998 training ships, 198 validation ships.

| model | macro-F1 (%) | balanced accuracy (%) | accuracy (%) | median length error (m) |
|---|---|---|---|---|
| ResNet-18, self-supervised pretraining | **53.6** [46.5, 59.2] | **55.3** [50.5, 60.9] | **61.4** [57.4, 65.1] | **9.7** [7.8, 12.1] |
| small CNN | 50.2 [44.8, 54.6] | 51.7 [47.1, 56.2] | 56.0 [52.0, 60.3] | 16.4 [14.7, 18.3] |
| random forest on 9 measured numbers | 47.7 [39.2, 55.2] | 48.2 [40.7, 56.3] | 56.8 [52.1, 61.5] | 11.6 [9.9, 14.7] |
| always Cargo / always the median length | – | 25.0 | 53.5 | 28.5 |

*Mean of 5 training seeds [95% bootstrap interval, resampling whole dates; with 9 dates, read them as roughly 90% intervals].*

- **Length works well**: the median error is about 10 m, on ships from 10 to 270 m.
- **Type is hard at 10 m resolution.** The best model beats chance clearly, but its lead over the random forest is not established (+6.0 points of macro-F1 [−1.1, +12.2]). Passenger ships are often taken for tankers.
- **Detection** finds about 94% of AIS ships over 50 m, but only 23% of those under 25 m (46 images).
- **Physics check**: moving ships appear displaced along the satellite track by the Doppler effect. The measured displacement follows the theory with slope 1.02 [1.01, 1.04], and the AIS matching uses it.

All models, figures and caveats: **[docs/results.md](docs/results.md)**.

**Plan v2 (validation):** *pending, results will be added here.*

**Sealed test:** *not scored yet, results will be added here.*

## How it works

```mermaid
flowchart LR
  S1[Sentinel-1 image] --> C[Crop to area] --> D[Detect ships]
  AIS[AIS reports] --> P[Position at image time<br/>+ Doppler shift]
  D --> M[Match]
  P --> M
  M -->|matched| L[Labelled chips<br/>type and length]
  M -->|no AIS| K[Look-alike checks<br/>dark candidates]
  D -->|unlabelled chips| U[Self-supervised<br/>pretraining]
  L --> T[Train and validate]
  U --> T
  T --> E[Sealed test,<br/>scored once]
```

1. **Detect.** A constant-false-alarm-rate (CFAR) detector flags pixels far brighter than the sea around them. Objects that stay in place over several dates, such as turbines and bridge piers, are removed.
2. **Label.** Each ship's AIS position is interpolated to the moment the radar imaged it, moved by its predicted Doppler shift, and matched one-to-one within a statistical gate.
3. **Learn.** Models range from a one-number length rule to a ResNet-18 pretrained without labels (SimCLR) on radar chips from the training dates.
4. **Quantify.** Conformal prediction gives sets of possible types and length intervals at a chosen confidence.
5. **Leftovers.** Moving detections without AIS are checked against known look-alikes, including radar ghosts of bright ships.

Formulas and design choices: **[docs/methods.md](docs/methods.md)**.

## Evaluation

The rules were fixed in git before any score on the test images existed, at tag [`protocol-v1`](https://github.com/GFrittoli/no-ship-sherlock/tree/protocol-v1).

| split | images | used for |
|---|---|---|
| train | Aug–Oct 2026, and odd months from Nov 2025 to Jul 2026 | fitting and pretraining |
| calibration | 7 dates in October 2026 | prediction sets, probability calibration |
| validation | 9 dates in November 2026 | choosing models |
| **sealed test, same strait** | Øresund, even months from Dec 2025 to Jun 2026 | scored once |
| **sealed test, new strait** | Great Belt, same even months | scored once |

- Splits are by **date**, so no image is in two splits. The same ship can return on another date, so scores are also given for vessels **never seen in training**.
- Intervals resample **whole dates**, since ships in one image share weather and geometry.
- Training, tuning and dataset scripts refuse or leave out sealed dates. One script may score them, and it logs every use.
- Four hypotheses with pass criteria are fixed in advance and will be reported whatever the outcome.

| document | content |
|---|---|
| [evaluation-protocol.md](docs/evaluation-protocol.md) and [`configs/splits.toml`](configs/splits.toml) | the frozen protocol and splits, unchanged since the tag |
| [experiment-plan-v2.md](docs/experiment-plan-v2.md) | the current plan, written before its runs, with dated amendments |
| [research-practice-audit.md](docs/research-practice-audit.md) | the self-audit that found the first "test" set had been reused, and led to the sealed one |

Frozen files keep the names in use when they were written. The package was then called `straitwatch`, scripts sat directly in `scripts/` (now in the subfolders below), and `docs/math.md` is now
`docs/methods.md`.

## Limitations

- **One training area and about a year of images.** Performance elsewhere is unknown until the Great Belt test.
- **Labels come from AIS**, which has wrong entries and misses many small boats. Detection precision is therefore a lower bound.
- **The classifier is trained and scored on detected ships that have AIS**, not on every ship at sea.
- **Small samples**: 22 passenger ships and 39 tankers in validation, so per-type scores are uncertain.
- **Dark candidates are unverified.** Many small craft need not carry AIS. Nothing here is suitable for enforcement decisions.

## Repository layout

```
configs/                 areas, data splits, matcher noise model, tuning search spaces
docs/                    methods, results, evaluation protocol, experiment plan, audit
src/no_ship_sherlock/    the library
  s1_*, slc              Sentinel-1 search, download, crop, calibration, geometry
  dma_ais, ais_match     AIS download, filtering, interpolation
  detect, static_clutter detection and removal of fixed objects
  doppler, doppler_match Doppler shift and AIS matching
  chips, features        image chips and measured numbers
  model, ssl             networks and self-supervised pretraining
  evaluate, conformal    scores, intervals, prediction sets
  splits, manifest       sealed-date guard, record of each run
  areas, dark            area definitions, look-alike checks
scripts/
  data/                  search and download images and AIS
  processing/            images to detections matched with AIS
  matching/              Doppler check, matcher calibration and comparison
  dataset/               labelled and unlabelled chips, split report
  training/              pretraining, tuning, training, the full plan v2 run
  evaluation/            reports, comparisons, the sealed test
  analysis/              dark candidates, SLC pilot
tests/                   unit tests (no data needed)
```

## Running it

**Requirements:** Linux, conda, and a GPU for the networks (developed on a 6 GB laptop GPU). The images are large: the raw Sentinel-1 files used here take about 160 GB. Data and trained weights are not included in the repository.

```bash
git clone https://github.com/GFrittoli/no-ship-sherlock.git
cd no-ship-sherlock
conda env create -f environment.yml
conda activate no-ship-sherlock
pip install -e . --no-deps
pytest
```

`environment.lock.yml` records the exact versions of the development machine, including some packages the project does not need.

**1. Get the data.** Image downloads need a free [Copernicus Data Space](https://dataspace.copernicus.eu) account: copy `.env.example` to `.env` and fill it in. AIS needs no account.

```bash
python scripts/data/search_s1.py 2025-11-01 2026-11-23 --min-coverage 0.9   # writes data/processed/s1_catalog.csv
scripts/data/download_batch.sh data/processed/s1_catalog.csv 50             # images and AIS; stops below 50 GB free
```

**2. Detect and label.**

```bash
for z in data/raw/s1/*.SAFE.zip; do python scripts/processing/overlay_ais.py "$z"; done   # crop, AIS at image time
python scripts/processing/build_sea_mask.py
python scripts/processing/process_scenes.py      # detect, match, remove fixed objects
python scripts/processing/calibrate_scenes.py    # calibrated VV and VH
```

**3. Train and validate.** This runs all of plan v2 stage 1: chips, pretraining, tuning, 5-seed training and the validation report.

```bash
bash scripts/training/run_plan_v2.sh
```

Each training run writes its scores, predictions, figures and a manifest (git commit, data hashes, versions) to `outputs/runs/<tag>/`. Files there named `test_*` hold **validation** results; the name predates the
protocol.

**4. Second strait and sealed test.** `scripts/processing/process_holdout.sh great_belt` prepares the Great Belt without scoring it. `scripts/evaluation/evaluate_test.py` scores the sealed sets once the models are final.

Every Python script starts with a description of its inputs, outputs and an example.

## Data sources

- **Sentinel-1**: contains modified Copernicus Sentinel data (2025–2026), from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu).
- **AIS**: historical data from the [Danish Maritime Authority](https://www.dma.dk/safety-at-sea/navigational-information/ais-data). No AIS records or vessel identities are published here.

## Licence

The code is released under the [MIT licence](LICENSE). The satellite and AIS data keep their providers' own terms.
