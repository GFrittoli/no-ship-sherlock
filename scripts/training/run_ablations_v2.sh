#!/bin/bash
# Experiment plan v2 §7: ablations and learning curve (VALIDATION only; sealed dates are refused).
# One change at a time from the final self-supervised ResNet (tuned settings from outputs/tuning/resnet_ssl_best.json).
# Resumable: a run whose outputs/runs/<tag>/metrics.json exists is skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
C=chips_s0_vvvh_abs_v2.npz
CAL=$(python -c "from no_ship_sherlock.splits import CALIBRATION; print(' '.join(CALIBRATION))")
S=$(python -c "import json; p=json.load(open('outputs/tuning/resnet_ssl_best.json'))['best']['params']; print(f\"--lr {p['lr']} --epochs {p['epochs']} --batch {p['batch']} --length-weight {p['length_weight']}\")")
F=$(python -c "import json; print(json.dumps(json.load(open('outputs/tuning/forest_best.json'))['best']['params']))")
SSL="--arch resnet18_ssl --ssl-weights models/ssl_resnet18_v2_backbone.pt"
done_() { [ -f "outputs/runs/$1/metrics.json" ] && echo "skip $1 (done)"; }
net() { local tag=$1; shift; done_ $tag || python scripts/training/train.py --calib-dates $CAL --tag $tag --deterministic $S "$@"; }

echo "== Model ablations, 5 seeds (without pretraining = resnet18_scratch_v2, already run) =="
[ -f data/processed/chips/chips_s0_vvvh_med_v2.npz ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm median --out chips_s0_vvvh_med_v2.npz
net abl_v2_median_norm --chips chips_s0_vvvh_med_v2.npz $SSL
net abl_v2_vv_only     --chips $C $SSL --channels 0
net abl_v2_no_augment  --chips $C $SSL --no-augment
net abl_v2_no_weights  --chips $C $SSL --no-class-weights
net abl_v2_no_length   --chips $C $SSL --no-length-head
net abl_v2_smooth01    --chips $C $SSL --label-smoothing 0.1

echo "== Pipeline ablations, 3 seeds =="
for z in 48 96; do
  [ -f data/processed/chips/chips_s0_vvvh_abs_v2_${z}px.npz ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm absolute --size $z --out chips_s0_vvvh_abs_v2_${z}px.npz
  net abl_v2_chip${z} --chips chips_s0_vvvh_abs_v2_${z}px.npz $SSL --seeds 0 1 2
done
[ -f data/processed/chips/chips_s0_vvvh_abs_v2_keepstatic.npz ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm absolute --keep-static --out chips_s0_vvvh_abs_v2_keepstatic.npz
net abl_v2_keep_static --chips chips_s0_vvvh_abs_v2_keepstatic.npz $SSL --seeds 0 1 2
[ -f data/processed/detections_all_radius.csv ] || python scripts/processing/process_scenes.py --matcher radius --variant _radius
[ -f data/processed/chips/chips_s0_vvvh_abs_v2_radius.npz ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm absolute --detections data/processed/detections_all_radius.csv --out chips_s0_vvvh_abs_v2_radius.npz
net abl_v2_radius_matcher --chips chips_s0_vvvh_abs_v2_radius.npz $SSL --seeds 0 1 2

echo "== Learning curve: 25%, 50% of training dates x 3 date subsets (100% = the final runs) =="
for frac in 0.25 0.5; do for ds in 0 1 2; do
  net lc_v2_ssl_${frac}_d${ds} --chips $C $SSL --train-dates-frac $frac --dates-seed $ds --seeds 0 1 2
  t=ladder_forest_lc_v2_${frac}_d${ds}
  done_ $t || python scripts/training/baseline_ladder.py --chips $C --calib-dates $CAL --rungs ladder_forest --suffix _lc_v2_${frac}_d${ds} \
      --params "$F" --train-dates-frac $frac --dates-seed $ds --seeds 0 1 2
done; done
echo "ABLATIONS V2 DONE $(date +%T)"
