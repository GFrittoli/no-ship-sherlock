#!/bin/bash
# Experiment plan v2 (docs/experiment-plan-v2.md), stage 1: data, pretraining, tuning, final runs.
# Every score printed here is a VALIDATION score; sealed dates are refused by every script.
set -euo pipefail
cd "$(dirname "$0")/../.."
C=chips_s0_vvvh_abs_v2.npz
VAL=$(python -c "from no_ship_sherlock.splits import VALIDATION; print(' '.join(VALIDATION))")
CAL=$(python -c "from no_ship_sherlock.splits import CALIBRATION; print(' '.join(CALIBRATION))")

echo "== 1. Labelled chips (training months + calibration + validation; sealed left out) =="
[ -f data/processed/chips/$C ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm absolute --out $C
python scripts/dataset/split_report.py --chips $C

echo "== 2. Unlabelled pool (training dates only) and self-supervised pretraining =="
[ -f data/processed/chips/unlabelled_v2.npz ] || python scripts/dataset/make_unlabelled_chips.py --out unlabelled_v2.npz
[ -f models/ssl_resnet18_v2_backbone.pt ] || python scripts/training/pretrain_ssl.py --chips unlabelled_v2.npz \
    --epochs 300 --batch 256 --out models/ssl_resnet18_v2_backbone.pt

echo "== 3. Equal-budget tuning, grouped 3-fold CV over training dates =="
for f in logreg logreg5 knn forest boost cnn resnet_ssl; do python scripts/training/tune.py --family $f; done

best() { python -c "import json,sys; print(json.dumps(json.load(open(f'outputs/tuning/{sys.argv[1]}_best.json'))['best']['params']))" "$1"; }
targ() { python -c "import json,sys; p=json.loads(sys.argv[1]); print(f\"--lr {p['lr']} --epochs {p['epochs']} --batch {p['batch']} --length-weight {p['length_weight']}\")" "$1"; }

echo "== 4. Final runs: 5 seeds, deterministic, all seeds saved =="
if [ "${RESUME_NETS:-0}" != 1 ]; then
python scripts/training/baseline_ladder.py --chips $C --calib-dates $CAL --rungs ladder_length_rule --suffix _v2
for f in logreg logreg5 knn forest boost; do
  python scripts/training/baseline_ladder.py --chips $C --calib-dates $CAL --rungs ladder_$f --suffix _v2 --params "$(best $f)"
done
python scripts/training/train.py --chips $C --calib-dates $CAL --arch shipnet --tag cnn_v2 --deterministic $(targ "$(best cnn)")
fi
S=$(targ "$(best resnet_ssl)")
python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_ssl --ssl-weights models/ssl_resnet18_v2_backbone.pt \
    --tag resnet18_ssl_v2 --deterministic $S
python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_scratch --tag resnet18_scratch_v2 --deterministic $S
python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_imagenet --tag resnet18_imagenet_v2 --deterministic $S

echo "== 5. Validation report with the pre-declared comparisons =="
python scripts/evaluation/report_v2.py --name v2 --train-chips $C \
  --tags resnet18_ssl_v2 resnet18_scratch_v2 resnet18_imagenet_v2 cnn_v2 ladder_forest_v2 ladder_boost_v2 \
         ladder_logreg_v2 ladder_logreg5_v2 ladder_knn_v2 ladder_length_rule_v2 \
  --compare resnet18_scratch_v2:resnet18_ssl_v2 resnet18_imagenet_v2:resnet18_ssl_v2 \
            ladder_forest_v2:resnet18_ssl_v2 ladder_forest_v2:cnn_v2 ladder_length_rule_v2:ladder_forest_v2 \
            ladder_logreg5_v2:resnet18_ssl_v2
echo "PLAN V2 STAGE 1 DONE $(date +%T)"
