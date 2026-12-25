#!/bin/bash
# Plan v3 (experiment-plan-v2.md §11, 2026-12-25): more training data, same tuning and final runs as v2.
# Run after scripts/data/add_scenes.py has added the new images. Every score is a VALIDATION score.
set -euo pipefail
cd "$(dirname "$0")/../.."
CAT=data/processed/s1_catalog_v3_more.csv
C=chips_s0_vvvh_abs_v3.npz
CAL=$(python -c "from no_ship_sherlock.splits import CALIBRATION; print(' '.join(CALIBRATION))")

echo "== 0. Merge the new images' detections (old rows unchanged) =="
python - "$CAT" <<'P'
import sys, zipfile, pandas as pd
from pathlib import Path
cat = pd.read_csv(sys.argv[1]); raw = Path("data/raw/s1")
excl = Path("data/processed/excluded_scenes.txt")
excl = set(excl.read_text().split()) if excl.exists() else set()
done = 0
for n in cat["name"]:
    z = raw / f"{n.removesuffix('.SAFE')}.SAFE.zip"
    if z.exists() and not any("/measurement/" in m and m.endswith(".tiff") for m in zipfile.ZipFile(z).namelist()):
        done += 1
print(f"{done} of {len(cat)} new images processed and slimmed ({len(excl)} excluded for coverage)")
if done < len(cat):
    sys.exit("not all new images are processed: run scripts/data/add_scenes.py first")
P
grep -q "S1A_IW_GRDH_1SDV_2024" data/processed/detections_all.csv || \
  python scripts/data/add_scenes.py --catalog $CAT --merge

echo "== 1. Labelled chips v3 =="
[ -f data/processed/chips/$C ] || python scripts/dataset/make_chips.py --source s0 --pols vv vh --norm absolute --out $C
python scripts/dataset/split_report.py --chips $C

echo "== 2. Tuning (same families, spaces, budget; configs/search_v3.toml; v2 self-supervised backbone) =="
for f in logreg logreg5 knn forest boost cnn resnet_ssl; do python scripts/training/tune.py --family $f --config configs/search_v3.toml; done

best() { python -c "import json,sys; print(json.dumps(json.load(open(f'outputs/tuning_v3/{sys.argv[1]}_best.json'))['best']['params']))" "$1"; }
targ() { python -c "import json,sys; p=json.loads(sys.argv[1]); print(f\"--lr {p['lr']} --epochs {p['epochs']} --batch {p['batch']} --length-weight {p['length_weight']}\")" "$1"; }
done_() { [ -f "outputs/runs/$1/metrics.json" ] && echo "skip $1 (done)"; }

echo "== 3. Final runs: 5 seeds, deterministic =="
done_ ladder_length_rule_v3 || python scripts/training/baseline_ladder.py --chips $C --calib-dates $CAL --rungs ladder_length_rule --suffix _v3
for f in logreg logreg5 knn forest boost; do
  done_ ladder_${f}_v3 || python scripts/training/baseline_ladder.py --chips $C --calib-dates $CAL --rungs ladder_$f --suffix _v3 --params "$(best $f)"
done
done_ cnn_v3 || python scripts/training/train.py --chips $C --calib-dates $CAL --arch shipnet --tag cnn_v3 --deterministic $(targ "$(best cnn)")
S=$(targ "$(best resnet_ssl)")
done_ resnet18_ssl_v3 || python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_ssl \
    --ssl-weights models/ssl_resnet18_v2_backbone.pt --tag resnet18_ssl_v3 --deterministic $S
done_ resnet18_scratch_v3 || python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_scratch --tag resnet18_scratch_v3 --deterministic $S
done_ resnet18_imagenet_v3 || python scripts/training/train.py --chips $C --calib-dates $CAL --arch resnet18_imagenet --tag resnet18_imagenet_v3 --deterministic $S

echo "== 4. Validation report v3 (same 9 dates) with the pre-declared comparisons =="
python scripts/evaluation/report_v2.py --name v3 --train-chips $C \
  --tags resnet18_ssl_v3 resnet18_ssl_v2 resnet18_scratch_v3 resnet18_imagenet_v3 cnn_v3 ladder_forest_v3 ladder_boost_v3 \
         ladder_logreg_v3 ladder_logreg5_v3 ladder_knn_v3 ladder_length_rule_v3 \
  --compare resnet18_ssl_v2:resnet18_ssl_v3 resnet18_scratch_v3:resnet18_ssl_v3 resnet18_imagenet_v3:resnet18_ssl_v3 \
            ladder_forest_v3:resnet18_ssl_v3 ladder_forest_v3:cnn_v3 ladder_length_rule_v3:ladder_forest_v3 \
            ladder_logreg5_v3:resnet18_ssl_v3
echo "PLAN V3 DONE $(date +%T)"
