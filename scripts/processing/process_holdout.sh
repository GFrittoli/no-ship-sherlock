#!/bin/bash
# Process a hold-out strait (default great_belt): crop, AIS at image time, sea mask,
# detection + AIS pairing, calibrated sigma0. LABELS ONLY: nothing is scored here
# (docs/evaluation-protocol.md). Images covering < 60% of the area are excluded, and
# their crops deleted (disk), before any detection.
set -euo pipefail
cd "$(dirname "$0")/../.."
AREA="${1:-great_belt}"
ROOT=data/processed/$AREA
mkdir -p $ROOT
AIS=$(python -c "from no_ship_sherlock.areas import get_area; print(get_area('$AREA').ais_dir)")
echo "== 1. Crops and AIS positions; coverage check =="
for z in data/raw/s1/*.SAFE.zip; do
  scene=$(basename "$z" .SAFE.zip)
  day="${scene:17:4}-${scene:21:2}-${scene:23:2}"
  [ -f "$AIS/aisdk-$day.parquet" ] || continue
  grep -qx "$scene" $ROOT/excluded_scenes.txt 2>/dev/null && continue
  [ -f "$ROOT/labels/$scene.csv" ] || python scripts/processing/overlay_ais.py "$z" --area "$AREA" > /dev/null
  cov=$(python -c "import rasterio,numpy as np; print(np.isfinite(rasterio.open('$ROOT/s1/${scene}_vv_db.tif').read(1)).mean())")
  if python -c "import sys; sys.exit(0 if $cov < 0.6 else 1)"; then
    echo "$scene" >> $ROOT/excluded_scenes.txt
    rm -f "$ROOT/s1/${scene}_vv_db.tif"
    echo "  excluded $scene (coverage $cov)"
  else
    echo "  kept $scene (coverage $cov)"
  fi
done
echo "== 2. Sea mask from the non-sealed images of this area =="
python scripts/processing/build_sea_mask.py --area "$AREA"
echo "== 3. Detection and AIS pairing (labels only) =="
python scripts/processing/process_scenes.py --area "$AREA"
echo "== 4. Calibrated sigma0 =="
python scripts/processing/calibrate_scenes.py --area "$AREA"
echo "HOLDOUT DONE $(date +%T)"
