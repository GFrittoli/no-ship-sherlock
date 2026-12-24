#!/usr/bin/env bash
# Download a batch of Sentinel-1 scenes and their DMA AIS days, never letting the
# disk drop below a safety margin.
#
#   scripts/data/download_batch.sh data/processed/s1_catalog_batch4.csv [MIN_FREE_GB] [AIS_STREAMS] [OUT_DIR]
#   (OUT_DIR default data/raw/s1; e.g. data/raw/s1_slc for SLC products, which must not mix
#   with the GRD images that scripts/processing/process_scenes.py reads)
#
# - Sentinel-1: one scene at a time (scripts/data/download_s1.py). Before each, the free
#   space must be at least MIN_FREE_GB (default 50) plus the scene's size, else stop.
# - AIS: the scenes' days split over AIS_STREAMS (default 2) parallel streams
#   (scripts/data/fetch_dma_ais.py --delete-zip: each ~570 MB zip is deleted after filtering,
#   so a stream never holds more than one). Each day also checks the margin first.
# - Memory: the AIS filter reads the CSV in chunks, so each stream stays below ~2 GB of RAM.
# Logs: logs/batch_s1.log and logs/batch_ais_<n>.log. Stops cleanly when the margin is hit.
set -uo pipefail
cd "$(dirname "$0")/../.."
CATALOG="$1"; MIN_FREE_GB="${2:-50}"; STREAMS="${3:-2}"; OUT_DIR="${4:-data/raw/s1}"
mkdir -p logs

free_gb() { df --output=avail -BG . | tail -1 | tr -dc '0-9'; }

ais_stream() {   # $1 = stream number, rest = days
  local n="$1"; shift
  for day in "$@"; do
    if (( $(free_gb) < MIN_FREE_GB + 2 )); then
      echo "$(date +%T) STOP: only $(free_gb) GB free (margin ${MIN_FREE_GB} GB)"; return 1
    fi
    python scripts/data/fetch_dma_ais.py "$day" --delete-zip || echo "$(date +%T) FAILED AIS $day"
  done
}

# AIS days (one per scene date), dealt round-robin to the streams.
mapfile -t DAYS < <(python -c "import pandas as pd,sys; print('\n'.join(sorted(set(pd.read_csv(sys.argv[1])['start_utc'].str[:10]))))" "$CATALOG")
for ((s = 0; s < STREAMS; s++)); do
  mine=()
  for ((i = s; i < ${#DAYS[@]}; i += STREAMS)); do mine+=("${DAYS[i]}"); done
  ais_stream "$s" "${mine[@]}" > "logs/batch_ais_${s}.log" 2>&1 &
done

# Sentinel-1 scenes, one at a time, skipping those already downloaded.
python -c "import pandas as pd,sys; c=pd.read_csv(sys.argv[1]); print('\n'.join(f'{r.name} {r.start_utc[:10]} {r.size_gb}' for r in c.itertuples()))" "$CATALOG" |
while read -r name day size; do
  if [[ -f "${OUT_DIR}/${name%.SAFE}.SAFE.zip" ]]; then continue; fi
  need=$(python -c "import math; print(math.ceil($size) + $MIN_FREE_GB)")
  if (( $(free_gb) < need )); then
    echo "$(date +%T) STOP: $(free_gb) GB free, need ${need} GB for $name"; break
  fi
  echo "$(date +%T) $name ($size GB), $(free_gb) GB free"
  python scripts/data/download_s1.py "$day" --catalog "$CATALOG" --out-dir "$OUT_DIR" || echo "$(date +%T) FAILED S1 $day"
done >> logs/batch_s1.log 2>&1

wait
echo "$(date +%T) batch finished, $(free_gb) GB free" | tee -a logs/batch_s1.log
