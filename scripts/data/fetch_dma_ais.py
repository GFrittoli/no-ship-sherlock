#!/usr/bin/env python
"""Download Danish (DMA) AIS for one or more days and filter it to the AOI.

Examples:
    python scripts/data/fetch_dma_ais.py 2026-11-22
    python scripts/data/fetch_dma_ais.py 2026-11-20 --end 2026-11-22 --delete-zip
"""

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

from no_ship_sherlock.dma_ais import download_day, filter_day, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="last day (inclusive)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "dma_ais.toml"))
    parser.add_argument("--holdout-only", action="store_true",
                        help="days whose training-area file exists but a hold-out area's is "
                             "missing: download again and filter only the hold-out areas")
    parser.add_argument("--delete-zip", action="store_true",
                        help="delete each raw zip after filtering to save disk space")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    raw_dir = PROJECT_ROOT / cfg["output"]["raw_dir"]
    processed_dir = PROJECT_ROOT / cfg["output"]["processed_dir"]

    day, end = args.start, args.end or args.start
    while day <= end:
        fname = f"aisdk-{day:%Y-%m-%d}.parquet"
        holdouts = {k: h for k, h in cfg.get("holdout", {}).items()
                    if not (PROJECT_ROOT / h["processed_dir"] / fname).exists()}
        if (processed_dir / fname).exists() and not (args.holdout_only and holdouts):
            logging.info("Already filtered: %s", day)
            day += timedelta(days=1)
            continue
        zip_path = download_day(cfg["source"]["base_url"], day, raw_dir)
        if not (processed_dir / fname).exists():
            filter_day(zip_path, cfg["aoi"], processed_dir)
        for name, h in holdouts.items():
            # Same zip, another strait, saved separately (never used for training).
            aoi = {k: h[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max")}
            filter_day(zip_path, aoi, PROJECT_ROOT / h["processed_dir"])
            logging.info("Also filtered %s for hold-out area %s", day, name)
        if args.delete_zip:
            zip_path.unlink()
        day += timedelta(days=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
