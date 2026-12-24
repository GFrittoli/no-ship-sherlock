#!/usr/bin/env python
"""Download Sentinel-1 scenes listed in data/processed/s1_catalog.csv.

Pick scenes by date (YYYY-MM-DD, matched against start_utc). Example:
    python scripts/data/download_s1.py 2026-11-20
Needs CDSE_USERNAME and CDSE_PASSWORD in .env.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from no_ship_sherlock.s1_download import credentials_from_env, download_product, get_token

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dates", nargs="+", help="scene dates, YYYY-MM-DD")
    parser.add_argument("--catalog", default=str(PROJECT_ROOT / "data/processed/s1_catalog.csv"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data/raw/s1"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    load_dotenv(PROJECT_ROOT / ".env")
    user, password = credentials_from_env()

    cat = pd.read_csv(args.catalog)
    picked = cat[cat["start_utc"].str[:10].isin(args.dates)]
    if picked.empty:
        print("No scenes in the catalog for", args.dates)
        return 1
    print(picked[["name", "start_utc", "size_gb", "aoi_coverage"]].to_string(index=False))

    for row in picked.itertuples():
        token = get_token(user, password)  # fresh token per scene: they expire fast
        download_product(row.id, row.name, token, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
