#!/usr/bin/env python
"""List Sentinel-1 IW GRDH scenes over the DMA AIS area of interest.

Example:
    python scripts/data/search_s1.py 2026-10-01 2026-11-23 --min-coverage 0.9
Saves the table to data/processed/s1_catalog.csv and prints it.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from no_ship_sherlock.dma_ais import load_config
from no_ship_sherlock.s1_catalog import search

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat, help="exclusive")
    parser.add_argument("--min-coverage", type=float, default=0.0,
                        help="keep scenes covering at least this fraction of the AOI")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "dma_ais.toml"))
    args = parser.parse_args()

    aoi = load_config(args.config)["aoi"]
    df = search(aoi, args.start, args.end)
    df = df[df["aoi_coverage"] >= args.min_coverage].reset_index(drop=True)

    out = PROJECT_ROOT / "data" / "processed" / "s1_catalog.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.drop(columns=["id", "online"]).to_string())
    print(f"\n{len(df)} scenes, {df['size_gb'].sum():.0f} GB total -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
