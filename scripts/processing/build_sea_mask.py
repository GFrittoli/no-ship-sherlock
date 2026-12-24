#!/usr/bin/env python
"""Build one shared land/sea mask from the median of all cropped scenes.

Reads data/processed/s1/*_vv_db.tif (all on the same UTM grid), takes the
pixel-wise median over dates, runs the usual sea_mask() on that composite and
writes data/processed/s1/sea_mask.tif (1 = open sea, 0 = land/coast/no data).
scripts/processing/detect_ships.py uses this file automatically when it exists.

Example:
    python scripts/processing/build_sea_mask.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

from no_ship_sherlock.areas import get_area
from no_ship_sherlock.chips import scene_date
from no_ship_sherlock.splits import is_sealed
from no_ship_sherlock.detect import median_composite, sea_mask

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    s1_dir = get_area(parser.parse_args().area).s1
    # Sealed test images (configs/splits.toml) are left out of the composite.
    paths = sorted(p for p in s1_dir.glob("*_vv_db.tif")
                   if not is_sealed([scene_date(p.name.removesuffix("_vv_db.tif"))])[0])
    print(f"Median of {len(paths)} scenes...")
    comp = median_composite(paths)
    sea = sea_mask(comp)
    print(f"Open sea: {100 * sea.mean():.0f}% of the image")
    with rasterio.open(paths[0]) as ref:
        profile = ref.profile
    profile.update(dtype="uint8", nodata=None, count=1)
    for name, arr in (("sea_mask.tif", sea.astype("uint8")),
                      ("median_composite_db.tif", comp)):
        prof = dict(profile, dtype=str(arr.dtype))
        if arr.dtype == np.float32:
            prof["nodata"] = np.nan
        with rasterio.open(s1_dir / name, "w", **prof) as dst:
            dst.write(arr, 1)
        print("Wrote", s1_dir / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
