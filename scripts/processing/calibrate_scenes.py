#!/usr/bin/env python
"""Write calibrated sigma0 (dB) crops, VV and VH, for every processed scene.

For each data/processed/s1/<scene>_vv_db.tif (the crop used for detection) it
reads data/raw/s1/<scene>.SAFE.zip again and writes
    data/processed/s1/<scene>_vv_s0.tif   10*log10(sigma0_VV)
    data/processed/s1/<scene>_vh_s0.tif   10*log10(sigma0_VH)
on exactly the same 10 m UTM grid, so a detection's (row, col) points at the
same spot in all three files. Scenes already done are skipped.

Example:
    python scripts/processing/calibrate_scenes.py
"""

import argparse
import sys
import time
from pathlib import Path

from no_ship_sherlock.areas import get_area
from no_ship_sherlock.s1_crop import crop_to_aoi

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pols", nargs="+", default=["vv", "vh"])
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    args = parser.parse_args()

    area = get_area(args.area)
    aoi, s1 = area.aoi, area.s1
    scenes = sorted(p.name.removesuffix("_vv_db.tif") for p in s1.glob("*_vv_db.tif"))
    print(f"{len(scenes)} scenes")
    for i, scene in enumerate(scenes, 1):
        safe_zip = PROJECT_ROOT / f"data/raw/s1/{scene}.SAFE.zip"
        for pol in args.pols:
            out = s1 / f"{scene}_{pol}_s0.tif"
            if out.exists():
                continue
            t = time.time()
            crop_to_aoi(safe_zip, aoi, out, pol=pol, calibrate=True)
            print(f"[{i}/{len(scenes)}] {scene[:33]} {pol.upper()}  {time.time() - t:.0f} s",
                  flush=True)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
