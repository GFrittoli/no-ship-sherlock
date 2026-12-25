#!/usr/bin/env python
"""Run the whole per-image pipeline on every downloaded scene, then flag fixed objects.

For each data/raw/s1/*.SAFE.zip whose AIS day is already filtered:
  1. scripts/processing/overlay_ais.py  -> crop + AIS positions at image time (skipped if done)
  2. scripts/processing/detect_ships.py -> detections paired with AIS
   (--matcher doppler, the default, pairs with the Doppler-aware matcher;
    --matcher radius gives the old nearest-within-1-km rule)
Then pools all detections and marks spots seen in >= --min-scenes images as
static (wind turbines, bridge pillars). Writes data/processed/detections_all.csv.

Example:
    python scripts/processing/process_scenes.py
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from no_ship_sherlock.areas import get_area
from no_ship_sherlock.chips import scene_date
from no_ship_sherlock.splits import is_sealed
from no_ship_sherlock.static_clutter import flag_static

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run(script: str, *args: str) -> None:
    """Run another script of this project with the same Python, stop on failure."""
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/processing" / script), *args], check=True)


def coverage(tif: Path) -> float:
    """Share of the cropped image with data (an image may cover only part of a hold-out area)."""
    import numpy as np
    import rasterio
    with rasterio.open(tif) as src:
        return float(np.isfinite(src.read(1)).mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-scenes", type=int, default=3)
    parser.add_argument("--radius", type=float, default=60.0)
    parser.add_argument("--matcher", choices=["doppler", "radius"], default="doppler",
                        help="AIS pairing passed to detect_ships.py: Doppler-aware (default) "
                             "or the old nearest-within-1-km rule")
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    parser.add_argument("--variant", default="",
                        help="ablations: detections<variant>/ and detections_all<variant>.csv "
                             "(the main files are left alone)")
    parser.add_argument("--min-coverage", type=float, default=0.0,
                        help="hold-out areas: skip images covering less than this share of the area")
    args = parser.parse_args()

    area = get_area(args.area)
    ais_dir = area.ais_dir
    # Images judged unusable for this area (e.g. too little coverage, scripts/processing/process_holdout.sh).
    excl_file = area.root / "excluded_scenes.txt"
    excluded = set(excl_file.read_text().split()) if excl_file.exists() else set()
    frames = []
    for safe_zip in sorted((PROJECT_ROOT / "data/raw/s1").glob("*.SAFE.zip")):
        scene = safe_zip.name.removesuffix(".SAFE.zip")
        day = f"{scene[17:21]}-{scene[21:23]}-{scene[23:25]}"   # from ..._YYYYMMDDT...
        if not (ais_dir / f"aisdk-{day}.parquet").exists():
            print(f"skip {scene}: AIS for {day} not downloaded yet")
            continue
        if scene in excluded:
            print(f"skip {scene}: listed in {excl_file.name}")
            continue
        print(f"\n=== {scene} ===")
        if not (area.labels / f"{scene}.csv").exists():
            run("overlay_ais.py", str(safe_zip), "--area", area.name)
        if args.min_coverage > 0 and coverage(area.s1 / f"{scene}_vv_db.tif") < args.min_coverage:
            print(f"skip {scene}: covers less than {args.min_coverage:.0%} of {area.name}")
            continue
        if args.variant:
            run("detect_ships.py", scene, "--matcher", args.matcher, "--area", area.name,
                "--variant", args.variant)
        else:
            run("detect_ships.py", scene, "--matcher", args.matcher, "--area", area.name)
        d = pd.read_csv(area.detections.with_name(area.detections.name + args.variant) / f"{scene}.csv")
        d.insert(0, "scene", scene)
        frames.append(d)

    if not frames:
        print("No scenes ready.")
        return 1
    dets = pd.concat(frames, ignore_index=True)
    # Sealed test images (configs/splits.toml) may not vote on which spots are fixed.
    voters = ~is_sealed(dets["scene"].map(scene_date))
    dets["static"] = flag_static(dets, radius=args.radius, min_scenes=args.min_scenes,
                                 reference=voters)
    out = area.detections_all.with_name(area.detections_all.stem + args.variant + ".csv")
    dets.to_csv(out, index=False)

    matched = dets["mmsi"].notna()
    print(f"\n{len(frames)} scenes, {len(dets)} detections")
    print(f"  static (seen in >= {args.min_scenes} scenes): {dets['static'].sum()}")
    print(f"  paired with AIS (training examples): {matched.sum()}")
    print(f"  moving, no AIS: {(~dets['static'] & ~matched).sum()}")
    print(f"  static but paired with AIS (check these): {(dets['static'] & matched).sum()}")
    print("\nTraining examples by ship type:")
    print(dets.loc[matched, "ship_type"].value_counts().to_string())
    print("Saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
