#!/usr/bin/env python
"""How independent are the splits? Dates and vessels (MMSI) shared between them.

A date split guarantees new images, not new ships: a ferry crossing on 25 training
dates and 6 validation dates can be recognised rather than classified. This reports,
for a chips file: chips, dates and distinct vessels per split; the share of validation
chips whose vessel is also in training (per class); and how many chips each validation
vessel has. Writes outputs/runs/split_report_<chips stem>.json.

Example:
    python scripts/dataset/split_report.py --chips chips_s0_vvvh_abs.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.splits import CALIBRATION, VALIDATION, assert_not_sealed

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", default="chips_s0_vvvh_abs.npz")
    args = parser.parse_args()
    d = np.load(PROJECT_ROOT / "data/processed/chips" / args.chips)
    assert_not_sealed(d["date"], args.chips)
    val = np.isin(d["date"], VALIDATION)
    cal = np.isin(d["date"], CALIBRATION)
    train = ~val & ~cal
    rep = {"splits": {}}
    for name, m in (("train", train), ("calibration", cal), ("validation", val)):
        rep["splits"][name] = {"chips": int(m.sum()), "dates": len(set(d["date"][m])),
                               "vessels": len(set(d["mmsi"][m]))}
        print(f"{name:12s} {m.sum():5d} chips, {len(set(d['date'][m])):3d} dates, "
              f"{len(set(d['mmsi'][m])):4d} distinct vessels")
    seen = np.isin(d["mmsi"][val], d["mmsi"][train])
    rep["validation_seen_in_train"] = float(seen.mean())
    print(f"\n{seen.mean():.0%} of validation chips are vessels also in training "
          f"({len(set(d['mmsi'][val][seen]))} of {len(set(d['mmsi'][val]))} vessels)")
    rep["seen_by_class"] = {}
    for c, name in enumerate(CLASSES):
        m = d["cls"][val] == c
        rep["seen_by_class"][name] = float(seen[m].mean())
        print(f"  {name:10s} {seen[m].mean():.0%} of {m.sum()} validation chips")
    _, counts = np.unique(d["mmsi"][val], return_counts=True)
    rep["chips_per_validation_vessel"] = {int(k): int(v) for k, v in
                                          zip(*np.unique(counts, return_counts=True))}
    print("validation chips per vessel -> number of vessels:", rep["chips_per_validation_vessel"])
    out = PROJECT_ROOT / f"outputs/runs/split_report_{Path(args.chips).stem}.json"
    json.dump(rep, open(out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
