#!/usr/bin/env python
"""Cut UNLABELLED chips for self-supervised pretraining (scripts/pretrain_ssl.py).

From every image whose date is neither a test date nor a calibration date, it
cuts an 80 x 80 pixel window (VV and VH sigma0, absolute normalisation, the same
as chips_s0_vvvh_abs.npz) around:
  * every moving detection, with or without AIS (labels are NOT kept);
  * at most --static-per-image fixed objects (turbines repeat in every image);
  * --sea-per-image random open-sea spots (sea texture, weather).
80 px leaves room for the random 64 px crops of the SimCLR views.
Writes data/processed/chips/unlabelled.npz (X, date, kind).

Example:
    python scripts/make_unlabelled_chips.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from straitwatch.chips import cut_chip, normalise_absolute, scene_date
from straitwatch.splits import is_sealed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from conformal_dates import CAL  # noqa: E402
from train import DEFAULT_TEST  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--static-per-image", type=int, default=10)
    parser.add_argument("--sea-per-image", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="unlabelled.npz")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    dets = pd.read_csv(PROJECT_ROOT / "data/processed/detections_all.csv")
    dets["date"] = dets["scene"].map(scene_date)
    dets = dets[~dets["date"].isin(DEFAULT_TEST + CAL) & ~is_sealed(dets["date"])]
    with rasterio.open(PROJECT_ROOT / "data/processed/s1/sea_mask.tif") as src:
        sea = src.read(1) > 0
    sea_rc = np.argwhere(sea)
    X, dates, kinds = [], [], []
    for scene, D in dets.groupby("scene"):
        imgs = []
        for pol in ("vv", "vh"):
            with rasterio.open(PROJECT_ROOT / f"data/processed/s1/{scene}_{pol}_s0.tif") as src:
                imgs.append(src.read(1))
        static = D[D["static"].astype(bool)]
        picks = [(r, c, "moving") for r, c in D.loc[~D["static"].astype(bool), ["row", "col"]].to_numpy()]
        if len(static):
            s = static.sample(min(args.static_per_image, len(static)), random_state=args.seed)
            picks += [(r, c, "static") for r, c in s[["row", "col"]].to_numpy()]
        for r, c in sea_rc[rng.choice(len(sea_rc), args.sea_per_image, replace=False)]:
            picks.append((r, c, "sea"))
        for r, c, kind in picks:
            cut = [cut_chip(img, r, c, args.size) for img in imgs]
            if any(x is None for x in cut):
                continue
            X.append(np.stack([normalise_absolute(x, p) for x, p in zip(cut, ("vv", "vh"))]))
            dates.append(scene_date(scene))
            kinds.append(kind)
        print(f"  {scene[:33]}  {len(picks)} spots", flush=True)
    X = np.stack(X).astype(np.float32)
    out = PROJECT_ROOT / "data/processed/chips" / args.out
    np.savez_compressed(out, X=X, date=np.array(dates), kind=np.array(kinds))
    k = pd.Series(kinds).value_counts().to_dict()
    print(f"Saved {out}: {len(X)} chips from {len(set(dates))} dates {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
