#!/usr/bin/env python
"""Cut a 64x64 chip around every AIS-paired, non-static detection.

Reads data/processed/detections_all.csv (from scripts/processing/process_scenes.py) and the
cropped images in data/processed/s1/:
    --source db   <scene>_vv_db.tif   raw amplitude in dB (the original input)
    --source s0   <scene>_<pol>_s0.tif calibrated sigma0 in dB (scripts/processing/calibrate_scenes.py)
Writes data/processed/chips/<--out> with:
    X      (N, C, 64, 64) float32  normalised chips, one layer per polarisation
    pols   the polarisation of each layer, e.g. ['vv', 'vh']
    meas   (N, 2) float   length and width (m) measured on the VV chip (measure_blob)
    cls    (N,)  int            0 Cargo, 1 Tanker, 2 Passenger, 3 Other
    length (N,)  float          AIS length in metres
    date, scene, mmsi, ship_type, length_px
and outputs/chips_examples.png (a few chips per class).

Examples:
    python scripts/dataset/make_chips.py                                   # original chips.npz
    python scripts/dataset/make_chips.py --source s0 --out chips_s0.npz    # step 1
    python scripts/dataset/make_chips.py --source s0 --pols vv vh --out chips_s0_vvvh.npz  # step 2
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

from no_ship_sherlock.areas import get_area  # noqa: E402
from no_ship_sherlock.splits import is_sealed  # noqa: E402
from no_ship_sherlock.chips import (CLASSES, cut_chip, measure_blob, normalise,  # noqa: E402
                               normalise_absolute, training_rows)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=64, help="chip side in pixels (10 m each)")
    parser.add_argument("--source", choices=["db", "s0"], default="db")
    parser.add_argument("--pols", nargs="+", default=["vv"], help="layers, e.g. vv vh")
    parser.add_argument("--norm", choices=["median", "absolute"], default="median",
                        help="median: subtract each chip's median (relative brightness); "
                             "absolute: subtract a fixed sea level per polarisation (s0 only)")
    parser.add_argument("--out", default="chips.npz")
    parser.add_argument("--sealed", action="store_true",
                        help="cut ONLY the sealed test dates (for scripts/evaluation/evaluate_test.py); "
                             "without it they are always left out")
    parser.add_argument("--detections", default=None,
                        help="ablations: another detections_all CSV (e.g. radius matcher)")
    parser.add_argument("--keep-static", action="store_true",
                        help="ablation: also keep detections flagged as fixed objects")
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    args = parser.parse_args()
    if args.source == "db" and args.pols != ["vv"]:
        parser.error("--source db only has VV")
    if args.norm == "absolute" and args.source != "s0":
        parser.error("--norm absolute needs calibrated chips (--source s0)")

    area = get_area(args.area)
    dets = pd.read_csv(args.detections or area.detections_all)
    if args.keep_static:
        dets["static"] = False
    rows = training_rows(dets)
    # Sealed test dates (configs/splits.toml) never go into a chips file used for training.
    sealed = is_sealed(rows["date"])
    rows = rows[sealed] if args.sealed else rows[~sealed]
    print(f"{len(rows)} AIS-paired, non-static detections")

    chips, meas, kept = [], [], []
    for scene, group in rows.groupby("scene"):
        layers = []
        for pol in args.pols:
            name = f"{scene}_vv_db.tif" if args.source == "db" else f"{scene}_{pol}_s0.tif"
            with rasterio.open(area.s1 / name) as src:
                layers.append(src.read(1))
        for i, r in group.iterrows():
            cut = [cut_chip(img, r["row"], r["col"], args.size) for img in layers]
            if any(c is None for c in cut):
                continue
            meas.append(measure_blob(cut[0]))   # always on the first layer (VV)
            if args.norm == "median":
                cut = [normalise(c) for c in cut]
            else:
                cut = [normalise_absolute(c, pol) for c, pol in zip(cut, args.pols)]
            chips.append(np.stack(cut))
            kept.append(i)
        print(f"  {scene[:33]}  {len(group)} ships")
    rows = rows.loc[kept]
    print(f"{len(rows)} chips kept ({len(dets) - len(rows)} detections not used)")

    out = area.chips
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / args.out, X=np.stack(chips), pols=np.array(args.pols),
        meas=np.array(meas, dtype=float), cls=rows["cls"].to_numpy(),
        length=rows["length"].to_numpy(float), date=rows["date"].to_numpy(str),
        scene=rows["scene"].to_numpy(str), mmsi=rows["mmsi"].to_numpy("int64"),
        ship_type=rows["ship_type"].to_numpy(str), length_px=rows["length_px"].to_numpy(float),
    )
    print(f"Saved {out / args.out}")
    for c, name in enumerate(CLASSES):
        print(f"  {name:10s} {(rows['cls'] == c).sum()}")

    # A picture: 6 example chips per class, with the AIS length.
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(10, 7.6))
    X = np.stack(chips)[:, 0]   # first layer (VV)
    for c, name in enumerate(CLASSES):
        idx = np.flatnonzero(rows["cls"].to_numpy() == c)[:6]
        for j, ax in enumerate(axes[c]):
            ax.axis("off")
            if j < len(idx):
                im = ax.imshow(X[idx[j]], cmap="gray", vmin=-0.5, vmax=2.0)
                ax.set_title(f"{rows['length'].iloc[idx[j]]:.0f} m", fontsize=8)
        axes[c][0].text(-0.3, 0.5, name, transform=axes[c][0].transAxes,
                        ha="right", va="center", fontsize=10)
    fig.suptitle(f"Training chips ({args.out}): 64×64 pixels = 640 m × 640 m, north up, centred on the detection\n"
                 "6 examples per class; title = ship length from AIS")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02,
                 label={"db": "VV layer: (20·log10 DN − chip median) / 10 dB",
                        "s0": "VV layer: (σ0 dB − chip median) / 10 dB"}[args.source]
                 if args.norm == "median" else "VV layer: (σ0 dB − (−15 dB)) / 10 dB")
    png = f"outputs/chips_examples_{Path(args.out).stem}{area.suffix}.png"
    fig.savefig(PROJECT_ROOT / png, dpi=110, bbox_inches="tight")
    print("Saved", png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
