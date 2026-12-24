#!/usr/bin/env python
"""Crop a Sentinel-1 scene to the AOI and draw the AIS ships on top.

Example:
    python scripts/processing/overlay_ais.py data/raw/s1/S1C_..._A7AB.SAFE.zip
Writes data/processed/s1/<scene>_vv_db.tif, data/processed/labels/<scene>.csv
and outputs/<scene>_overlay.png.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402

from no_ship_sherlock.ais_match import positions_at  # noqa: E402
from no_ship_sherlock.areas import get_area  # noqa: E402
from no_ship_sherlock.s1_crop import UTM33N, crop_to_aoi  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TYPE_COLORS = {"Cargo": "tab:orange", "Tanker": "tab:red", "Passenger": "tab:cyan",
               "Fishing": "tab:green", "Pleasure": "tab:pink", "Sailing": "tab:pink"}


def scene_mid_time(name: str) -> pd.Timestamp:
    """Middle of the acquisition, from the start/stop times in the product name."""
    start, stop = re.findall(r"_(\d{8}T\d{6})", name)[:2]
    t0, t1 = (pd.Timestamp(s, tz="UTC") for s in (start, stop))
    return t0 + (t1 - t0) / 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("safe_zip")
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    area = get_area(args.area)
    aoi = area.aoi
    scene = Path(args.safe_zip).name.removesuffix(".SAFE.zip")
    when = scene_mid_time(scene)

    tif = crop_to_aoi(args.safe_zip, aoi, area.s1 / f"{scene}_vv_db.tif")

    ais_file = area.ais_dir / f"aisdk-{when:%Y-%m-%d}.parquet"
    ships = positions_at(pd.read_parquet(ais_file), when)
    to_utm = Transformer.from_crs("EPSG:4326", UTM33N, always_xy=True)
    ships["x"], ships["y"] = to_utm.transform(ships["lon"].values, ships["lat"].values)
    labels = area.labels / f"{scene}.csv"
    labels.parent.mkdir(parents=True, exist_ok=True)
    ships.to_csv(labels, index=False)
    print(f"{len(ships)} ships at {when:%Y-%m-%d %H:%M:%S} UTC")
    print(ships["ship_type"].value_counts().to_string())

    with rasterio.open(tif) as src:
        img = src.read(1)
        b = src.bounds
    lo, hi = np.nanpercentile(img, [2, 99.5])
    fig, ax = plt.subplots(figsize=(12, 13))
    km = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    im = ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=km)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                 label="VV amplitude, 20·log10(DN) (dB, uncalibrated); bright = strong echo (ships, land)")
    # One legend entry per colour: the types without their own colour share one entry.
    group = ships["ship_type"].where(ships["ship_type"].isin(TYPE_COLORS), "other types")
    for name, g in ships.groupby(group):
        ax.scatter(g["x"] / 1e3, g["y"] / 1e3, s=60, facecolors="none", linewidths=1.2,
                   edgecolors=TYPE_COLORS.get(name, "yellow"), label=f"{name} ({len(g)})")
    ax.legend(loc="upper right", fontsize=9,
              title=f"AIS ship type (count); {len(ships)} ships", title_fontsize=9)
    ax.set_title(f"Sentinel-1 VV {when:%Y-%m-%d %H:%M} UTC, Øresund, with AIS positions "
                 "interpolated to image time")
    ax.set_xlabel("UTM 33N easting (km)")
    ax.set_ylabel("UTM 33N northing (km)")
    out_png = PROJECT_ROOT / f"outputs/{scene}{area.suffix}_overlay.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print("Saved", out_png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
