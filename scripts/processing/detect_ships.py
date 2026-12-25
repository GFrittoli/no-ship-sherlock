#!/usr/bin/env python
"""Detect ships in a cropped Sentinel-1 scene and pair them with AIS.

Needs the outputs of scripts/processing/overlay_ais.py for the same scene:
    data/processed/s1/<scene>_vv_db.tif and data/processed/labels/<scene>.csv
Example:
    python scripts/processing/detect_ships.py S1C_IW_GRDH_1SDV_20261120T052338_..._A7AB
Writes data/processed/detections/<scene>.csv and outputs/<scene>_detections.png

Pairing with AIS (--matcher):
    doppler (default)  Doppler-aware matcher (src/no_ship_sherlock/doppler_match.py): each
                       AIS position is moved by its predicted along-track shift
                       and pairs are gated by a Mahalanobis distance. Also reads
                       the SAFE zip's annotation (geometry), the day's AIS file
                       and configs/doppler_match.toml.
    radius             the old rule: nearest AIS ship within --max-dist metres.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

from no_ship_sherlock.detect import (  # noqa: E402
    cfar, db_to_linear, group_detections, match_ais, sea_mask, unmatched_ais,
)
from no_ship_sherlock.areas import get_area  # noqa: E402
from no_ship_sherlock.doppler_match import MatchParams, match_ais_doppler, ship_states  # noqa: E402
from no_ship_sherlock.s1_geometry import SceneGeometry  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("detect_ships")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene")
    parser.add_argument("--k", type=float, default=12.0, help="CFAR threshold in std devs")
    parser.add_argument("--matcher", choices=["doppler", "radius"], default="doppler",
                        help="how to pair detections with AIS (default: doppler)")
    parser.add_argument("--max-dist", type=float, default=1000.0,
                        help="AIS match radius (m), --matcher radius only")
    parser.add_argument("--variant", default="",
                        help="ablations: write to detections<variant>/ and skip the PNG, so the main "
                             "detections are never overwritten")
    parser.add_argument("--area", default="oresund",
                        help="strait: oresund (training) or a hold-out area from configs/dma_ais.toml")
    args = parser.parse_args()
    area = get_area(args.area)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    tif = area.s1 / f"{args.scene}_vv_db.tif"
    with rasterio.open(tif) as src:
        db = src.read(1).astype("float64")
        transform, bounds = src.transform, src.bounds

    t = time.time()
    shared = area.s1 / "sea_mask.tif"
    if shared.exists():
        # One mask for all dates (scripts/processing/build_sea_mask.py), limited to
        # pixels this scene actually covers.
        with rasterio.open(shared) as m:
            sea = (m.read(1) == 1) & np.isfinite(db)
        source = "shared multi-date mask"
    else:
        sea = sea_mask(db)
        source = "this image only"
    log.info("1. Sea mask (%s): %.0f%% of the image is open sea (%.0fs)",
             source, 100 * sea.mean(), time.time() - t)

    t = time.time()
    hits = cfar(db_to_linear(np.nan_to_num(db, nan=0.0)), sea, k=args.k)
    log.info("2. CFAR: %d bright pixels flagged (%.0fs)", hits.sum(), time.time() - t)

    dets = group_detections(hits, db, transform)
    log.info("3. Grouping: %d objects of 6+ pixels", len(dets))

    ships = pd.read_csv(area.labels / f"{args.scene}.csv")
    # Only AIS ships on open sea could have been detected: look up the mask.
    rows, cols = rasterio.transform.rowcol(transform, ships["x"], ships["y"])
    inside = (np.array(rows) >= 0) & (np.array(rows) < db.shape[0]) & \
             (np.array(cols) >= 0) & (np.array(cols) < db.shape[1])
    ships["on_open_sea"] = False
    ships.loc[inside, "on_open_sea"] = sea[np.array(rows)[inside], np.array(cols)[inside]]
    sea_ships = ships[ships["on_open_sea"]]

    if args.matcher == "doppler":
        params = MatchParams.from_toml(PROJECT_ROOT / "configs/doppler_match.toml")
        geom = SceneGeometry(PROJECT_ROOT / f"data/raw/s1/{args.scene}.SAFE.zip")
        ais_dir = area.ais_dir
        ais = pd.read_parquet(ais_dir / f"aisdk-{geom.mid_time:%Y-%m-%d}.parquet",
                              columns=["timestamp", "mmsi", "lat", "lon", "sog", "cog"])
        near = (ais["timestamp"] - geom.mid_time).abs() <= pd.Timedelta(minutes=6)
        states = ship_states(sea_ships, ais[near], geom)
        matched = match_ais_doppler(dets, states, params)
        rule = f"Doppler-aware, gate {params.gate_prob:.1%}"
    else:
        matched = match_ais(dets, sea_ships, max_dist=args.max_dist)
        rule = f"nearest within {args.max_dist:.0f} m"
    missed = unmatched_ais(matched, sea_ships)
    n_match = matched["mmsi"].notna().sum()
    log.info("4. AIS pairing (%s): %d detections matched, %d detections without AIS, "
             "%d of %d open-sea AIS ships not detected",
             rule, n_match, len(matched) - n_match, len(missed), len(sea_ships))

    out_csv = area.detections.with_name(area.detections.name + args.variant) / f"{args.scene}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    matched.to_csv(out_csv, index=False)

    print("\nMatched detections by AIS type:")
    print(matched["ship_type"].value_counts().to_string())
    print("\nMissed open-sea AIS ships by type (length median):")
    print(missed.groupby("ship_type")["length"].agg(["count", "median"]).to_string())
    print(f"\nMedian AIS-to-detection distance: {matched['match_dist'].median():.0f} m")

    step = 4  # plot at 40 m pixels to keep the figure light
    lo, hi = np.nanpercentile(db[::step, ::step], [2, 99.5])
    fig, ax = plt.subplots(figsize=(12, 13))
    ext = (bounds.left / 1e3, bounds.right / 1e3, bounds.bottom / 1e3, bounds.top / 1e3)
    im = ax.imshow(db[::step, ::step], cmap="gray", vmin=lo, vmax=hi, extent=ext)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="VV amplitude, 20·log10(DN) (dB, uncalibrated)")
    ax.imshow(np.where(sea[::step, ::step], np.nan, 1.0), cmap="Blues", alpha=0.25,
              extent=ext, vmin=0, vmax=2)
    m = matched["mmsi"].notna()
    ax.scatter(matched.loc[m, "x"] / 1e3, matched.loc[m, "y"] / 1e3, s=70, facecolors="none",
               edgecolors="lime", linewidths=1.3, label=f"detected + AIS ({m.sum()})")
    ax.scatter(matched.loc[~m, "x"] / 1e3, matched.loc[~m, "y"] / 1e3, s=70, facecolors="none",
               edgecolors="red", linewidths=1.3, label=f"detected, no AIS ({(~m).sum()})")
    ax.scatter(missed["x"] / 1e3, missed["y"] / 1e3, s=50, marker="x", color="yellow",
               linewidths=1.3, label=f"AIS, not detected ({len(missed)})")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="tab:blue", alpha=0.25,
                               label="masked land / coast (not searched)"))
    ax.legend(loc="upper right")
    ax.set_xlabel("UTM 33N easting (km)")
    ax.set_ylabel("UTM 33N northing (km)")
    ax.set_title(f"Ship detection (CFAR k={args.k}) vs AIS, {args.scene[17:32]} UTC")
    if args.variant:
        return 0
    out_png = PROJECT_ROOT / f"outputs/{args.scene}{area.suffix}_detections.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    print("Saved", out_png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
