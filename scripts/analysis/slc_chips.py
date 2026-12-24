#!/usr/bin/env python
"""Cut ship chips from the SLC pilot images (experiment plan v2 §9), then free the disk.

For each complete data/raw/s1_slc/*.SAFE.zip: take the AIS-paired, moving detections of
the GRD image of the same date (data/processed/detections_all.csv: the SAME ships as the
GRD chips), locate each in the SLC sub-swaths (src/no_ship_sherlock/slc.py), recentre on the
brightest spot, and cut a 128-line x 512-sample calibrated complex window in VV and VH
(about 1.8 km in azimuth x 1.2 km in slant range). Writes
data/processed/slc_chips/<scene>.npz with X (N, 2, 128, 512) complex64 and, per ship,
mmsi, cls, length, date, GRD scene/row/col, sub-swath, incidence angle, pixel spacings.

With --delete-zip (an SLC image is ~8 GB), the SLC zip is deleted only
after the chips file has been re-opened and checked (same number of ships, finite values,
non-zero pixels). --watch keeps going until all 10 pilot images are done.

Example:
    python scripts/analysis/slc_chips.py --watch --delete-zip
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from no_ship_sherlock.chips import scene_date, training_rows
from no_ship_sherlock.slc import find, open_subswaths, recentre
from no_ship_sherlock.splits import assert_not_sealed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
H, W = 128, 512


def process(zip_path: Path, dets: pd.DataFrame, out_dir: Path) -> Path:
    scene = zip_path.name.removesuffix(".SAFE.zip")
    date = scene_date(scene)
    assert_not_sealed([date], scene)
    rows = training_rows(dets[dets["scene"].map(scene_date) == date])
    lon, lat = Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True).transform(
        rows["x"].to_numpy(), rows["y"].to_numpy())
    sw = {pol: open_subswaths(zip_path, pol) for pol in ("vv", "vh")}
    X, meta = [], []
    for i, r in enumerate(rows.itertuples()):
        hit = find(sw["vv"], lon[i], lat[i])
        if hit is None:
            continue
        s, (row, col, margin) = hit
        k = sw["vv"].index(s)
        dr, dc = recentre(s.read(row, col, 96, 384))
        row, col = row + dr, col + dc
        chip = np.stack([sw[p][k].read(row, col, H, W) for p in ("vv", "vh")])
        if (np.abs(chip[0]) == 0).mean() > 0.2:      # mostly outside valid burst data
            continue
        X.append(chip)
        meta.append({"mmsi": int(r.mmsi), "cls": int(r.cls), "length": float(r.length),
                     "ship_type": r.ship_type, "date": date, "grd_scene": r.scene,
                     "grd_row": float(r.row), "grd_col": float(r.col), "subswath": k + 1,
                     "slc_row": int(row), "slc_col": int(col), "burst_margin": int(margin),
                     "incidence_deg": float(np.ravel(s.incidence(lon[i], lat[i]))[0]),
                     "range_spacing_m": s.range_spacing, "az_spacing_m": s.az_spacing})
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{scene}.npz"
    m = pd.DataFrame(meta)
    np.savez(out, X=np.array(X, dtype=np.complex64), **{c: m[c].to_numpy() for c in m.columns})
    print(f"{scene[:33]}: {len(X)} of {len(rows)} AIS ships cut", flush=True)
    return out


def check(out: Path, n_expected: int) -> bool:
    d = np.load(out)
    X = d["X"]
    return (len(X) == n_expected and len(d["mmsi"]) == n_expected and np.isfinite(X).all()
            and (n_expected == 0 or (np.abs(X) > 0).mean() > 0.5))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--delete-zip", action="store_true")
    parser.add_argument("--catalog", default="data/processed/s1_catalog_slc_pilot.csv")
    args = parser.parse_args()
    dets = pd.read_csv(PROJECT_ROOT / "data/processed/detections_all.csv")
    out_dir = PROJECT_ROOT / "data/processed/slc_chips"
    want = {n.removesuffix(".SAFE") for n in pd.read_csv(PROJECT_ROOT / args.catalog)["name"]}
    log = PROJECT_ROOT / "logs/slc_deletions.jsonl"
    while True:
        done = {p.stem for p in out_dir.glob("*.npz")}
        for z in sorted((PROJECT_ROOT / "data/raw/s1_slc").glob("*.SAFE.zip")):
            scene = z.name.removesuffix(".SAFE.zip")
            if scene not in done:
                out = process(z, dets, out_dir)
                done.add(scene)
            else:
                out = out_dir / f"{scene}.npz"
            if args.delete_zip and z.exists():
                n = len(np.load(out)["mmsi"])
                if check(out, n):
                    size = z.stat().st_size
                    z.unlink()
                    with open(log, "a") as fh:
                        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "deleted": z.name,
                                             "bytes": size, "chips_file": out.name, "n_chips": n}) + "\n")
                    print(f"  checked {out.name} ({n} ships), deleted {z.name}", flush=True)
                else:
                    print(f"  CHECK FAILED for {out.name}: zip kept", flush=True)
        if not args.watch or want <= done:
            break
        time.sleep(120)
    print(f"{len(done & want)} of {len(want)} pilot images cut")
    return 0


if __name__ == "__main__":
    sys.exit(main())
