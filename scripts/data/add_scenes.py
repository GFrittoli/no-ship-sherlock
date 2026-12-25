#!/usr/bin/env python
"""Add new TRAINING images one at a time, within the disk floor (experiment plan v2 §11, "plan v3 data rule").

For each scene of the catalog, in date order:
  1. check free disk >= floor + scene size + 1 GB, else stop;
  2. download the scene (scripts/data/download_s1.py) and its DMA AIS day (fetch_dma_ais.py --delete-zip);
  3. AIS overlay and crop (overlay_ais.py); if the crop covers < --min-coverage of the area, the scene is
     listed in data/processed/excluded_scenes.txt and its crop removed (same rule as the Great Belt);
  4. sigma0 calibration (calibrate_scenes.py, only missing outputs) and detection (detect_ships.py);
  5. check every output (labels CSV, VV dB crop, VV/VH sigma0, detections) opens and holds data;
  6. replace the raw zip by a SLIM zip without the measurement images (approved by Gullo for these 65
     images): the metadata (manifest, annotation, calibration XML) stays, because the Doppler matcher and
     the calibration read it, and every script that globs data/raw/s1/*.SAFE.zip still finds the scene.
     The images can be downloaded again from CDSE. Each replacement is logged in logs/slim_raw.jsonl.
Then `--merge` appends the new scenes' detections to detections_all.csv (old rows untouched, so the
validation and calibration sets and the v2 labels do not change) and flags fixed objects in the new rows
with every non-sealed detection as reference (static_clutter.flag_static). The shared sea mask is NOT rebuilt.

Refuses sealed or validation/calibration dates. Example:
    python scripts/data/add_scenes.py --catalog data/processed/s1_catalog_v3_more.csv --limit 1
    python scripts/data/add_scenes.py --catalog data/processed/s1_catalog_v3_more.csv --merge
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from no_ship_sherlock.areas import get_area
from no_ship_sherlock.chips import scene_date
from no_ship_sherlock.splits import CALIBRATION, VALIDATION, is_sealed
from no_ship_sherlock.static_clutter import flag_static

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data/raw/s1"


def py(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / script), *map(str, args)], check=True,
                   cwd=PROJECT_ROOT)


def free_gb() -> float:
    return shutil.disk_usage(PROJECT_ROOT).free / 1e9


def is_slim(z: Path) -> bool:
    with zipfile.ZipFile(z) as f:
        return not any("/measurement/" in n and n.endswith(".tiff") for n in f.namelist())


def readable(tif: Path, min_finite: float = 0.05) -> bool:
    with rasterio.open(tif) as src:
        a = src.read(1, out_shape=(src.height // 8, src.width // 8))
    return a.size > 0 and np.isfinite(a).mean() >= min_finite


def slim(z: Path, scene: str) -> None:
    tmp = z.with_suffix(".slim.tmp")
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            if not ("/measurement/" in n and n.endswith(".tiff")):
                dst.writestr(n, src.read(n))
    with zipfile.ZipFile(tmp) as t:
        names = t.namelist()
        assert any("/annotation/" in n for n in names) and any("/calibration/" in n for n in names)
        assert t.testzip() is None
    before = z.stat().st_size
    tmp.replace(z)
    with open(PROJECT_ROOT / "logs/slim_raw.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "scene": scene, "bytes_before": before,
                             "bytes_after": z.stat().st_size}) + "\n")


def add(row, area, floor: float, min_cov: float) -> str:
    scene = row.name.removesuffix(".SAFE")
    day = row.start_utc[:10]
    z = RAW / f"{scene}.SAFE.zip"
    if z.exists() and is_slim(z):
        return "done"
    if is_sealed([day]).any() or day in VALIDATION + CALIBRATION:
        raise SystemExit(f"{scene}: {day} is not a training date")
    if not z.exists():
        if free_gb() < floor + row.size_gb + 1:
            return "disk"
        py("data/download_s1.py", day, "--catalog", args_catalog, "--out-dir", RAW)
    if not (area.ais_dir / f"aisdk-{day}.parquet").exists():
        py("data/fetch_dma_ais.py", day, "--delete-zip")
    excl = area.root / "excluded_scenes.txt"
    vv_db = area.s1 / f"{scene}_vv_db.tif"
    if not (area.labels / f"{scene}.csv").exists():
        py("processing/overlay_ais.py", z)
    if vv_db.exists():
        with rasterio.open(vv_db) as src:
            cov = float(np.isfinite(src.read(1)).mean())
        if cov < min_cov:
            with open(excl, "a") as fh:
                fh.write(scene + "\n")
            vv_db.unlink()
            slim(z, scene)
            print(f"{scene[:33]}: coverage {cov:.2f} < {min_cov}: excluded, raw slimmed", flush=True)
            return "excluded"
    py("processing/calibrate_scenes.py")
    py("processing/detect_ships.py", scene)
    outs = [vv_db, area.s1 / f"{scene}_vv_s0.tif", area.s1 / f"{scene}_vh_s0.tif"]
    ok = all(p.exists() and readable(p) for p in outs)
    ok &= len(pd.read_csv(area.labels / f"{scene}.csv")) > 0
    ok &= (area.detections / f"{scene}.csv").exists()
    if not ok:
        print(f"{scene[:33]}: OUTPUT CHECK FAILED, raw zip kept", flush=True)
        return "failed"
    slim(z, scene)
    print(f"{scene[:33]}: processed, checked, raw slimmed; {free_gb():.0f} GB free", flush=True)
    return "added"


def merge(cat: pd.DataFrame, area) -> None:
    out = area.detections_all
    old = pd.read_csv(out)
    excl = set((area.root / "excluded_scenes.txt").read_text().split()) if (area.root / "excluded_scenes.txt").exists() else set()
    new_scenes = [n.removesuffix(".SAFE") for n in cat["name"]]
    new_scenes = [s for s in new_scenes if s not in excl and s not in set(old["scene"])
                  and (area.detections / f"{s}.csv").exists()]
    frames = [pd.read_csv(area.detections / f"{s}.csv").assign(scene=s) for s in new_scenes]
    new = pd.concat(frames, ignore_index=True)
    new = new[["scene"] + [c for c in new.columns if c != "scene"]]
    allrows = pd.concat([old.drop(columns="static"), new], ignore_index=True)
    voters = ~is_sealed(allrows["scene"].map(scene_date))
    flags = flag_static(allrows, reference=voters)
    new["static"] = np.asarray(flags)[len(old):]
    backup = out.with_name(f"detections_all_before_v3_{time.strftime('%Y%m%d')}.csv")
    if not backup.exists():
        shutil.copy(out, backup)
    pd.concat([old, new], ignore_index=True).to_csv(out, index=False)
    print(f"merged {len(new_scenes)} new scenes ({len(new)} detections, {int(new['static'].sum())} fixed, "
          f"{int(new['mmsi'].notna().sum())} AIS-paired); old rows unchanged; backup {backup.name}")


def main() -> int:
    global args_catalog
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--floor", type=float, default=50.0, help="GB that must stay free")
    parser.add_argument("--min-coverage", type=float, default=0.6)
    parser.add_argument("--limit", type=int, default=None, help="process at most this many new scenes")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    args_catalog = args.catalog
    area = get_area("oresund")
    cat = pd.read_csv(PROJECT_ROOT / args.catalog).sort_values("start_utc")
    if args.merge:
        merge(cat, area)
        return 0
    n = 0
    for row in cat.itertuples():
        r = add(row, area, args.floor, args.min_coverage)
        if r == "disk":
            print(f"STOP at {row.name[:33]}: {free_gb():.0f} GB free, floor {args.floor} GB")
            return 1
        if r in ("added", "excluded", "failed"):
            n += 1
        if r == "failed":
            return 1
        if args.limit and n >= args.limit:
            break
    print(f"ADD SCENES DONE: {n} processed this run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
