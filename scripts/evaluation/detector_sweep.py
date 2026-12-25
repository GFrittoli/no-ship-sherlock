#!/usr/bin/env python
"""Detector checks on the VALIDATION dates (experiment plan v2 §8). Sealed images are never used.

1. Sweep the CFAR threshold k over 8, 10, 12, 14, 16 (k = 12 is the pipeline's setting; the other
   values are run with detect_ships.py --variant _k<k>, so the main detections are untouched).
2. For each k: precision, recall, F1 against open-sea AIS ships (200 m Doppler-aware pairing as in
   the pipeline), false alarms (detections with no AIS) per 1 000 km² of covered sea, and recall by
   distance to shore. Fixed objects are removed as in the pipeline: a detection within 60 m of a
   spot the main run flagged as fixed is dropped.
3. End to end at k = 12: of all open-sea AIS ships on the validation dates, the share detected AND
   correctly typed by the final model, and detected AND sized within 20% (seed-averaged; ships with
   no chip, e.g. at an image edge, count as not typed).

"Detections with no AIS" include real ships without AIS (dark vessels), so precision is a lower bound.
Writes outputs/detection/oresund/{sweep.json, sweep.md, sweep_pr.png}.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from no_ship_sherlock.areas import get_area  # noqa: E402
from no_ship_sherlock.chips import scene_date  # noqa: E402
from no_ship_sherlock.splits import VALIDATION, is_sealed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHORE_BANDS = [0, 500, 1000, 2000, 1e9]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ks", type=float, nargs="+", default=[8, 10, 12, 14, 16])
    parser.add_argument("--model", default="resnet18_ssl_v2")
    args = parser.parse_args()
    area = get_area("oresund")
    main_dets = pd.read_csv(area.detections_all)
    main_dets = main_dets[~is_sealed(main_dets["scene"].map(scene_date))]
    fixed = main_dets[main_dets["static"].astype(bool)][["x", "y"]].to_numpy()
    fixed_tree = cKDTree(fixed)
    scenes = sorted(s for s in main_dets["scene"].unique() if scene_date(s) in VALIDATION)
    assert not is_sealed([scene_date(s) for s in scenes]).any()

    with rasterio.open(area.s1 / "sea_mask.tif") as m:
        sea, transform = m.read(1) == 1, m.transform
    shore_m = distance_transform_edt(sea) * abs(transform.a)

    # Open-sea AIS truth per validation scene, with distance to shore
    truth, sea_km2 = [], 0.0
    for scene in scenes:
        ais = pd.read_csv(area.labels / f"{scene}.csv")
        with rasterio.open(area.s1 / f"{scene}_vv_db.tif") as src:
            covered = np.isfinite(src.read(1))
        on = sea & covered
        sea_km2 += on.sum() * abs(transform.a * transform.e) / 1e6
        r, c = (np.array(v) for v in rasterio.transform.rowcol(transform, ais["x"], ais["y"]))
        ok = (r >= 0) & (r < sea.shape[0]) & (c >= 0) & (c < sea.shape[1])
        keep = np.zeros(len(ais), bool)
        keep[ok] = on[r[ok], c[ok]]
        a = ais[keep].copy()
        a["scene"], a["shore_m"] = scene, shore_m[r[keep], c[keep]]
        truth.append(a)
    truth = pd.concat(truth, ignore_index=True)

    res, curves = {}, {}
    for k in args.ks:
        if k == 12:
            d = main_dets[main_dets["scene"].isin(scenes)].copy()
        else:
            v = f"_k{k:g}"
            frames = []
            for scene in scenes:
                f = area.detections.with_name(area.detections.name + v) / f"{scene}.csv"
                if not f.exists():
                    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/processing/detect_ships.py"), scene,
                                    "--k", str(k), "--variant", v], check=True, capture_output=True)
                frames.append(pd.read_csv(f).assign(scene=scene))
            d = pd.concat(frames, ignore_index=True)
            d["static"] = fixed_tree.query(d[["x", "y"]].to_numpy(), distance_upper_bound=60)[0] < 60
        d = d[~d["static"].astype(bool)]
        paired = d.dropna(subset=["mmsi"])
        found = set(zip(paired["scene"], paired["mmsi"].astype("int64")))
        t = truth.assign(found=[(s, int(m)) in found for s, m in zip(truth["scene"], truth["mmsi"])])
        tp, fp, fn = int(d["mmsi"].notna().sum()), int(d["mmsi"].isna().sum()), int((~t["found"]).sum())
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[f"{k:g}"] = {"tp": tp, "fp": fp, "fn": fn, "precision": P, "recall": R,
                         "F1": 2 * P * R / max(P + R, 1e-9), "false_alarms_per_1000km2": 1000 * fp / sea_km2,
                         "recall_by_shore_distance": {
                             f"{lo:g}-{hi:g} m" if hi < 1e9 else f">{lo:g} m":
                             {"n": int(((t.shore_m >= lo) & (t.shore_m < hi)).sum()),
                              "recall": float(t.loc[(t.shore_m >= lo) & (t.shore_m < hi), "found"].mean())}
                             for lo, hi in zip(SHORE_BANDS[:-1], SHORE_BANDS[1:])}}
        curves[k] = (R, P)
        print(f"k {k:g}: P {P:.1%} R {R:.1%} F1 {res[f'{k:g}']['F1']:.3f}, "
              f"{res[f'{k:g}']['false_alarms_per_1000km2']:.1f} false alarms / 1000 km²", flush=True)

    # End to end at k = 12 with the final model's validation predictions
    v = np.load(PROJECT_ROOT / "outputs/runs" / args.model / "test_predictions.npz")
    ch = pd.DataFrame({"date": v["date"], "mmsi": v["mmsi"].astype("int64"), "y": v["y"], "L": v["true_len"]})
    correct = np.mean([p == v["y"] for p in v["preds"]], 0)
    sized = np.mean([np.abs(ln - v["true_len"]) <= 0.2 * v["true_len"] for ln in v["lens"]], 0)
    ch["typed"], ch["sized"] = correct, sized
    ch = ch.groupby(["date", "mmsi"])[["typed", "sized"]].mean()
    t = truth.assign(date=truth["scene"].map(scene_date))
    key = list(zip(t["date"], t["mmsi"].astype("int64")))
    t["typed"] = [ch["typed"].get(k_, 0.0) for k_ in key]
    t["sized"] = [ch["sized"].get(k_, 0.0) for k_ in key]
    known = t["length"].notna()
    res["end_to_end_k12"] = {"n_open_sea_ais": len(t), "detected_and_typed": float(t["typed"].mean()),
                             "n_with_length": int(known.sum()),
                             "detected_and_sized_20pct": float(t.loc[known, "sized"].mean()),
                             "note": "AIS ships with an unknown type count in the denominator for typing"}
    res["sea_km2_summed_over_images"] = sea_km2
    out = PROJECT_ROOT / "outputs/detection/oresund"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "sweep.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
    ks = sorted(curves)
    ax.plot([curves[k][0] for k in ks], [curves[k][1] for k in ks], "o-")
    for k in ks:
        ax.annotate(f"k = {k:g}", curves[k], textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("recall = share of open-sea AIS ships detected")
    ax.set_ylabel("precision = share of detections with AIS (lower bound)")
    ax.set_title("CFAR threshold sweep, 9 validation images")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(out / "sweep_pr.png", dpi=110)
    L = ["| k | precision | recall | F1 | false alarms / 1000 km² |", "|---|---|---|---|---|"]
    L += [f"| {k} | {100 * r['precision']:.1f} | {100 * r['recall']:.1f} | {r['F1']:.3f} | "
          f"{r['false_alarms_per_1000km2']:.1f} |" for k, r in res.items() if isinstance(r, dict) and "precision" in r]
    (out / "sweep.md").write_text("\n".join(L) + "\n\n" + json.dumps(res["end_to_end_k12"], indent=1) + "\n")
    print(json.dumps(res["end_to_end_k12"], indent=1))
    print(json.dumps(res["12"]["recall_by_shore_distance"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
