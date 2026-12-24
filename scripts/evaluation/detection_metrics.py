#!/usr/bin/env python
"""Score the ship DETECTOR against AIS: precision, recall, F1, precision-recall curve, AP.

Ground truth = AIS ships that were on open sea (shared sea mask, inside the image)
at image time, from data/processed/labels/<scene>.csv. Detections = moving
(non-static) objects from data/processed/detections_all.csv.

  true positive  (TP) detection paired with an AIS ship
  false positive (FP) detection with no AIS ship. NOTE: a dark vessel (a real ship
                      with its AIS off) counts here too, so precision is a LOWER bound.
  false negative (FN) open-sea AIS ship that no detection was paired with

Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = their harmonic mean.
Curve: detections sorted by peak brightness (dB); for each threshold t, keep
only detections with peak >= t and recompute precision and recall. AP = area
under that curve (sum of precision x recall step); since some AIS ships are never
detected, recall stops below 1 and AP cannot exceed that maximum recall.

Writes outputs/detection/{detection_metrics.json, pr_curve.png, recall_by_length.png}.

Example:
    python scripts/evaluation/detection_metrics.py
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

from no_ship_sherlock.areas import get_area  # noqa: E402
from no_ship_sherlock.splits import VALIDATION, is_sealed  # noqa: E402
from no_ship_sherlock.chips import scene_date  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BANDS = [0, 25, 50, 100, 200, 500]   # AIS length bands (m) for recall by size


def pr_curve(scores: np.ndarray, is_tp: np.ndarray, n_true: int):
    """Precision and recall when keeping detections with score >= each threshold."""
    order = np.argsort(-scores)
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    precision = tp / (tp + fp)
    recall = tp / n_true
    # AP: precision at each new true positive, weighted by the recall step it adds.
    ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
    return scores[order], precision, recall, ap


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r,
            "F1": 2 * p * r / (p + r) if p + r else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", default="oresund")
    args = parser.parse_args()
    area = get_area(args.area)

    dets = pd.read_csv(area.detections_all)
    # Sealed test images (configs/splits.toml) are never scored here.
    dets = dets[~is_sealed(dets["scene"].map(scene_date))]
    dets = dets[~dets["static"].astype(bool)].copy()
    dets["tp"] = dets["mmsi"].notna()
    with rasterio.open(area.s1 / "sea_mask.tif") as m:
        sea, transform = m.read(1) == 1, m.transform

    truth = []
    for scene in sorted(dets["scene"].unique()):
        ais = pd.read_csv(area.labels / f"{scene}.csv")
        with rasterio.open(area.s1 / f"{scene}_vv_db.tif") as src:
            covered = np.isfinite(src.read(1))
        r, c = rasterio.transform.rowcol(transform, ais["x"], ais["y"])
        r, c = np.array(r), np.array(c)
        inside = (r >= 0) & (r < sea.shape[0]) & (c >= 0) & (c < sea.shape[1])
        on_sea = np.zeros(len(ais), bool)
        on_sea[inside] = sea[r[inside], c[inside]] & covered[r[inside], c[inside]]
        a = ais[on_sea].copy()
        a["scene"] = scene
        a["found"] = a["mmsi"].isin(dets.loc[dets["scene"] == scene, "mmsi"].dropna())
        truth.append(a)
    truth = pd.concat(truth, ignore_index=True)
    truth["date"] = truth["scene"].map(scene_date)
    dets["date"] = dets["scene"].map(scene_date)

    out = PROJECT_ROOT / "outputs/detection" / area.name
    out.mkdir(parents=True, exist_ok=True)
    result, curves = {}, {}
    for name, keep_d, keep_t in [("all images", dets["date"].notna(), truth["date"].notna()),
                                 ("validation dates", dets["date"].isin(VALIDATION),
                                  truth["date"].isin(VALIDATION))]:
        d, t = dets[keep_d], truth[keep_t]
        tp, fp = int(d["tp"].sum()), int((~d["tp"]).sum())
        fn = int((~t["found"]).sum())
        s = prf(tp, fp, fn)
        thr, prec, rec, ap = pr_curve(d["peak_db"].to_numpy(), d["tp"].to_numpy(), len(t))
        s["AP"] = ap
        s["n_images"] = int(d["scene"].nunique())
        s["recall_by_length"] = {
            f"{lo}-{hi} m": {"n": int(((t["length"] >= lo) & (t["length"] < hi)).sum()),
                             "recall": float(t.loc[(t["length"] >= lo) & (t["length"] < hi),
                                                   "found"].mean())}
            for lo, hi in zip(BANDS[:-1], BANDS[1:])}
        s["recall_unknown_length"] = float(t.loc[t["length"].isna(), "found"].mean())
        result[name], curves[name] = s, (thr, prec, rec)
        print(f"{name} ({s['n_images']} images): TP {tp}, FP {fp}, FN {fn}; precision "
              f"{s['precision']:.1%}, recall {s['recall']:.1%}, F1 {s['F1']:.3f}, AP {ap:.3f}")
        for band, v in s["recall_by_length"].items():
            print(f"    recall {band:>9s}: {v['recall']:.1%} of {v['n']}")
    json.dump(result, open(out / "detection_metrics.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name, (thr, prec, rec) in curves.items():
        ax.plot(rec, prec, label=f"{name}: AP {result[name]['AP']:.2f}, "
                                 f"F1 {result[name]['F1']:.2f} with every detection kept")
    ax.set_xlabel("recall = share of open-sea AIS ships detected")
    ax.set_ylabel("precision = share of detections that have AIS (lower bound)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Ship detector vs AIS ({area.name}): precision-recall curve")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out / "pr_curve.png", dpi=110, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    r = result["all images"]["recall_by_length"]
    ax.bar(list(r), [v["recall"] for v in r.values()], color="tab:blue")
    for i, v in enumerate(r.values()):
        ax.text(i, v["recall"] + 0.02, f"{v['recall']:.0%}\nn={v['n']}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("AIS ship length band")
    ax.set_ylabel("recall (share detected)")
    ax.set_title("Detector recall by ship size, all images")
    fig.savefig(out / "recall_by_length.png", dpi=110, bbox_inches="tight")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
