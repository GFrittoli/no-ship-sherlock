#!/usr/bin/env python
"""Conformal prediction sets for ship type and intervals for length.

Needs runs trained with --calib-dates (train.py or baseline_ladder.py), which
saved their answers on the calibration dates (calib_predictions.npz) and on the
test dates (test_predictions.npz, with class probabilities). The seeds are
averaged into one ensemble (mean probability, geometric mean length).

For each run it prints, at the chosen confidence (default 90%):
  - class sets: overall and per-class coverage (how often the true type is in the set),
    average set size, how many ships get a single answer and how often that is right;
    both with one threshold for all classes and with one per class ("Mondrian");
  - length intervals: coverage and typical width.
Writes outputs/runs/conformal_<run>.png and outputs/runs/conformal.json.

Example:
    python scripts/evaluation/conformal.py cal_cnn cal_ladder_forest
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from no_ship_sherlock.chips import CLASSES  # noqa: E402
from no_ship_sherlock.conformal import (calibrate_length, calibrate_sets,  # noqa: E402
                                   length_interval, prediction_sets)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
K = len(CLASSES)


def ensemble(path):
    p = np.load(path)
    return p["y"], p["true_len"], p["probs"].mean(0), np.exp(np.log(p["lens"]).mean(0))


def evaluate_sets(sets, y):
    cover = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    single = size == 1
    return {"coverage": float(cover.mean()),
            "coverage_per_class": {CLASSES[c]: float(cover[y == c].mean()) for c in range(K)},
            "mean_set_size": float(size.mean()),
            "share_single": float(single.mean()),
            "single_accuracy": float(cover[single].mean()) if single.any() else float("nan"),
            "share_empty": float((size == 0).mean()),
            "size_counts": np.bincount(size, minlength=K + 1).tolist()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--confidence", type=float, default=0.9)
    args = parser.parse_args()
    alpha = 1 - args.confidence
    out_all = {}
    for tag in args.tags:
        run = PROJECT_ROOT / "outputs/runs" / tag
        yc, Lc, Pc, Lpc = ensemble(run / "calib_predictions.npz")
        yt, Lt, Pt, Lpt = ensemble(run / "test_predictions.npz")
        res = {"n_calib": int(len(yc)), "n_test": int(len(yt)), "confidence": args.confidence,
               "plain_accuracy": float((Pt.argmax(1) == yt).mean())}
        q = calibrate_sets(Pc, yc, alpha)
        res["marginal"] = evaluate_sets(prediction_sets(Pt, q), yt) | {"threshold": q}
        qc = calibrate_sets(Pc, yc, alpha, per_class=True)
        res["mondrian"] = evaluate_sets(prediction_sets(Pt, qc), yt) | {"thresholds": qc.tolist()}
        ql = calibrate_length(Lpc, Lc, alpha)
        lo, hi = length_interval(Lpt, ql)
        res["length"] = {"log_threshold": ql, "factor": float(np.exp(ql)),
                         "coverage": float(((Lt >= lo) & (Lt <= hi)).mean()),
                         "median_width_m": float(np.median(hi - lo))}

        # Coverage and set size for a range of confidence levels.
        levels = np.linspace(0.5, 0.95, 10)
        curve = {"level": levels.tolist(), "marginal": [], "mondrian": [], "length": [],
                 "size_marginal": [], "size_mondrian": []}
        for lev in levels:
            a = 1 - lev
            sm = prediction_sets(Pt, calibrate_sets(Pc, yc, a))
            sc = prediction_sets(Pt, calibrate_sets(Pc, yc, a, per_class=True))
            lo_, hi_ = length_interval(Lpt, calibrate_length(Lpc, Lc, a))
            curve["marginal"].append(float(sm[np.arange(len(yt)), yt].mean()))
            curve["mondrian"].append(float(sc[np.arange(len(yt)), yt].mean()))
            curve["length"].append(float(((Lt >= lo_) & (Lt <= hi_)).mean()))
            curve["size_marginal"].append(float(sm.sum(1).mean()))
            curve["size_mondrian"].append(float(sc.sum(1).mean()))
        res["curve"] = curve
        out_all[tag] = res

        m, c, L = res["marginal"], res["mondrian"], res["length"]
        print(f"\n[{tag}] calibration {len(yc)} ships, validation {len(yt)} ships, target {args.confidence:.0%}")
        print(f"  plain accuracy (top answer only): {res['plain_accuracy']:.1%}")
        for name, r in (("one threshold", m), ("per-class thresholds", c)):
            print(f"  {name:21s} coverage {r['coverage']:.1%}, mean set size {r['mean_set_size']:.2f}, "
                  f"single answers {r['share_single']:.0%} (right {r['single_accuracy']:.0%}), "
                  f"set sizes 0/1/2/3/4: {r['size_counts']}")
            print("      per class: " + ", ".join(f"{k} {v:.0%}" for k, v in r["coverage_per_class"].items()))
        print(f"  length interval: ×/÷ {L['factor']:.2f}, coverage {L['coverage']:.1%}, "
              f"median width {L['median_width_m']:.0f} m")

        se = np.sqrt(levels * (1 - levels) / len(yt))
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
        fig.suptitle(f"[{tag}] conformal prediction on the {len(yt)} validation ships "
                     f"(calibrated on {len(yc)} ships from other dates)")
        ax[0].fill_between(levels, levels - 2 * se, levels + 2 * se, color="gray", alpha=0.2,
                           label="target ± 2 binomial s.e.")
        ax[0].plot(levels, levels, "k--", lw=1, label="target (1:1)")
        ax[0].plot(levels, curve["marginal"], "o-", label="type, one threshold")
        ax[0].plot(levels, curve["mondrian"], "s-", label="type, per-class thresholds")
        ax[0].plot(levels, curve["length"], "^-", label="length interval")
        ax[0].set_xlabel("requested confidence 1 − α"); ax[0].set_ylabel("achieved coverage on validation")
        ax[0].set_title("does the guarantee hold?"); ax[0].legend(fontsize=8)
        ax[1].plot(levels, curve["size_marginal"], "o-", label="one threshold")
        ax[1].plot(levels, curve["size_mondrian"], "s-", label="per-class thresholds")
        ax[1].set_xlabel("requested confidence 1 − α"); ax[1].set_ylabel("mean number of types in the set")
        ax[1].set_ylim(0, K); ax[1].set_title("price of confidence: set size"); ax[1].legend(fontsize=8)
        x = np.arange(K)
        ax[2].bar(x - 0.2, [m["coverage_per_class"][k] for k in CLASSES], 0.4, label="one threshold")
        ax[2].bar(x + 0.2, [c["coverage_per_class"][k] for k in CLASSES], 0.4, label="per-class thresholds")
        ax[2].axhline(args.confidence, ls="--", c="k", lw=1, label=f"target {args.confidence:.0%}")
        ax[2].set_xticks(x, CLASSES); ax[2].set_ylim(0, 1.05)
        ax[2].set_ylabel("share of validation ships whose true type is in the set")
        ax[2].set_title(f"coverage per true type at {args.confidence:.0%}")
        ax[2].legend(fontsize=8, loc="lower left")
        fig.savefig(PROJECT_ROOT / f"outputs/runs/conformal_{tag}.png", dpi=110, bbox_inches="tight")
    json.dump(out_all, open(PROJECT_ROOT / "outputs/runs/conformal.json", "w"), indent=1)
    print("\nSaved outputs/runs/conformal.json and conformal_<run>.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
