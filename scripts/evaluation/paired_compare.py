#!/usr/bin/env python
"""Is run B really better than run A? A paired bootstrap on the same validation ships.

Each run's outputs/runs/<tag>/test_predictions.npz holds every seed's
prediction for every validation ship. Because both runs saw the SAME ships, we
resample ships once and score both runs on that resample: luck from "which
ships happened to be in the validation set" then hits both runs alike and cancels
in the difference (docs/methods.md §6).

For each pair B vs A it prints the difference B - A of every score with a 95%
interval and the share of resamples in which B was NOT better. An interval
that excludes 0 means the difference is unlikely to be sampling luck.

Example:
    python scripts/evaluation/paired_compare.py baseline s0_abs s0_vvvh_abs ladder_boost
    (compares every later tag with the first one)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from no_ship_sherlock.evaluate import scores_of

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load(tag):
    p = np.load(PROJECT_ROOT / "outputs/runs" / tag / "test_predictions.npz")
    order = np.lexsort((p["mmsi"], p["date"]))   # same ship order for every run
    per_seed = {"preds": lambda a: a[:, order], "lens": lambda a: a[:, order],
                "probs": lambda a: a[:, order, :]}
    return {k: per_seed.get(k, lambda a: a[order])(p[k]) for k in p.files}


def seed_mean(run, i):
    s = [scores_of(run["y"][i], p[i], run["true_len"][i], ln[i])
         for p, ln in zip(run["preds"], run["lens"])]
    return {k: np.mean([x[k] for x in s]) for k in s[0]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tags", nargs="+", help="reference run first, then the runs to compare")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--out", default="outputs/runs/paired_compare.json")
    args = parser.parse_args()

    ref = load(args.tags[0])
    n = len(ref["y"])
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(args.bootstrap)]
    ref_boot = [seed_mean(ref, i) for i in draws]
    ref_full = seed_mean(ref, np.arange(n))
    results = {}
    for tag in args.tags[1:]:
        run = load(tag)
        if not (np.array_equal(run["mmsi"], ref["mmsi"]) and np.array_equal(run["date"], ref["date"])):
            raise SystemExit(f"{tag} was tested on different ships than {args.tags[0]}")
        full = seed_mean(run, np.arange(n))
        boot = [seed_mean(run, i) for i in draws]
        print(f"\n{tag} − {args.tags[0]}  ({n} paired validation ships, {args.bootstrap} resamples)")
        results[tag] = {}
        for k in full:
            diff = np.array([b[k] - a[k] for a, b in zip(ref_boot, boot)])
            better = diff < 0 if k == "length_mae_median" else diff > 0
            lo, hi = np.percentile(diff, [2.5, 97.5])
            results[tag][k] = {"diff": float(full[k] - ref_full[k]), "ci95": [float(lo), float(hi)],
                               "p_not_better": float(1 - better.mean())}
            unit, f = (" m", 1) if k == "length_mae_median" else (" pts", 100)
            print(f"  {k:20s} {f * (full[k] - ref_full[k]):+6.1f}{unit}  "
                  f"95% [{f * lo:+.1f}, {f * hi:+.1f}]  share of resamples not better: "
                  f"{1 - better.mean():.3f}")
    json.dump({"reference": args.tags[0], "results": results},
              open(PROJECT_ROOT / args.out, "w"), indent=1)
    print("\nSaved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
