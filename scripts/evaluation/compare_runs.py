#!/usr/bin/env python
"""Put several training experiments side by side (same held-out validation ships).

Reads outputs/runs/<tag>/metrics.json (written by scripts/training/train.py) for each
--tags entry, prints a table and draws outputs/runs/comparison_<--name>.png:
one panel per score, one bar per experiment, with
    thick bar  = mean over seeds
    black line = 95% bootstrap interval over validation ships (sampling noise)
    dots       = the individual seeds (training noise)
    dashed     = the simple rule that needs no learning.

Example:
    python scripts/evaluation/compare_runs.py --tags baseline s0 s0_abs s0_vvvh s0_vvvh_meas
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANELS = [("accuracy", "class accuracy", "fraction of validation ships", "always_majority_accuracy",
           "always majority class"),
          ("balanced_accuracy", "balanced accuracy", "mean of per-class recalls",
           "chance_balanced_accuracy", "chance (1/4)"),
          ("length_mae_median", "median length error", "metres (lower is better)",
           "always_median_length_mae", "always median length")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--name", default="steps")
    args = parser.parse_args()
    runs = [json.load(open(PROJECT_ROOT / "outputs/runs" / t / "metrics.json")) for t in args.tags]

    print(f"{'run':16s} {'accuracy':>22s} {'balanced acc':>22s} {'length err (m)':>22s}")
    for r in runs:
        cells = []
        for k, *_ in PANELS:
            s = r["summary"][k]
            pct = k != "length_mae_median"
            f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.1f}")
            cells.append(f"{f(s['mean'])}±{f(s['seed_sd'])} [{f(s['ci95'][0])},{f(s['ci95'][1])}]")
        print(f"{r['tag']:16s} " + " ".join(f"{c:>22s}" for c in cells))
    b = runs[0]["baselines"]
    print(f"{'simple rule':16s} {100 * b['always_majority_accuracy']:>22.1f} "
          f"{100 * b['chance_balanced_accuracy']:>22.1f} {b['always_median_length_mae']:>22.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    fig.suptitle(f"Same {runs[0]['n_test']} validation ships for every run "
                 f"(bar = mean of {len(runs[0]['seeds'])} seeds, dots = single seeds, "
                 "black line = 95% bootstrap interval over validation ships)")
    x = np.arange(len(runs))
    for ax, (k, title, ylabel, base, base_label) in zip(axes, PANELS):
        means = [r["summary"][k]["mean"] for r in runs]
        lo = [r["summary"][k]["mean"] - r["summary"][k]["ci95"][0] for r in runs]
        hi = [r["summary"][k]["ci95"][1] - r["summary"][k]["mean"] for r in runs]
        ax.bar(x, means, color="tab:blue", alpha=0.6, width=0.6)
        ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="k", capsize=4)
        for i, r in enumerate(runs):
            ax.scatter(np.full(len(r["per_seed"]), i) + np.linspace(-0.15, 0.15, len(r["per_seed"])),
                       [s[k] for s in r["per_seed"]], s=12, c="tab:red", zorder=3,
                       label="single seed" if i == 0 else None)
        ax.axhline(runs[0]["baselines"][base], ls="--", c="gray", label=base_label)
        ax.set_xticks(x, [r["tag"] for r in runs], rotation=20, ha="right")
        ax.set_title(title); ax.set_ylabel(ylabel); ax.legend(loc="lower right", fontsize=8)
    out = PROJECT_ROOT / f"outputs/runs/comparison_{args.name}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("Saved", out.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
