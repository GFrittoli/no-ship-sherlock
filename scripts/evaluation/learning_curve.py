#!/usr/bin/env python
"""Learning curve: how do the test scores grow with the number of training images?

Reads the runs written with --train-dates-frac (train.py tags lc_cnn_<frac>_<dseed>,
baseline_ladder.py tags ladder_<model>_lc_<frac>_<dseed>) plus the full runs
(s0_vvvh_abs, ladder_boost, ladder_forest), and draws
outputs/runs/learning_curve.png: x = training ships, y = score, one line per
model; each point is the mean over 3 random subsets of dates, the bar their spread.

If a curve is still rising at the right edge, more images would still help;
if it has flattened, the model has learnt what this input can give.

Example:
    python scripts/evaluation/learning_curve.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS = PROJECT_ROOT / "outputs/runs"
FRACS = ["0.25", "0.5", "0.75"]
MODELS = {"CNN (σ0 VV+VH, absolute)": ("lc_cnn_{f}_{s}", "s0_vvvh_abs"),
          "gradient-boosted trees": ("ladder_boost_lc_{f}_{s}", "ladder_boost"),
          "random forest": ("ladder_forest_lc_{f}_{s}", "ladder_forest")}
PANELS = [("accuracy", "class accuracy", "fraction of validation ships"),
          ("balanced_accuracy", "balanced accuracy", "mean of per-class recalls"),
          ("length_mae_median", "median length error", "metres (lower is better)")]


def main() -> int:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    fig.suptitle("Learning curve on the same 198 November validation ships "
                 "(point = mean over 3 random subsets of training dates, bar = their spread)")
    table = {}
    for label, (pattern, full) in MODELS.items():
        xs, ys = [], {k: [] for k, *_ in PANELS}
        for f in FRACS:
            ms = [json.load(open(RUNS / pattern.format(f=f, s=s) / "metrics.json")) for s in range(3)]
            xs.append(np.mean([m["n_train"] for m in ms]))
            for k, *_ in PANELS:
                ys[k].append([m["summary"][k]["mean"] for m in ms])
        m = json.load(open(RUNS / full / "metrics.json"))
        xs.append(m["n_train"])
        for k, *_ in PANELS:
            ys[k].append([m["summary"][k]["mean"]])
        table[label] = {"n_train": xs, **{k: [float(np.mean(v)) for v in ys[k]] for k in ys}}
        for ax, (k, title, ylabel) in zip(axes, PANELS):
            mean = [np.mean(v) for v in ys[k]]
            sd = [np.std(v) for v in ys[k]]
            ax.errorbar(xs, mean, yerr=sd, marker="o", capsize=3, label=label)
            ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("training ships")
    base = m["baselines"]
    axes[0].axhline(base["always_majority_accuracy"], ls="--", c="gray", label="always Cargo")
    axes[1].axhline(0.25, ls="--", c="gray", label="chance (1/4)")
    axes[2].axhline(base["always_median_length_mae"], ls="--", c="gray", label="always median")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(RUNS / "learning_curve.png", dpi=110, bbox_inches="tight")
    json.dump(table, open(RUNS / "learning_curve.json", "w"), indent=1)
    for label, t in table.items():
        print(label)
        for i, n in enumerate(t["n_train"]):
            print(f"  {n:6.0f} ships  acc {t['accuracy'][i]:.1%}  bal {t['balanced_accuracy'][i]:.1%}"
                  f"  length {t['length_mae_median'][i]:.1f} m")
    print("Saved outputs/runs/learning_curve.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
