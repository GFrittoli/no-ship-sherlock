#!/usr/bin/env python
"""Pipeline ablations and learning curve of plan v2 §7 (validation only).

Pipeline ablations change the chips themselves (chip size, fixed-object filter off, radius matcher),
so each run has a slightly different set of validation ships. They are compared with the final
model (resnet18_ssl_v2) on the ships both runs share, keyed by (date, MMSI): macro-F1 of each on
that common set, paired date-cluster bootstrap of the difference (seeds 0-2 of the final model,
to match the 3-seed ablations).

Learning curve: macro-F1 (validation, mean over seeds) at 25%, 50% (3 date subsets each) and 100%
of the training dates, for the self-supervised ResNet and the forest; power-law fit
macro-F1 = a - b * n^(-c) with n = training ships (scipy curve_fit), and its value at 2x the data.

Writes outputs/runs/ablations_v2_pipeline.md and outputs/runs/learning_curve_v2.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

from no_ship_sherlock.evaluate import cluster_draw, per_class_prf  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS = PROJECT_ROOT / "outputs/runs"


def mf1(y, preds):
    return float(np.mean([np.mean(per_class_prf(y, p, classes=range(4))["f1"]) for p in preds]))


def pipeline(ref="resnet18_ssl_v2", n_boot=5000):
    r = np.load(RUNS / ref / "test_predictions.npz")
    rk = {k: i for i, k in enumerate(zip(r["date"], r["mmsi"]))}
    L = ["| ablation | validation ships | shared with final | final, macro-F1 on shared | ablation, macro-F1 on shared | "
         "Δ (pts) [95%] |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    out = {}
    for tag in ("abl_v2_chip48", "abl_v2_chip96", "abl_v2_keep_static", "abl_v2_radius_matcher"):
        a = np.load(RUNS / tag / "test_predictions.npz")
        ia = [i for i, k in enumerate(zip(a["date"], a["mmsi"])) if k in rk]
        ir = [rk[(a["date"][i], a["mmsi"][i])] for i in ia]
        ia, ir = np.array(ia), np.array(ir)
        y, ya = r["y"][ir], a["y"][ia]
        same_label = ya == y
        ia, ir, y = ia[same_label], ir[same_label], y[same_label]   # radius matcher can relabel a ship
        pr, pa = r["preds"][:3, ir], a["preds"][:, ia]
        groups = r["date"][ir]
        d = []
        for _ in range(n_boot):
            i = cluster_draw(rng, groups)
            d.append(mf1(y[i], pa[:, i]) - mf1(y[i], pr[:, i]))
        fr, fa = mf1(y, pr), mf1(y, pa)
        ci = np.percentile(d, [2.5, 97.5])
        out[tag] = {"n": len(a["y"]), "shared": len(y), "final": fr, "ablation": fa, "delta": fa - fr, "ci95": ci.tolist()}
        L.append(f"| {tag} | {len(a['y'])} | {len(y)} | {100 * fr:.1f} | {100 * fa:.1f} | "
                 f"{100 * (fa - fr):+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] |")
    return L, out


def learning_curve():
    models = {"self-supervised ResNet": ("lc_v2_ssl_{f}_d{s}", "resnet18_ssl_v2"),
              "random forest": ("ladder_forest_lc_v2_{f}_d{s}", "ladder_forest_v2")}
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    res, L = {}, ["", "| model | training ships | macro-F1 (mean of subsets) | spread over subsets |", "|---|---|---|---|"]
    for (name, (pat, full)), col in zip(models.items(), ["C0", "C1"]):
        pts = []
        for f in ("0.25", "0.5"):
            vals = [json.load(open(RUNS / pat.format(f=f, s=s) / "metrics.json")) for s in range(3)]
            n = np.mean([v["n_train"] for v in vals])
            m = [np.mean([p["macro_f1"] for p in v["per_seed"]]) for v in vals]
            pts.append((n, np.mean(m), np.min(m), np.max(m)))
        v = json.load(open(RUNS / full / "metrics.json"))
        m = [p["macro_f1"] for p in v["per_seed"]]
        pts.append((v["n_train"], np.mean(m), np.min(m), np.max(m)))
        P = np.array(pts)
        ax.errorbar(P[:, 0], P[:, 1], yerr=[P[:, 1] - P[:, 2], P[:, 3] - P[:, 1]], fmt="o", color=col, capsize=3,
                    label=name)
        try:
            (a, b, c), _ = curve_fit(lambda n, a, b, c: a - b * n ** (-c), P[:, 0], P[:, 1], p0=[0.8, 2, 0.5],
                                     bounds=([0, 0, 0.01], [1, 100, 2]), maxfev=20000)
            xs = np.linspace(P[0, 0] * 0.8, P[-1, 0] * 2, 100)
            ax.plot(xs, a - b * xs ** (-c), "--", color=col, lw=1)
            at2 = float(a - b * (2 * P[-1, 0]) ** (-c))
        except RuntimeError:
            a = b = c = at2 = float("nan")
        res[name] = {"points": P.tolist(), "fit": {"a": a, "b": b, "c": c}, "macro_f1_at_2x": at2}
        for n, mean, lo, hi in pts:
            L.append(f"| {name} | {n:.0f} | {100 * mean:.1f} | {100 * lo:.1f} – {100 * hi:.1f} |")
        L.append(f"| {name}: power-law fit at 2× the data | {2 * P[-1, 0]:.0f} | {100 * at2:.1f} (extrapolated, 3 points) | |")
    ax.set_xlabel("training ships (25%, 50%, 100% of the training dates)")
    ax.set_ylabel("macro-F1 on the 196 validation ships")
    ax.set_title("Learning curve, plan v2 (dashed: power-law fit a − b·n^−c)")
    ax.legend()
    fig.savefig(RUNS / "learning_curve_v2.png", dpi=110)
    return L, res


def main() -> int:
    L1, p = pipeline()
    L2, lc = learning_curve()
    text = "\n".join(["# Pipeline ablations (3 seeds) and learning curve, plan v2 (validation)", ""] + L1 + L2) + "\n"
    (RUNS / "ablations_v2_pipeline.md").write_text(text)
    json.dump({"pipeline": p, "learning_curve": lc}, open(RUNS / "ablations_v2_pipeline.json", "w"), indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
