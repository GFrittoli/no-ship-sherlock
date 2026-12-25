#!/usr/bin/env python
"""Calibration and temperature scaling of the plan v2 models (experiment plan v2 §5, validation only).

Temperature scaling divides the logits (here: log-probabilities) by one number T > 0, fitted per
seed on the CALIBRATION dates by minimising the log-loss; T > 1 softens over-confident models.
It never changes the argmax, so class decisions and macro-F1 stay the same. The fitted T is then
applied to the validation predictions, and log-loss, Brier, ECE (15 bins) are reported before
and after, with ece_reference (what a perfectly calibrated model would show on as many ships).
Optionally also after the prior correction (÷ class weight, see docs/methods.md §7).

Writes outputs/calibration_v2/{calibration.json, calibration.md, reliability.png}.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

from no_ship_sherlock.evaluate import brier, ece, ece_reference, log_loss  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(p, y):
    nll = lambda logT: log_loss(y, scale(p, np.exp(logT)))  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def prior_correct(p, y_train, K=4):
    n = np.bincount(y_train, minlength=K)
    w = n.sum() / (K * n)
    q = p / w
    return q / q.sum(1, keepdims=True)


def reliability(ax, y, p, label, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 3:
            xs.append(conf[m].mean())
            ys.append((pred[m] == y[m]).mean())
    ax.plot(xs, ys, "o-", label=label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tags", nargs="+", default=["resnet18_ssl_v2", "resnet18_scratch_v2",
                                                      "resnet18_imagenet_v2", "cnn_v2", "ladder_forest_v2"])
    parser.add_argument("--train-chips", default="chips_s0_vvvh_abs_v2.npz")
    args = parser.parse_args()
    from no_ship_sherlock.splits import CALIBRATION, VALIDATION
    tr = np.load(PROJECT_ROOT / "data/processed/chips" / args.train_chips)
    y_train = tr["cls"][~np.isin(tr["date"], VALIDATION + CALIBRATION)]
    out = PROJECT_ROOT / "outputs/calibration_v2"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for tag in args.tags:
        run = PROJECT_ROOT / "outputs/runs" / tag
        c, v = np.load(run / "calib_predictions.npz"), np.load(run / "test_predictions.npz")
        rows = {k: [] for k in ("T", "ll", "ll_T", "brier", "brier_T", "ece", "ece_T", "ece_ref",
                                "ll_prior_T", "ece_prior_T")}
        for pc, pv in zip(c["probs"], v["probs"]):
            T = fit_T(pc, c["y"])
            qv = scale(pv, T)
            Tp = fit_T(prior_correct(pc, y_train), c["y"])
            qp = scale(prior_correct(pv, y_train), Tp)
            for k, val in (("T", T), ("ll", log_loss(v["y"], pv)), ("ll_T", log_loss(v["y"], qv)),
                           ("brier", brier(v["y"], pv)), ("brier_T", brier(v["y"], qv)),
                           ("ece", ece(v["y"], pv)), ("ece_T", ece(v["y"], qv)), ("ece_ref", ece_reference(qv)),
                           ("ll_prior_T", log_loss(v["y"], qp)), ("ece_prior_T", ece(v["y"], qp))):
                rows[k].append(float(val))
        res[tag] = {k: {"mean": float(np.mean(x)), "sd": float(np.std(x)), "per_seed": x} for k, x in rows.items()}
        if tag == args.tags[0]:
            reliability(axes[0], v["y"], v["probs"][0], "before (seed 0)")
            reliability(axes[0], v["y"], scale(v["probs"][0], rows["T"][0]), f"after, T = {rows['T'][0]:.2f}")
        reliability(axes[1], v["y"], scale(v["probs"][0], rows["T"][0]), tag)
    for ax, title in zip(axes, [f"{args.tags[0]}: before and after temperature scaling", "all models, after scaling"]):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.set_xlabel("confidence = probability of the predicted class (bin mean)")
        ax.set_ylabel("accuracy in that bin (validation ships)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.savefig(out / "reliability.png", dpi=110)
    L = ["# Calibration and temperature scaling (validation, mean ± sd over 5 seeds)", "",
         "T fitted per seed on the calibration dates; ECE in %, 15 bins; ece_reference = a perfectly calibrated model "
         "on the same ships. Argmax (and so every class score) is unchanged by T.", "",
         "| run | T | log-loss | → after T | Brier | → after T | ECE | → after T | ECE reference | log-loss, prior + T | ECE, prior + T |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, r in res.items():
        f = lambda k, pct=False: f"{(100 if pct else 1) * r[k]['mean']:.{1 if pct else 2}f}"  # noqa: E731
        L.append(f"| {tag} | {f('T')} | {f('ll')} | {f('ll_T')} | {f('brier')} | {f('brier_T')} | {f('ece', 1)} | "
                 f"{f('ece_T', 1)} | {f('ece_ref', 1)} | {f('ll_prior_T')} | {f('ece_prior_T', 1)} |")
    (out / "calibration.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(out / "calibration.json", "w"), indent=1)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
