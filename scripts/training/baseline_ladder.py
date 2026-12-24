#!/usr/bin/env python
"""How far do simple models get? A ladder from "no learning" to the CNN.

Uses the same ships and the same held-out November validation dates as train.py.
Each ship is described by a few measured numbers (src/no_ship_sherlock/features.py).
Rungs (each is scored like the CNN and saved as outputs/runs/<tag>/metrics.json,
so scripts/evaluation/compare_runs.py can put them next to the CNN runs):

    ladder_length_rule  class from the measured length only (a depth-2 tree = up to
                        4 length bands); length = straight-line fit on log measured length
    ladder_logreg       logistic regression on all features
    ladder_forest       random forest (300 trees) on all features
    ladder_boost        gradient-boosted trees on all features

Classes are weighted by 1 / frequency in every rung, as in the CNN.

Example:
    python scripts/training/baseline_ladder.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from no_ship_sherlock.chips import CLASSES, split_by_date
from no_ship_sherlock.evaluate import baselines, confusion, summarise
from no_ship_sherlock.features import FEATURE_NAMES, features_from_abs_chips

PROJECT_ROOT = Path(__file__).resolve().parents[2]
from no_ship_sherlock.manifest import refuse_overwrite, write_manifest  # noqa: E402
from no_ship_sherlock.splits import VALIDATION, assert_not_sealed  # noqa: E402

K = len(CLASSES)


def rungs(seed):
    """(classifier, length regressor, which feature columns) for each rung."""
    L = [FEATURE_NAMES.index("log_length")]
    allf = list(range(len(FEATURE_NAMES)))
    FIVE = [FEATURE_NAMES.index(n) for n in ("log_length", "log_width", "peak_vv", "peak_vh", "sea_vv")]
    return {
        "ladder_length_rule": (DecisionTreeClassifier(max_depth=2, class_weight="balanced",
                                                      random_state=seed),
                               LinearRegression(), L),
        "ladder_logreg": (make_pipeline(StandardScaler(), LogisticRegression(
                              class_weight="balanced", max_iter=2000, random_state=seed)),
                          make_pipeline(StandardScaler(), LinearRegression()), allf),
        "ladder_forest": (RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced",
                                                 random_state=seed, n_jobs=-1),
                          RandomForestRegressor(300, min_samples_leaf=3, random_state=seed,
                                                n_jobs=-1), allf),
        "ladder_boost": (HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        max_iter=200, class_weight="balanced",
                                                        random_state=seed),
                         HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                       max_iter=200, random_state=seed), allf),
        # Logistic regression on five measured numbers only (length, width, VV and VH ship
        # brightness, sea level): the simplest physically interpretable model (plan v2 amendment).
        "ladder_logreg5": (make_pipeline(StandardScaler(), LogisticRegression(
                               class_weight="balanced", max_iter=2000, random_state=seed)),
                           make_pipeline(StandardScaler(), LinearRegression()), FIVE),
        # k nearest neighbours on standardised features: also a memorisation probe (a ship
        # seen in training has its own earlier chips as nearest neighbours).
        "ladder_knn": (make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
                       make_pipeline(StandardScaler(), KNeighborsRegressor(15)), allf),
    }


def set_params(clf, reg, params: dict) -> None:
    """Apply tuned hyperparameters (scripts/training/tune.py) to a rung's classifier and regressor.

    Keys are the estimator's own parameter names; inside a pipeline the last step is used.
    """
    for est in (clf, reg):
        last = est.steps[-1][1] if hasattr(est, "steps") else est
        ok = {k: v for k, v in params.items() if k in last.get_params()}
        last.set_params(**ok)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", default="chips_s0_vvvh_abs.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-dates", "--test-dates", dest="test_dates", nargs="+",
                        default=VALIDATION, help="validation dates (old name: --test-dates)")
    parser.add_argument("--train-dates-frac", type=float, default=1.0,
                        help="use only this fraction of the training dates (learning curve)")
    parser.add_argument("--dates-seed", type=int, default=0)
    parser.add_argument("--rungs", nargs="+", default=None, help="only these rungs")
    parser.add_argument("--suffix", default="", help="added to every output tag")
    parser.add_argument("--params", default="{}",
                        help='JSON of hyperparameters for the rung(s), e.g. \'{"n_estimators": 500}\'')
    parser.add_argument("--drop-dates", nargs="*", default=[],
                        help="dates left out completely (cross-validation folds in scripts/training/tune.py)")
    parser.add_argument("--calib-dates", nargs="*", default=[],
                        help="dates kept out of training and validation, for scripts/evaluation/conformal.py")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    d = dict(np.load(PROJECT_ROOT / "data/processed/chips" / args.chips))
    assert_not_sealed(d["date"], args.chips)
    if args.drop_dates:
        keep = ~np.isin(d["date"], args.drop_dates)
        d = {k: (v[keep] if v.ndim and len(v) == len(keep) else v) for k, v in d.items()}
    F = features_from_abs_chips(d["X"], d["pols"], d["meas"])
    y, length = d["cls"], d["length"]
    test = split_by_date(d["date"], args.test_dates)
    if args.train_dates_frac < 1.0:   # same date subsets as train.py
        train_dates = np.array(sorted(set(d["date"][~test])))
        rng = np.random.default_rng(args.dates_seed)
        n = max(1, round(args.train_dates_frac * len(train_dates)))
        use = test | np.isin(d["date"], rng.choice(train_dates, n, replace=False))
        F, y, length, test, d["date"], d["mmsi"] = (F[use], y[use], length[use], test[use],
                                                     d["date"][use], d["mmsi"][use])
    calib = np.isin(d["date"], args.calib_dates)
    train = ~test & ~calib
    Ftr, Fte, ytr, yte = F[train], F[test], y[train], y[test]
    ltr, lte = np.log(length[train]), length[test]
    base = baselines(ytr, yte, np.exp(ltr), lte, K)
    print(f"train {len(ytr)}, validation {len(yte)} ships; features: {', '.join(FEATURE_NAMES)}")

    for name in args.rungs or rungs(0):
        tag = name + args.suffix
        refuse_overwrite(PROJECT_ROOT / "outputs/runs" / tag, args.overwrite)
        write_manifest(PROJECT_ROOT / "outputs/runs" / tag, args,
                       [PROJECT_ROOT / "data/processed/chips" / args.chips])
        preds, lens, probs, probs_ca, lens_ca = [], [], [], [], []
        for seed in args.seeds:
            clf, reg, cols = rungs(seed)[name]
            set_params(clf, reg, json.loads(args.params))
            if name == "ladder_boost":   # its class_weight needs a recent sklearn; be explicit
                clf.set_params(class_weight=None)
                clf.fit(Ftr[:, cols], ytr, sample_weight=compute_sample_weight("balanced", ytr))
            else:
                clf.fit(Ftr[:, cols], ytr)
            reg.fit(Ftr[:, cols], ltr)
            preds.append(clf.predict(Fte[:, cols]))
            lens.append(np.exp(reg.predict(Fte[:, cols])))
            probs.append(clf.predict_proba(Fte[:, cols]))
            if calib.any():
                probs_ca.append(clf.predict_proba(F[calib][:, cols]))
                lens_ca.append(np.exp(reg.predict(F[calib][:, cols])))
        per_seed, summary = summarise(yte, lte, preds, lens)
        out = PROJECT_ROOT / "outputs/runs" / tag
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "test_predictions.npz", y=yte, true_len=lte, preds=np.array(preds),
                 lens=np.array(lens), probs=np.array(probs), date=d["date"][test],
                 mmsi=d["mmsi"][test])
        if calib.any():
            np.savez(out / "calib_predictions.npz", y=y[calib], true_len=length[calib],
                     probs=np.array(probs_ca), lens=np.array(lens_ca), date=d["date"][calib],
                     mmsi=d["mmsi"][calib])
        info = {"tag": tag, "chips": args.chips, "params": json.loads(args.params),
                "drop_dates": args.drop_dates, "train_dates_frac": args.train_dates_frac,
                "calib_dates": args.calib_dates, "features": [FEATURE_NAMES[c] for c in cols],
                "n_train": int(len(ytr)), "n_test": int(len(yte)), "test_dates": args.test_dates,
                "seeds": args.seeds, "per_seed": per_seed, "summary": summary,
                "baselines": base, "confusion_all_seeds": confusion(yte, preds, K).tolist(),
                "classes": CLASSES}
        if name == "ladder_length_rule":
            t = rungs(0)[name][0].fit(Ftr[:, cols], ytr).tree_
            info["length_bands_m"] = sorted(float(np.exp(v)) for v in t.threshold if v != -2)
        if name == "ladder_forest":
            imp = rungs(0)[name][0].fit(Ftr, ytr).feature_importances_
            info["importances"] = dict(zip(FEATURE_NAMES, map(float, imp)))
        json.dump(info, open(out / "metrics.json", "w"), indent=1)
        s = summary
        print(f"{tag:20s} acc {s['accuracy']['mean']:.1%} [{s['accuracy']['ci95'][0]:.1%}, "
              f"{s['accuracy']['ci95'][1]:.1%}]  bal {s['balanced_accuracy']['mean']:.1%} "
              f"[{s['balanced_accuracy']['ci95'][0]:.1%}, {s['balanced_accuracy']['ci95'][1]:.1%}]"
              f"  length err {s['length_mae_median']['mean']:.1f} m")
        for k in ("length_bands_m", "importances"):
            if k in info:
                print(f"    {k}: {info[k]}")
    print(f"always {CLASSES[base['majority_class']]} {base['always_majority_accuracy']:.1%}, "
          f"chance balanced 25%, always-median length {base['always_median_length_mae']:.1f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
