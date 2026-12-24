"""Scores, baselines and error bars shared by every model (CNN or simple).

Each model is run with a few seeds; for each seed we have a predicted class
and a predicted length per test ship. `summarise` gives, per score, the mean
over seeds, the spread between seeds (training noise) and a 95% bootstrap
interval over test ships (test-set noise). See docs/math.md section 25.
"""

from __future__ import annotations

import numpy as np


def per_class_prf(y, pred, classes=None) -> dict[str, np.ndarray]:
    """Precision, recall and F1 of each class (one-vs-rest), and its support.

    precision_k = TP_k / (TP_k + FP_k): of the ships CALLED k, the share that are k
    recall_k    = TP_k / (TP_k + FN_k): of the ships that ARE k, the share called k
    F1_k        = 2 precision_k recall_k / (precision_k + recall_k)
    A class never predicted has precision 0 (and so F1 0) by convention.
    """
    classes = np.unique(y) if classes is None else np.asarray(classes)
    tp = np.array([np.sum((pred == c) & (y == c)) for c in classes], float)
    called = np.array([np.sum(pred == c) for c in classes], float)
    support = np.array([np.sum(y == c) for c in classes], float)
    precision = np.divide(tp, called, out=np.zeros_like(tp), where=called > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    s = precision + recall
    f1 = np.divide(2 * precision * recall, s, out=np.zeros_like(tp), where=s > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def scores_of(y, pred, true_len, pred_len) -> dict[str, float]:
    """Accuracy, balanced accuracy (mean per-class recall), macro-F1, median length error (m)."""
    r = per_class_prf(y, pred)
    return {"accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(np.mean(r["recall"])),
            "macro_f1": float(np.mean(r["f1"])),
            "length_mae_median": float(np.median(np.abs(pred_len - true_len)))}


def cluster_draw(rng, groups) -> np.ndarray:
    """One cluster-bootstrap resample: draw whole groups (e.g. dates) with replacement
    and keep all their items (audit §4: ships on one date share weather and orbit)."""
    labels, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(labels))]
    pick = rng.integers(0, len(labels), len(labels))
    return np.concatenate([members[g] for g in pick])


def summarise(y, true_len, preds, lens, n_boot: int = 2000, seed: int = 0, groups=None):
    """Per-seed scores and their summary (mean, seed sd, 95% bootstrap interval).

    groups: optional cluster label per ship (e.g. its date); then whole clusters are
    resampled instead of single ships.
    """
    per_seed = [scores_of(y, p, true_len, ln) for p, ln in zip(preds, lens)]
    names = list(per_seed[0])
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in names}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)) if groups is None else cluster_draw(rng, groups)
        s = [scores_of(y[i], p[i], true_len[i], ln[i]) for p, ln in zip(preds, lens)]
        for k in names:
            boot[k].append(np.mean([x[k] for x in s]))
    summary = {k: {"mean": float(np.mean([s[k] for s in per_seed])),
                   "seed_sd": float(np.std([s[k] for s in per_seed], ddof=1))
                   if len(per_seed) > 1 else 0.0,
                   "ci95": [float(np.percentile(boot[k], 2.5)),
                            float(np.percentile(boot[k], 97.5))]} for k in names}
    return per_seed, summary


def baselines(y_train, y_test, len_train, len_test, n_classes: int) -> dict[str, float]:
    """The simple rules that need no learning."""
    majority = int(np.bincount(y_train, minlength=n_classes).argmax())
    return {"always_majority_accuracy": float((y_test == majority).mean()),
            "chance_balanced_accuracy": 1.0 / n_classes,
            "always_median_length_mae": float(np.median(np.abs(np.median(len_train) - len_test))),
            "majority_class": majority}


def confusion(y, preds, n_classes: int) -> np.ndarray:
    """Confusion counts summed over seeds (rows = true, columns = predicted)."""
    conf = np.zeros((n_classes, n_classes), int)
    for p in preds:
        np.add.at(conf, (y, p), 1)
    return conf
