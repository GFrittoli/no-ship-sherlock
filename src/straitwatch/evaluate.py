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


# ---------------------------------------------------------------------------
# Full metric suite (docs/experiment-plan-v2.md §5)

def mcc(y, pred, n_classes: int) -> float:
    """Matthews correlation coefficient, multi-class (Gorodkin 2004). 0 = chance, 1 = perfect."""
    C = np.zeros((n_classes, n_classes))
    np.add.at(C, (y, pred), 1)
    t, p, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    den = np.sqrt((s**2 - p @ p) * (s**2 - t @ t))
    return float((c * s - t @ p) / den) if den > 0 else 0.0


def cohen_kappa(y, pred, n_classes: int) -> float:
    """Agreement corrected for chance: (p_observed - p_chance) / (1 - p_chance)."""
    po = np.mean(y == pred)
    pe = sum(np.mean(y == k) * np.mean(pred == k) for k in range(n_classes))
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def log_loss(y, probs, eps: float = 1e-7) -> float:
    """Mean -ln p(true class): the cross-entropy on held-out ships."""
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], eps, 1))))


def brier(y, probs) -> float:
    """Mean squared distance between the probability vector and the one-hot truth."""
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, 1)))


def ece(y, probs, n_bins: int = 15) -> float:
    """Expected calibration error: sum over confidence bins of (share of ships) x |accuracy - confidence|."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def length_scores(true_len, pred_len) -> dict[str, float]:
    err = pred_len - true_len
    return {"length_median_abs_m": float(np.median(np.abs(err))),
            "length_mae_m": float(np.mean(np.abs(err))),
            "length_rmse_m": float(np.sqrt(np.mean(err**2))),
            "length_bias_m": float(np.mean(err)),
            "length_mdape": float(np.median(np.abs(err) / true_len)),
            "length_r2": float(1 - np.sum(err**2) / np.sum((true_len - true_len.mean()) ** 2))}


def full_scores(y, pred, true_len, pred_len, probs=None, n_classes: int = 4,
                majority: int | None = None, enough=None) -> dict[str, float]:
    """Every scalar score of the plan for one seed (probabilistic ones only if probs given;
    accuracy minus the always-majority rate if the training majority class is given)."""
    r = per_class_prf(y, pred, classes=range(n_classes))
    s = {"accuracy": float(np.mean(pred == y)),
         "balanced_accuracy": float(np.mean(r["recall"][r["support"] > 0])),
         "macro_f1": float(np.mean(r["f1"][r["support"] > 0])),
         "mcc": mcc(y, pred, n_classes), "kappa": cohen_kappa(y, pred, n_classes)}
    if enough is not None:
        # macro-F1 over a FIXED list of classes (those with enough ships in the whole subset)
        s["macro_f1_enough"] = float(np.mean(r["f1"][list(enough)]))
    if majority is not None:
        s["accuracy_minus_majority"] = s["accuracy"] - float(np.mean(y == majority))
    if probs is not None:
        s |= {"log_loss": log_loss(y, probs), "brier": brier(y, probs), "ece": ece(y, probs)}
    return s | length_scores(true_len, pred_len)


def summarise_full(y, true_len, preds, lens, probs=None, groups=None, n_boot: int = 2000,
                   seed: int = 0, n_classes: int = 4, majority: int | None = None,
                   min_ships: int = 10):
    """Like summarise() but with every score.

    groups -> cluster bootstrap (whole dates). The class set is kept FIXED across draws: a
    resample missing a class present in the full set is redrawn (otherwise macro-F1 would
    average over 3 classes in some draws and 4 in others). "macro_f1_enough" averages F1
    over the classes with >= min_ships ships in the full set (cut-off fixed in plan v2 §11).
    Returns per-seed scores and the summary; summary["_meta"] gives class counts and the
    share of redrawn resamples.
    """
    probs = [None] * len(preds) if probs is None else list(probs)
    counts = np.bincount(y, minlength=n_classes)
    present = set(np.flatnonzero(counts))
    enough = np.flatnonzero(counts >= min_ships)
    per_seed = [full_scores(y, p, true_len, ln, pr, n_classes, majority, enough)
                for p, ln, pr in zip(preds, lens, probs)]
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in per_seed[0]}
    redrawn = 0
    for _ in range(n_boot):
        for _try in range(100):
            i = rng.integers(0, len(y), len(y)) if groups is None else cluster_draw(rng, groups)
            if set(np.unique(y[i])) >= present:
                break
            redrawn += 1
        s = [full_scores(y[i], p[i], true_len[i], ln[i], None if pr is None else pr[i], n_classes,
                         majority, enough)
             for p, ln, pr in zip(preds, lens, probs)]
        for k in boot:
            boot[k].append(np.mean([x[k] for x in s]))
    return per_seed, {k: {"mean": float(np.mean([s[k] for s in per_seed])),
                          "seed_sd": float(np.std([s[k] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                          "per_seed": [s[k] for s in per_seed],
                          "ci95": [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]}
                      for k in boot} | {"_meta": {"class_counts": counts.tolist(),
                                                  "classes_in_macro_f1_enough": enough.tolist(),
                                                  "redrawn_share": redrawn / (n_boot + redrawn)}}


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on ships where exactly one of two models is right (two-sided binomial)."""
    from scipy.stats import binomtest
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p": float(p)}


def benjamini_hochberg(pvalues, q: float = 0.10) -> np.ndarray:
    """True where a hypothesis is rejected at false-discovery rate q."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    passed = p[order] <= q * (np.arange(1, m + 1) / m)
    k = np.max(np.flatnonzero(passed)) + 1 if passed.any() else 0
    out = np.zeros(m, bool)
    out[order[:k]] = True
    return out


def ece_reference(probs, n_sim: int = 300, n_bins: int = 15, seed: int = 0) -> float:
    """ECE a PERFECTLY calibrated model would show on this many ships: draw each label from
    the model's own probabilities (so they are right by construction) and measure ECE.
    With ~200 ships this floor is far from 0, so an ECE near it means "no evidence of
    miscalibration"."""
    rng = np.random.default_rng(seed)
    cum = probs.cumsum(1)
    return float(np.mean([ece((rng.random((len(probs), 1)) > cum).sum(1), probs, n_bins)
                          for _ in range(n_sim)]))
