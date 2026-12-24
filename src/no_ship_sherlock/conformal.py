"""Conformal prediction: turn a model's guesses into sets and intervals with a
guaranteed hit rate. See docs/methods.md §8.

The recipe (split conformal):
1. keep some ships out of training (the calibration set) and let the trained
   model answer on them;
2. measure how "surprised" the model was by each calibration ship's true answer
   (the nonconformity score);
3. take the score that 90% of calibration ships stay under (with a small
   finite-sample correction);
4. on a new ship, keep every class (or length) that would not surprise the model
   more than that.

If calibration and new ships are exchangeable (drawn alike), the set contains the
truth for at least 90% of new ships, whatever the model is.
"""

from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score: the finite-sample-safe threshold."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:  # too few calibration ships for this alpha: no finite threshold
        return np.inf
    return float(np.sort(scores)[k - 1])


def class_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nonconformity of the true class: 1 - the probability the model gave it."""
    return 1.0 - probs[np.arange(len(y)), y]


def calibrate_sets(probs_cal, y_cal, alpha=0.1, per_class=False, n_classes=None):
    """Threshold(s) on 1 - p. per_class=True: one threshold per true class
    ("Mondrian" conformal), so every class gets its own 1 - alpha guarantee."""
    s = class_scores(probs_cal, y_cal)
    if not per_class:
        return conformal_quantile(s, alpha)
    n_classes = n_classes or probs_cal.shape[1]
    return np.array([conformal_quantile(s[y_cal == c], alpha) for c in range(n_classes)])


def prediction_sets(probs: np.ndarray, qhat) -> np.ndarray:
    """Boolean (N, K): class k is in ship i's set if 1 - p_ik <= threshold (of class k)."""
    q = np.broadcast_to(np.asarray(qhat, dtype=float), (probs.shape[1],))
    return (1.0 - probs) <= q[None, :]


def calibrate_length(pred_len_cal, true_len_cal, alpha=0.1) -> float:
    """Threshold on |log predicted - log true|: a multiplicative error factor."""
    return conformal_quantile(np.abs(np.log(pred_len_cal) - np.log(true_len_cal)), alpha)


def length_interval(pred_len: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """[L / e^q, L * e^q]: a q of 0.4 means 'within a factor 1.5 either way'."""
    return pred_len * np.exp(-q), pred_len * np.exp(q)
