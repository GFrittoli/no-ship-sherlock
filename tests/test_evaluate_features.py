import numpy as np

from no_ship_sherlock.evaluate import baselines, confusion, scores_of, summarise
from no_ship_sherlock.features import FEATURE_NAMES, ship_features


def test_scores_of_balanced_accuracy():
    y = np.array([0, 0, 0, 1])
    pred = np.array([0, 0, 0, 0])        # always class 0
    s = scores_of(y, pred, np.array([10., 10, 10, 10]), np.array([12., 8, 10, 10]))
    assert s["accuracy"] == 0.75 and s["balanced_accuracy"] == 0.5
    assert s["length_mae_median"] == 1.0


def test_summarise_interval_contains_mean():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 100)
    preds = [np.where(rng.random(100) < 0.7, y, 1 - y) for _ in range(3)]
    lens = [np.full(100, 50.0)] * 3
    per_seed, summary = summarise(y, np.full(100, 60.0), preds, lens, n_boot=200)
    a = summary["accuracy"]
    assert len(per_seed) == 3 and a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    assert summary["length_mae_median"]["mean"] == 10.0


def test_baselines_and_confusion():
    b = baselines(np.array([0, 0, 1]), np.array([0, 1]), np.array([10., 30]), np.array([20., 20]), 2)
    assert b["always_majority_accuracy"] == 0.5 and b["always_median_length_mae"] == 0.0
    conf = confusion(np.array([0, 1]), [np.array([0, 0]), np.array([1, 1])], 2)
    assert conf.tolist() == [[1, 1], [1, 1]]


def test_ship_features_reads_peak_and_ratio():
    vv = np.full((64, 64), -15.0)
    vv[30:33, 30:33] = 5.0
    vh = vv - 8.0                      # VH 8 dB below VV everywhere
    f = dict(zip(FEATURE_NAMES, ship_features(vv, vh, 30.0, 30.0)))
    assert f["peak_vv"] == 5.0 and f["sea_vv"] == -15.0 and f["sea_vh"] == -23.0 and f["contrast_vv"] == 20.0
    assert f["ratio_vh_vv"] == -8.0 and np.isclose(f["log_length"], np.log(30))
