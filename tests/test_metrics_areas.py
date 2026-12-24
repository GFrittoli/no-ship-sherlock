import numpy as np

from no_ship_sherlock.areas import get_area
from no_ship_sherlock.evaluate import per_class_prf, scores_of


def test_per_class_prf_lazy_model():
    y = np.array([0, 0, 0, 1, 1, 2])
    pred = np.zeros(6, int)                      # always class 0
    r = per_class_prf(y, pred, classes=range(3))
    assert np.allclose(r["recall"], [1, 0, 0])
    assert np.allclose(r["precision"], [0.5, 0, 0])
    assert np.isclose(r["f1"][0], 2 * 0.5 * 1 / 1.5)
    s = scores_of(y, pred, np.ones(6), np.ones(6))
    assert np.isclose(s["balanced_accuracy"], 1 / 3)
    assert np.isclose(s["macro_f1"], (2 / 3) / 3)


def test_areas_keep_training_paths():
    a = get_area()
    assert a.s1.as_posix().endswith("data/processed/s1") and a.suffix == ""
    g = get_area("great_belt")
    assert g.s1.as_posix().endswith("data/processed/great_belt/s1") and g.suffix == "_great_belt"


def test_cluster_draw_keeps_whole_groups():
    from no_ship_sherlock.evaluate import cluster_draw
    groups = np.array(["a", "a", "b", "b", "b", "c"])
    i = cluster_draw(np.random.default_rng(0), groups)
    for g in set(groups[i]):
        # every drawn group appears with all its members, a whole number of times
        assert np.sum(groups[i] == g) % np.sum(groups == g) == 0


def test_full_metric_suite_known_values():
    from no_ship_sherlock.evaluate import benjamini_hochberg, brier, ece, mcc, mcnemar_exact
    y = np.array([0, 1, 2, 3] * 5)
    assert np.isclose(mcc(y, y, 4), 1.0)
    assert abs(mcc(y, np.zeros_like(y), 4)) < 1e-9
    onehot = np.eye(4)[y]
    assert brier(y, onehot) == 0 and ece(y, onehot) == 0
    r = mcnemar_exact(np.array([True] * 10 + [False] * 2), np.array([False] * 10 + [True] * 2))
    assert r["a_right_b_wrong"] == 10 and r["p"] < 0.05
    assert list(benjamini_hochberg([0.001, 0.04, 0.5], q=0.1)) == [True, True, False]
