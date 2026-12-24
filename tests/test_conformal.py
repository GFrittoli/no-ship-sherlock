import numpy as np

from no_ship_sherlock.conformal import (calibrate_length, calibrate_sets, class_scores,
                                   conformal_quantile, length_interval, prediction_sets)


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 10, dtype=float)          # 9 scores, alpha 0.1 -> ceil(10*0.9)=9th
    assert conformal_quantile(s, 0.1) == 9.0
    assert conformal_quantile(s, 0.5) == 5.0   # ceil(10*0.5)=5th
    assert conformal_quantile(s[:3], 0.1) == np.inf


def test_sets_contain_confident_class_and_grow_when_unsure():
    probs = np.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.35, 0.15, 0.1]])
    sets = prediction_sets(probs, 0.7)          # keep classes with p >= 0.3
    assert sets[0].tolist() == [True, False, False, False]
    assert sets[1].tolist() == [True, True, False, False]


def test_coverage_holds_on_exchangeable_data():
    rng = np.random.default_rng(0)
    def draw(n):
        y = rng.integers(0, 4, n)
        logits = rng.normal(0, 1, (n, 4)); logits[np.arange(n), y] += 1.0
        p = np.exp(logits); return p / p.sum(1, keepdims=True), y
    pc, yc = draw(2000); pt, yt = draw(5000)
    q = calibrate_sets(pc, yc, 0.1)
    cover = prediction_sets(pt, q)[np.arange(len(yt)), yt].mean()
    assert 0.88 < cover < 0.93
    qc = calibrate_sets(pc, yc, 0.1, per_class=True)
    assert qc.shape == (4,)
    assert np.allclose(class_scores(pc[:2], yc[:2]), 1 - pc[[0, 1], yc[:2]])


def test_length_interval_factor():
    q = calibrate_length(np.array([100., 100, 100]), np.array([50., 100, 200]), 0.25)
    lo, hi = length_interval(np.array([100.0]), q)
    assert np.isclose(hi[0] / 100, 2.0) and np.isclose(lo[0], 50.0)


def test_dark_explain_flags():
    import pandas as pd
    from no_ship_sherlock.dark import ambiguity_offsets, explain, first_reason
    assert np.isclose(ambiguity_offsets(6700.0, -2300.0, [1700.0])[0], 6700 * 1700 / 2300)
    others = pd.DataFrame({"x": [0.0, 5000.0, 20000.0], "y": [0.0, 0.0, 20000.0],
                           "peak_db": [70.0, 50.0, 50.0], "n_pixels": [100, 10, 10]})
    cands = others.iloc[[1, 2]]
    # heading 90 deg: flight direction = east, so (5000, 0) is 5 km along track from the bright ship
    f = explain(cands, others, np.empty((0, 2)), 90.0, np.array([5000.0]), (-50000, -50000, 50000, 50000))
    assert f.loc[1, "ambiguity"] and not f.loc[2, "ambiguity"]
    assert first_reason(f).tolist() == ["ambiguity", "dark candidate"]
