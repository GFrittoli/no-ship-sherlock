import pandas as pd

from no_ship_sherlock.static_clutter import flag_static


def test_turbine_seen_in_every_scene_is_static_ship_is_not():
    rows = []
    for i, scene in enumerate(["a", "b", "c", "d"]):
        rows.append({"scene": scene, "x": 1000.0 + i * 5, "y": 2000.0})   # turbine, jitters 5 m
        rows.append({"scene": scene, "x": 5000.0 + i * 800, "y": 9000.0})  # ship, moves 800 m
    dets = pd.DataFrame(rows)
    static = flag_static(dets, radius=60, min_scenes=3)
    assert static[dets["x"] < 2000].all()        # turbine flagged in all 4 scenes
    assert not static[dets["x"] >= 5000].any()   # ship never flagged


def test_two_detections_in_same_scene_do_not_count_twice():
    dets = pd.DataFrame({"scene": ["a", "a", "a"], "x": [0.0, 10.0, 20.0], "y": [0.0, 0.0, 0.0]})
    assert not flag_static(dets, radius=60, min_scenes=2).any()
