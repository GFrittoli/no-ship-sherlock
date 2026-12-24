import numpy as np
import pandas as pd
import torch

from no_ship_sherlock.chips import class_index, cut_chip, normalise, scene_date, split_by_date, training_rows
from no_ship_sherlock.model import ShipNet, augment, class_weights


def test_class_index_groups_rare_types_into_other():
    assert class_index("Cargo") == 0
    assert class_index("Passenger") == 2
    assert class_index("Tug") == 3
    assert class_index(np.nan) == 3


def test_scene_date():
    assert scene_date("S1D_IW_GRDH_1SDV_20261002T053204_20261002T053229_004832") == "2026-10-02"


def test_training_rows_drops_unpaired_static_and_unknown_length():
    dets = pd.DataFrame({
        "scene": ["S1D_IW_GRDH_1SDV_20261002T053204_X"] * 4,
        "mmsi": [1.0, np.nan, 3.0, 4.0], "static": [False, False, True, False],
        "length": [100.0, 50.0, 80.0, 0.0], "ship_type": ["Tanker"] * 4,
    })
    rows = training_rows(dets)
    assert list(rows["mmsi"]) == [1.0]
    assert rows["cls"].iloc[0] == 1 and rows["date"].iloc[0] == "2026-10-02"


def test_cut_chip_centred_and_refuses_edges():
    db = np.zeros((100, 100), np.float32)
    db[50, 50] = 9
    chip = cut_chip(db, 50, 50, size=8)
    assert chip.shape == (8, 8) and chip[4, 4] == 9
    assert cut_chip(db, 2, 50, size=8) is None
    db[60, 60] = np.nan
    assert cut_chip(db, 60, 60, size=8) is None


def test_normalise_removes_sea_level():
    a = np.full((4, 4), 40.0, np.float32)
    b = a + 7  # a windier day: whole chip brighter
    assert np.allclose(normalise(a), normalise(b))


def test_split_by_date_holds_out_whole_dates():
    dates = np.array(["d1", "d2", "d1", "d3"])
    assert list(split_by_date(dates, ["d1"])) == [True, False, True, False]


def test_shipnet_output_shapes():
    scores, length = ShipNet(4)(torch.zeros(5, 1, 64, 64))
    assert scores.shape == (5, 4) and length.shape == (5,)


def test_augment_keeps_pixel_values():
    x = torch.arange(2 * 16, dtype=torch.float32).reshape(2, 1, 4, 4)
    out = augment(x)
    assert out.shape == x.shape
    for i in range(2):
        assert torch.equal(out[i].flatten().sort().values, x[i].flatten().sort().values)


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0, 0, 0, 1]), 3)
    assert w[1] > w[0] and w[2] == 0


def test_measure_blob_bar():
    from no_ship_sherlock.chips import measure_blob
    chip = np.zeros((64, 64), np.float32)
    chip[32, 22:42] = 30.0          # a 20-pixel horizontal bar, 1 pixel wide
    length, width = measure_blob(chip)
    assert abs(length - 200) < 15 and abs(width - 10) < 1


def test_normalise_absolute_keeps_brightness():
    from no_ship_sherlock.chips import normalise_absolute
    a = np.full((4, 4), -15.0, np.float32)
    assert np.allclose(normalise_absolute(a, "vv"), 0) and np.allclose(normalise_absolute(a + 10, "vv"), 1)


def test_shipnet_two_channels_and_scalars():
    net = ShipNet(4, in_ch=2, n_scalars=2)
    scores, length = net(torch.zeros(3, 2, 64, 64), torch.zeros(3, 2))
    assert scores.shape == (3, 4) and length.shape == (3,)
