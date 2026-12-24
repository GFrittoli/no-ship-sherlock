import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

from no_ship_sherlock.detect import cfar, group_detections, match_ais, otsu_threshold, sea_mask

RNG = np.random.default_rng(0)


def _scene():
    """400x400 px fake image: left 100 px land (bright), sea with 2 ships."""
    db = 40 + 2 * RNG.standard_normal((400, 400))   # sea ~40 dB with speckle
    db[:, :100] = 55 + 3 * RNG.standard_normal((400, 100))  # land
    db[200:204, 250:262] = 70   # ship 1: 4 x 12 px
    db[300:302, 320:323] = 68   # ship 2: small
    return db


def test_otsu_splits_two_groups():
    values = np.concatenate([RNG.normal(40, 1, 1000), RNG.normal(55, 1, 1000)])
    assert 44 < otsu_threshold(values) < 51


def test_sea_mask_excludes_land_and_coast():
    sea = sea_mask(_scene(), coast_buffer=20, min_water_px=1000)
    assert not sea[:, :110].any()       # land + buffer
    assert sea[200, 300]                 # open sea


def test_cfar_finds_both_ships_and_little_else():
    db = _scene()
    hits = cfar(10 ** (db / 10), sea_mask(db, min_water_px=1000), guard=21, background=61, k=5)
    assert hits[201, 255] and hits[300, 321]
    dets = group_detections(hits, db, from_origin(0, 4000, 10, 10))
    assert len(dets) == 2
    big = dets.sort_values("n_pixels").iloc[-1]
    assert big["length_px"] == 12
    assert big["row"] == pytest.approx(201.5, abs=0.5)


def test_match_ais_one_to_one_with_distance_limit():
    dets = pd.DataFrame({"x": [0.0, 100.0, 5000.0], "y": [0.0, 0.0, 0.0]})
    ships = pd.DataFrame({"x": [50.0, 400.0], "y": [0.0, 0.0], "mmsi": [1, 2],
                          "ship_type": ["Cargo", "Tanker"], "length": [100, 200],
                          "sog": [10, 12]})
    out = match_ais(dets, ships, max_dist=1000)
    # Optimal assignment: det0->ship1 (50 m) + det1->ship2 (300 m) = 350 m,
    # better than det1->ship1 (50 m) + det0->ship2 (400 m) = 450 m.
    assert out["mmsi"].tolist()[:2] == [1, 2]
    assert np.isnan(out["mmsi"].iloc[2])   # 5 km away: unmatched


def test_median_composite_removes_a_ship_seen_once(tmp_path):
    import rasterio

    paths = []
    for i in range(3):
        a = np.full((20, 20), 40.0, dtype="float32")
        if i == 0:
            a[5, 5] = 70.0          # a ship present on one date only
        p = tmp_path / f"s{i}.tif"
        with rasterio.open(p, "w", driver="GTiff", width=20, height=20, count=1,
                           dtype="float32", transform=from_origin(0, 200, 10, 10)) as dst:
            dst.write(a, 1)
        paths.append(p)
    from no_ship_sherlock.detect import median_composite

    comp = median_composite(paths, block_rows=7)   # strips that don't divide 20
    assert comp.shape == (20, 20)
    assert comp[5, 5] == 40.0
