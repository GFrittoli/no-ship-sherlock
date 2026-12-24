import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from no_ship_sherlock.detect import match_ais
from no_ship_sherlock.doppler import KNOT
from no_ship_sherlock.doppler_match import (
    MatchParams, ais_state, fit_noise_model, match_ais_doppler, predict,
)

# Satellite flies due north (heading 0), radar looks east, 35 deg incidence.
R, V, THETA = 850_000.0, 7_600.0, 35.0
P = MatchParams(sigma_az0=20.0, sigma_rg0=20.0, sigma_lag_s=2.0)   # explicit, not the config


def _states(**cols):
    n = len(cols["x"])
    base = {"mmsi": np.arange(1, n + 1), "ship_type": ["Cargo"] * n, "length": [100.0] * n,
            "ve": [0.0] * n, "vn": [0.0] * n, "sog": [0.0] * n,
            "R": [R] * n, "V": [V] * n, "theta": [THETA] * n, "heading": [0.0] * n}
    return pd.DataFrame({**base, **cols})


def test_fast_ship_old_matcher_mispairs_new_one_does_not():
    # Ship 1 sails west (toward the radar) at 15 kn: v_r = -7.72 * sin 35 = -4.43 m/s,
    # so it is drawn R/V * 4.43 = 495 m north of its AIS position.
    # Ship 2 is moored 400 m north of ship 1 and too small to be detected.
    v = 15 * KNOT
    ships = _states(x=[0.0, 0.0], y=[0.0, 400.0], ve=[-v, 0.0], vn=[0.0, 0.0], sog=[15.0, 0.0])
    shift = R / V * v * np.sin(np.radians(THETA))
    dets = pd.DataFrame({"x": [0.0], "y": [shift]})

    old = match_ais(dets, ships, max_dist=1000)
    assert old["mmsi"].iloc[0] == 2          # nearest AIS: the wrong ship

    new = match_ais_doppler(dets, ships, P)
    assert new["mmsi"].iloc[0] == 1          # shifted prediction: the right ship
    assert new["pred_shift"].iloc[0] == pytest.approx(shift)
    assert new["match_resid"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_stationary_ship_is_not_shifted():
    ships = _states(x=[1000.0], y=[2000.0])
    pr = predict(ships, P)
    assert pr["shift_az"].iloc[0] == 0.0
    assert (pr["px"].iloc[0], pr["py"].iloc[0]) == pytest.approx((1000.0, 2000.0))
    out = match_ais_doppler(pd.DataFrame({"x": [1010.0], "y": [2005.0]}), ships, P)
    assert out["mmsi"].iloc[0] == 1


def test_missing_course_gets_an_along_track_gate():
    # Speed known (12 kn) but no course: the shift could be up to ~400 m either
    # way along the track, but there is no reason to move across it.
    ships = _states(x=[0.0], y=[0.0], ve=[np.nan], vn=[np.nan], sog=[12.0])
    pr = predict(ships, P)
    assert not pr["has_velocity"].iloc[0]
    assert np.sqrt(pr["s_aa"].iloc[0]) > 5 * np.sqrt(pr["s_rr"].iloc[0])
    along = match_ais_doppler(pd.DataFrame({"x": [0.0], "y": [-350.0]}), ships, P)
    across = match_ais_doppler(pd.DataFrame({"x": [350.0], "y": [0.0]}), ships, P)
    assert along["mmsi"].iloc[0] == 1
    assert np.isnan(across["mmsi"].iloc[0])


def test_gate_rejects_far_pairs_and_does_not_force_a_match():
    ships = _states(x=[0.0, 5000.0], y=[0.0, 0.0])
    dets = pd.DataFrame({"x": [10.0, 2000.0], "y": [0.0, 0.0]})
    out = match_ais_doppler(dets, ships, P)
    assert out["mmsi"].iloc[0] == 1
    assert np.isnan(out["mmsi"].iloc[1])     # 2 km from ship 1, 3 km from ship 2
    assert P.gate == pytest.approx(13.8155, abs=1e-3)


def test_ais_not_available_codes_give_no_velocity():
    to_map = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
    t0 = pd.Timestamp("2026-10-02 05:32:00", tz="UTC")
    track = pd.DataFrame({"timestamp": [t0, t0 + pd.Timedelta(seconds=20)],
                          "lat": [55.6, 55.6], "lon": [12.7, 12.7],
                          "sog": [8.0, 102.3], "cog": [360.0, 360.0]})
    st = ais_state(track, t0 + pd.Timedelta(seconds=10), to_map)
    assert np.isnan(st["ve"]) and np.isnan(st["cog"])
    assert st["sog"] == pytest.approx(8.0)   # the one valid speed is kept


def test_fit_recovers_known_noise_model():
    rng = np.random.default_rng(1)
    n = 400
    true = MatchParams(sigma_az0=20.0, sigma_rg0=15.0, bias_az=5.0, bias_rg=-10.0,
                       lag_s=3.5, sigma_lag_s=5.0, sigma_cog_deg=2.0, apply_lag=True)
    speed = rng.uniform(0, 8, n)
    course = rng.uniform(0, 360, n)
    st = _states(x=np.zeros(n), y=np.zeros(n), ve=speed * np.sin(np.radians(course)),
                 vn=speed * np.cos(np.radians(course)), sog=speed / KNOT)
    pr = predict(st, true)
    noise = np.array([rng.multivariate_normal([0, 0], [[a, c], [c, r]])
                      for a, r, c in zip(pr["s_aa"], pr["s_rr"], pr["s_ar"])])
    # noise is in (along, across); heading 0 means along = north, across = east.
    pairs = st.assign(dx=pr["px"] + noise[:, 1], dy=pr["py"] + noise[:, 0])
    fit, _ = fit_noise_model(pairs, MatchParams(sigma_cog_deg=2.0), {"sigma_cog_deg": 2.0})
    assert fit.lag_s == pytest.approx(3.5, abs=0.6)
    assert fit.bias_rg == pytest.approx(-10.0, abs=3.0)
    assert fit.sigma_az0 == pytest.approx(20.0, rel=0.2)
    assert fit.sigma_rg0 == pytest.approx(15.0, rel=0.2)
    assert fit.sigma_lag_s == pytest.approx(5.0, rel=0.3)
