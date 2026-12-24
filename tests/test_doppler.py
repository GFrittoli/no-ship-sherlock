import numpy as np
import pytest

from no_ship_sherlock.doppler import (
    KNOT, azimuth_shift_from_fm_rate, azimuth_unit, decompose_offset,
    predicted_azimuth_shift, radial_velocity, radial_velocity_from_shift, range_unit,
    ship_velocity, slant_range,
)

R, V = 850_000.0, 7_600.0   # typical Sentinel-1 slant range and speed


def test_unit_vectors_right_looking():
    # Flying due north, a right-looking radar looks east.
    assert np.allclose(azimuth_unit(0.0), (0.0, 1.0))
    assert np.allclose(range_unit(0.0), (1.0, 0.0), atol=1e-12)
    # Descending pass, flying south: far range is to the west.
    assert np.allclose(range_unit(180.0), (-1.0, 0.0), atol=1e-12)


def test_ship_velocity_from_sog_cog():
    ve, vn = ship_velocity(10.0, 90.0)
    assert ve == pytest.approx(10 * KNOT)
    assert vn == pytest.approx(0.0, abs=1e-12)


def test_synthetic_geometry_known_answer():
    # Satellite flies north (heading 0), looks east, incidence 30 deg.
    # A ship sailing due west (toward the radar) at 1 m/s on the ground
    # has v_r = -1 * sin(30) = -0.5 m/s and is pushed forward (north)
    # by R/V * 0.5 = 55.9 m.
    vr = radial_velocity(-1.0, 0.0, heading_deg=0.0, incidence_deg=30.0)
    assert vr == pytest.approx(-0.5)
    assert predicted_azimuth_shift(vr, R, V) == pytest.approx(0.5 * R / V)
    assert predicted_azimuth_shift(vr, R, V) > 0


def test_round_trip_predict_invert():
    vr = np.linspace(-6, 6, 13)
    dx = predicted_azimuth_shift(vr, R, V)
    assert np.allclose(radial_velocity_from_shift(dx, R, V), vr)


def test_stationary_ship_gives_zero_shift():
    ve, vn = ship_velocity(0.0, 123.0)
    vr = radial_velocity(ve, vn, heading_deg=-166.0, incidence_deg=35.0)
    assert vr == pytest.approx(0.0, abs=1e-12)
    assert predicted_azimuth_shift(vr, R, V) == pytest.approx(0.0, abs=1e-9)


def test_motion_along_azimuth_has_no_radial_velocity():
    heading = -166.7
    ve, vn = ship_velocity(15.0, heading)           # sailing parallel to the track
    assert radial_velocity(ve, vn, heading, 35.0) == pytest.approx(0.0, abs=1e-12)


def test_decompose_offset():
    # Heading north: an offset east is pure range, north is pure azimuth.
    az, rg = decompose_offset(np.array([3.0, 0.0]), np.array([0.0, 4.0]), 0.0)
    assert np.allclose(az, [0.0, 4.0], atol=1e-12)
    assert np.allclose(rg, [3.0, 0.0], atol=1e-12)
    # Length is preserved for any heading (it is a rotation).
    az, rg = decompose_offset(30.0, -40.0, -166.7)
    assert np.hypot(az, rg) == pytest.approx(50.0)


def test_fm_rate_form_equals_r_over_v():
    # With fm_rate = -2 V_eff^2 / (lambda R) and V_eff^2 = V * Vg,
    # Vg * f_D / |fm_rate| reduces to -R v_r / V exactly.
    lam, vg = 0.0555, 6_770.0
    fm = -2 * V * vg / (lam * R)
    vr = -2.3
    assert azimuth_shift_from_fm_rate(vr, lam, fm, vg) == pytest.approx(
        predicted_azimuth_shift(vr, R, V))


def test_slant_range():
    assert slant_range(2 * R / 299_792_458.0) == pytest.approx(R)
