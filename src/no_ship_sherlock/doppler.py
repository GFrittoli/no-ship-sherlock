"""Moving ships are displaced along-track in SAR images: predict and invert it.

A SAR processor places every echo at the along-track (azimuth) position where
its Doppler frequency is zero. A ship that moves toward or away from the radar
adds its own Doppler shift, so it is drawn at the wrong azimuth:

    dx_az = -(R / V) * v_r

with R the slant range (m), V the satellite speed (m/s) and v_r the ship's
**line-of-sight (radial) velocity**, positive when the range *increases*
(ship moving away from the radar). ``dx_az`` is measured along the flight
direction: a ship moving *toward* the radar (v_r < 0) is pushed *forward*,
in the direction the satellite flies. The derivation is in docs/methods.md §3.

All angles are in degrees, clockwise from north (a "bearing"). Vectors are
(east, north) pairs in metres or m/s, in whatever map frame the bearings use
(true north, or the UTM grid north if bearings were converted to it).
Every function works on scalars and on NumPy arrays alike.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0          # speed of light (m/s)
KNOT = 1852.0 / 3600.0     # 1 knot in m/s (one nautical mile per hour)


def _unit(bearing_deg):
    """(east, north) unit vector pointing along a bearing."""
    b = np.radians(bearing_deg)
    return np.sin(b), np.cos(b)


def azimuth_unit(heading_deg):
    """Unit vector of the satellite's flight direction on the ground."""
    return _unit(heading_deg)


def range_unit(heading_deg, right_looking: bool = True):
    """Unit vector pointing away from the radar on the ground (ground range).

    Sentinel-1 looks to the right of its track, so far range is 90 degrees
    clockwise from the heading.
    """
    return _unit(np.asarray(heading_deg) + (90.0 if right_looking else -90.0))


def ship_velocity(sog_kn, cog_deg):
    """Ship ground velocity (east, north) in m/s from AIS speed and course."""
    speed = np.asarray(sog_kn, dtype=float) * KNOT
    e, n = _unit(cog_deg)
    return speed * e, speed * n


def radial_velocity(v_east, v_north, heading_deg, incidence_deg, right_looking: bool = True):
    """Line-of-sight velocity (m/s), positive = moving away from the radar.

    Only the ground-range part of the ship's velocity changes the distance to
    the radar, and only its projection on the slanted look direction counts:
    ``v_r = (v . range_unit) * sin(incidence)``.
    """
    re, rn = range_unit(heading_deg, right_looking)
    v_ground_range = np.asarray(v_east) * re + np.asarray(v_north) * rn
    return v_ground_range * np.sin(np.radians(incidence_deg))


def slant_range(two_way_time_s):
    """Satellite-to-target distance (m) from the two-way travel time of the pulse."""
    return C * np.asarray(two_way_time_s) / 2.0


def predicted_azimuth_shift(v_r, slant_range_m, sat_speed):
    """Along-track displacement (m, + = along the flight direction)."""
    return -np.asarray(slant_range_m) * np.asarray(v_r) / np.asarray(sat_speed)


def radial_velocity_from_shift(dx_az, slant_range_m, sat_speed):
    """Inverse of :func:`predicted_azimuth_shift`: v_r (m/s) from an observed shift."""
    return -np.asarray(dx_az) * np.asarray(sat_speed) / np.asarray(slant_range_m)


def doppler_shift(v_r, wavelength):
    """Extra Doppler frequency (Hz) of a target with radial velocity v_r.

    Range shrinking (v_r < 0) means a higher frequency: ``f_D = -2 v_r / lambda``.
    """
    return -2.0 * np.asarray(v_r) / wavelength


def azimuth_shift_from_fm_rate(v_r, wavelength, fm_rate, ground_speed):
    """Same displacement as :func:`predicted_azimuth_shift`, from processor parameters.

    The Doppler of a point target sweeps linearly in time with rate ``fm_rate``
    (Hz/s, negative for Sentinel-1). Extra Doppler f_D moves the zero crossing
    by ``dt = f_D / |fm_rate|`` seconds, i.e. ``ground_speed * dt`` metres.
    """
    return np.asarray(ground_speed) * doppler_shift(v_r, wavelength) / np.abs(fm_rate)


def decompose_offset(dx_east, dy_north, heading_deg, right_looking: bool = True):
    """Split a map offset (m) into (along-azimuth, along-ground-range) parts."""
    ae, an = azimuth_unit(heading_deg)
    re, rn = range_unit(heading_deg, right_looking)
    dx_east, dy_north = np.asarray(dx_east), np.asarray(dy_north)
    return dx_east * ae + dy_north * an, dx_east * re + dy_north * rn
