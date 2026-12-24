"""Dark vessels: objects the radar sees at sea that no AIS ship explains.

Not every detection without an AIS partner is a dark ship. Before calling
something "dark" we rule out the usual look-alikes, one test each
(docs/methods.md §9):

    fragment    a piece of a nearby, brighter detected ship (sidelobe, wake,
                superstructure split off by the detector)
    ambiguity   a radar "ghost": a faint copy of a bright ship displaced along
                the flight direction by ground_speed * PRF / |FM rate| (~4-6 km)
    ais_nearby  an AIS ship that is close but was not paired (outside the
                matcher's gate, e.g. a stale or wrong AIS position)
    edge        within `edge_m` of the image border: the AIS box ends there, so a
                ship just outside it has no AIS in our files
    weak        too small or faint to be a confident ship (likely sea clutter)

Whatever survives every test is a "dark candidate".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from no_ship_sherlock.doppler import azimuth_unit, range_unit

REASONS = ["fragment", "ambiguity", "ais_nearby", "edge", "weak"]


def ambiguity_offsets(ground_speed, fm_rate, prfs) -> np.ndarray:
    """Along-track distance (m) of the first azimuth ambiguity, for each PRF."""
    return np.abs(np.asarray(ground_speed)) * np.asarray(prfs) / np.abs(fm_rate)


def explain(cands: pd.DataFrame, others: pd.DataFrame, ais_xy: np.ndarray, heading_deg: float,
            amb_m: np.ndarray, bounds: tuple[float, float, float, float], *,
            frag_m: float = 300.0, amb_tol_m: float = 400.0, amb_range_tol_m: float = 300.0,
            amb_db: float = 10.0, ais_m: float = 1500.0, edge_m: float = 1000.0,
            min_pixels: int = 8, min_contrast_db: float = 0.0) -> pd.DataFrame:
    """One True/False column per reason, for every candidate detection.

    cands:   detections to explain (x, y, peak_db, n_pixels; map metres).
    others:  all detections of the same image (the possible "parents").
    ais_xy:  (M, 2) positions of AIS ships NOT paired with any detection.
    heading_deg: flight direction in the map frame; amb_m: ambiguity distances.
    bounds:  (x_min, y_min, x_max, y_max) of the image.
    """
    ax, ay = azimuth_unit(heading_deg)
    rx, ry = range_unit(heading_deg)
    out = pd.DataFrame(index=cands.index)
    for col in REASONS:
        out[col] = False
    out["parent_az_offset"] = np.nan
    ox, oy, opk = others["x"].to_numpy(), others["y"].to_numpy(), others["peak_db"].to_numpy()
    for i, c in cands.iterrows():
        dx, dy = c["x"] - ox, c["y"] - oy
        d = np.hypot(dx, dy)
        brighter = opk > c["peak_db"]
        out.at[i, "fragment"] = bool(np.any(brighter & (d > 1) & (d < frag_m)))
        az, rg = dx * ax + dy * ay, dx * rx + dy * ry
        much_brighter = opk >= c["peak_db"] + amb_db
        near_amb = np.zeros(len(ox), bool)
        for a in np.atleast_1d(amb_m):
            near_amb |= (np.abs(np.abs(az) - a) < amb_tol_m) & (np.abs(rg) < amb_range_tol_m)
        hit = much_brighter & near_amb
        out.at[i, "ambiguity"] = bool(hit.any())
        if hit.any():
            out.at[i, "parent_az_offset"] = float(az[hit][np.argmax(opk[hit])])
        if len(ais_xy):
            out.at[i, "ais_nearby"] = bool(np.min(np.hypot(c["x"] - ais_xy[:, 0],
                                                           c["y"] - ais_xy[:, 1])) < ais_m)
        x0, y0, x1, y1 = bounds
        out.at[i, "edge"] = bool(min(c["x"] - x0, x1 - c["x"], c["y"] - y0, y1 - c["y"]) < edge_m)
        out.at[i, "weak"] = bool(c["n_pixels"] < min_pixels)
    out["dark_candidate"] = ~out[REASONS].any(axis=1)
    return out


def first_reason(flags: pd.DataFrame) -> pd.Series:
    """The first reason (in REASONS order) that explains each detection, or 'dark candidate'."""
    r = pd.Series("dark candidate", index=flags.index)
    for col in reversed(REASONS):
        r[flags[col]] = col
    return r
