"""Pair detections with AIS ships, allowing for the Doppler azimuth shift.

The old matcher (:func:`no_ship_sherlock.detect.match_ais`) pairs each detection with
the nearest AIS ship within 1 km. But a ship moving toward or away from the
radar is drawn up to ~500 m along the track from where it really is (see
:mod:`no_ship_sherlock.doppler`), so a fast ship can be closer to *another* ship's AIS
position than to its own, and get the wrong label.

This matcher instead, for every AIS ship:

1. takes its AIS position and velocity at the moment the radar imaged *it*
   (its own zero-Doppler azimuth time, not the scene's middle);
2. moves that position by the predicted shift ``-R v_r / V`` along the flight
   direction: the place where the ship should appear in the image;
3. describes how uncertain that prediction is with a 2x2 covariance in
   (along-track, across-track) metres: a base position noise, plus the error
   of v_r from AIS speed/course errors, plus the spread of the AIS time lag.

Each detection-ship pair then gets a cost = squared Mahalanobis distance
(how many "sigmas" apart, in an ellipse stretched along the track) plus a
penalty for vague predictions. Pairs beyond a chi-square gate are not allowed,
and the Hungarian algorithm picks the cheapest one-to-one pairing, where
"leave this detection unpaired" is always an option. The math is in
docs/methods.md §3; the noise parameters are fitted from data by
scripts/matching/calibrate_matcher.py and stored in configs/doppler_match.toml.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from no_ship_sherlock.doppler import KNOT, azimuth_unit, range_unit

GEOD = Geod(ellps="WGS84")
SOG_NOT_AVAILABLE = 102.2   # AIS sends 102.3 kn for "no speed"
COG_NOT_AVAILABLE = 360.0   # and 360 degrees for "no course"


@dataclass
class MatchParams:
    """Noise model and gate of the Doppler matcher (all fitted or documented).

    sigma_az0, sigma_rg0: position noise (m) along / across track for a ship
        whose velocity is known exactly (detector centroid + GPS + antenna offset).
    bias_az, bias_rg: mean offset (m) detection - predicted, along / across track.
    lag_s: mean AIS time lag (s): the ship is ``lag_s`` seconds of sailing
        ahead of its AIS position. Fitted; applied only if ``apply_lag``.
    sigma_lag_s: spread (s) of that lag from ship to ship.
    sigma_cog_deg, sigma_sog_kn: errors of the AIS course and speed.
    gate_prob: a pair is allowed if its Mahalanobis distance is inside this
        probability contour of the 2-D Gaussian (chi-square, 2 degrees of freedom).
    max_speed_kn: speed assumed for ships that send no speed at all.
    apply_lag: move AIS positions forward by ``lag_s`` (default off).
    """

    sigma_az0: float = 25.0
    sigma_rg0: float = 20.0
    bias_az: float = 0.0
    bias_rg: float = 0.0
    lag_s: float = 0.0
    sigma_lag_s: float = 2.0
    sigma_cog_deg: float = 3.0
    sigma_sog_kn: float = 0.1
    gate_prob: float = 0.999
    max_speed_kn: float = 30.0
    apply_lag: bool = False

    @property
    def gate(self) -> float:
        """Largest allowed squared Mahalanobis distance (13.8 for 99.9%)."""
        return float(chi2.ppf(self.gate_prob, df=2))

    @classmethod
    def from_toml(cls, path: str | Path) -> "MatchParams":
        with open(path, "rb") as fh:
            cfg = tomllib.load(fh)["match"]
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in names})

    def to_toml(self, path: str | Path, header: str = "") -> None:
        lines = [f"# {h}" for h in header.splitlines()] + ["", "[match]"]
        for k, v in asdict(self).items():
            lines.append(f"{k} = {str(v).lower() if isinstance(v, bool) else repr(v)}")
        Path(path).write_text("\n".join(lines) + "\n")


def _clean(r: pd.Series) -> tuple[float, float]:
    """(sog, cog) of one AIS report, NaN where AIS says 'not available'."""
    sog, cog = r["sog"], r["cog"]
    if pd.isna(sog) or sog >= SOG_NOT_AVAILABLE:
        sog = np.nan
    if pd.isna(cog) or cog >= COG_NOT_AVAILABLE:
        cog = np.nan
    return sog, cog


def ais_state(track: pd.DataFrame | None, when: pd.Timestamp, to_map: Transformer,
              max_gap: pd.Timedelta = pd.Timedelta(minutes=5)) -> dict | None:
    """Position (map metres) and velocity (map east/north, m/s) of one ship at ``when``.

    Linear interpolation between the last report before and the first after
    ``when`` (both within ``max_gap``), for the position and for the velocity
    *vector*. The velocity is NaN when neither report has both speed and
    course; ``sog`` is kept if at least one report has a speed.
    Returns None if the ship has no report on both sides.
    """
    if track is None or track.empty:
        return None
    before, after = track[track["timestamp"] <= when], track[track["timestamp"] >= when]
    if before.empty or after.empty:
        return None
    a, b = before.iloc[-1], after.iloc[0]
    if when - a["timestamp"] > max_gap or b["timestamp"] - when > max_gap:
        return None
    span = (b["timestamp"] - a["timestamp"]).total_seconds()
    f = 0.0 if span == 0 else (when - a["timestamp"]).total_seconds() / span
    lat = a["lat"] + f * (b["lat"] - a["lat"])
    lon = a["lon"] + f * (b["lon"] - a["lon"])
    x, y = to_map.transform(lon, lat)

    def vec(r):  # true-north speed/course -> velocity in the map grid
        sog, cog = _clean(r)
        if np.isnan(sog) or np.isnan(cog):
            return None
        lon2, lat2, _ = GEOD.fwd(lon, lat, cog, 100.0)   # 100 m along the course
        x2, y2 = to_map.transform(lon2, lat2)
        return sog * KNOT * (x2 - x) / 100.0, sog * KNOT * (y2 - y) / 100.0

    va, vb = vec(a), vec(b)
    va, vb = va or vb, vb or va
    if va is None:
        sogs = [s for s in (_clean(a)[0], _clean(b)[0]) if not np.isnan(s)]
        ve = vn = np.nan
        sog, cog = (float(np.mean(sogs)) if sogs else np.nan), np.nan
    else:
        ve, vn = va[0] + f * (vb[0] - va[0]), va[1] + f * (vb[1] - va[1])
        sog = float(np.hypot(ve, vn) / KNOT)
        cog = float(np.degrees(np.arctan2(ve, vn)) % 360)   # grid bearing
    return {"x": x, "y": y, "ve": ve, "vn": vn, "sog": sog, "cog": cog,
            "gap_s": min((when - a["timestamp"]).total_seconds(),
                         (b["timestamp"] - when).total_seconds())}


def ship_states(ships: pd.DataFrame, ais: pd.DataFrame, geom,
                max_gap: pd.Timedelta = pd.Timedelta(minutes=5)) -> pd.DataFrame:
    """State of every AIS ship at its own imaging time, with the local geometry.

    Args:
        ships: AIS ships at the scene's middle time (a labels CSV): mmsi, x, y,
            ship_type, length, sog.
        ais: That day's AIS reports (timestamp, mmsi, lat, lon, sog, cog).
        geom: :class:`no_ship_sherlock.s1_geometry.SceneGeometry` of the scene.

    The imaging time depends on where the ship is, and where it is depends on
    the time, so: look up the time at the mid-scene position, re-interpolate
    AIS at that time. One round is enough (a few seconds of sailing changes
    the imaging time by milliseconds).
    """
    if ships.empty:
        return pd.DataFrame()
    to_map = geom._to_map
    t0 = geom.at(ships["x"].values, ships["y"].values)["azimuth_time"]
    near = ais[ais["mmsi"].isin(ships["mmsi"])].sort_values("timestamp")
    tracks = dict(tuple(near.groupby("mmsi")))
    rows = []
    for (_, s), when in zip(ships.iterrows(), t0):
        st = None if pd.isna(when) else ais_state(tracks.get(s["mmsi"]), when, to_map, max_gap)
        if st is None:   # no track around this time: mid-time position, no velocity
            st = {"x": s["x"], "y": s["y"], "ve": np.nan, "vn": np.nan,
                  "sog": s.get("sog", np.nan), "cog": np.nan, "gap_s": s.get("gap_s", np.nan)}
        rows.append({"mmsi": s["mmsi"], "ship_type": s["ship_type"], "length": s["length"],
                     "azimuth_time": when, **st})
    out = pd.DataFrame(rows)
    g = geom.at(out["x"].values, out["y"].values)
    out["R"], out["V"] = g["slant_range"].values, geom.sat_speed
    out["theta"], out["heading"] = g["incidence"].values, g["heading"].values
    return out[np.isfinite(out["R"]) & np.isfinite(out["heading"])].reset_index(drop=True)


def predict(states: pd.DataFrame, p: MatchParams) -> pd.DataFrame:
    """Where each ship should appear in the image, and how uncertain that is.

    Returns px, py (map m), shift_az (Doppler part, m along the flight
    direction), the unit vectors (ae, an) along track and (re, rn) across,
    and the covariance s_aa, s_rr, s_ar (m^2) in (along, across) coordinates.
    """
    s = states
    ae, an = azimuth_unit(s["heading"].values)
    re, rn = range_unit(s["heading"].values)
    has_v = np.isfinite(s["ve"].values) & np.isfinite(s["vn"].values)
    ve, vn = np.where(has_v, s["ve"], 0.0), np.where(has_v, s["vn"], 0.0)
    v_az, v_rg = ve * ae + vn * an, ve * re + vn * rn
    sin_t = np.sin(np.radians(s["theta"].values))
    k = s["R"].values / s["V"].values                       # m of shift per m/s of v_r
    shift = -k * v_rg * sin_t                               # -R v_r / V

    lag = p.lag_s if p.apply_lag else 0.0
    # Lag not corrected -> its whole size counts as uncertainty.
    var_lag = p.sigma_lag_s**2 + (0.0 if p.apply_lag else p.lag_s**2)
    d_az = shift + p.bias_az + lag * v_az
    d_rg = p.bias_rg + lag * v_rg

    # Error of v_r from AIS speed and course errors (docs/methods.md §3).
    speed = np.hypot(ve, vn)
    cos2 = np.where(speed > 0, (v_rg / np.where(speed > 0, speed, 1.0))**2, 1.0)
    var_vr = sin_t**2 * (cos2 * (p.sigma_sog_kn * KNOT)**2
                         + v_az**2 * np.radians(p.sigma_cog_deg)**2)
    s_aa = p.sigma_az0**2 + k**2 * var_vr + var_lag * v_az**2
    s_rr = p.sigma_rg0**2 + var_lag * v_rg**2
    s_ar = var_lag * v_az * v_rg

    # No velocity: the shift could be anything up to the largest plausible one.
    # Treat it as uniform on [-a, a] (variance a^2 / 3), centred on no shift.
    sog = s["sog"].values.astype(float)
    vmax = np.where(np.isfinite(sog), sog, p.max_speed_kn) * KNOT
    a = k * vmax * sin_t
    s_aa = np.where(has_v, s_aa, p.sigma_az0**2 + a**2 / 3 + var_lag * vmax**2)
    s_rr = np.where(has_v, s_rr, p.sigma_rg0**2 + var_lag * vmax**2)
    s_ar = np.where(has_v, s_ar, 0.0)
    d_az, d_rg = np.where(has_v, d_az, p.bias_az), np.where(has_v, d_rg, p.bias_rg)

    return pd.DataFrame({
        "px": s["x"].values + d_az * ae + d_rg * re,
        "py": s["y"].values + d_az * an + d_rg * rn,
        "shift_az": np.where(has_v, shift, 0.0), "has_velocity": has_v,
        "ae": ae, "an": an, "re": re, "rn": rn,
        "s_aa": s_aa, "s_rr": s_rr, "s_ar": s_ar,
    }, index=s.index)


def mahalanobis2(dx: np.ndarray, dy: np.ndarray, pr: pd.DataFrame) -> np.ndarray:
    """Squared Mahalanobis distance of map offsets (detection - predicted).

    ``dx, dy`` have one column per ship (row of ``pr``); broadcasting does the rest.
    """
    ae, an, re, rn = (pr[c].values for c in ("ae", "an", "re", "rn"))
    a = dx * ae + dy * an                     # along-track part
    b = dx * re + dy * rn                     # across-track part
    s_aa, s_rr, s_ar = pr["s_aa"].values, pr["s_rr"].values, pr["s_ar"].values
    det = s_aa * s_rr - s_ar**2
    return (s_rr * a**2 - 2 * s_ar * a * b + s_aa * b**2) / det


def match_ais_doppler(dets: pd.DataFrame, states: pd.DataFrame, p: MatchParams) -> pd.DataFrame:
    """Pair detections with AIS ships one-to-one, Doppler shift included.

    Args:
        dets: Detections with x, y (map metres).
        states: Output of :func:`ship_states`.
        p: Noise model and gate.

    Returns ``dets`` with extra columns: mmsi, ship_type, length, sog,
    match_dist (m, detection to the ship's AIS position, unshifted),
    match_resid (m, detection to the *predicted* position), match_d2
    (squared Mahalanobis distance), pred_shift (predicted Doppler shift, m).
    """
    out = dets.copy()
    for col in ("mmsi", "ship_type", "length", "sog", "match_dist", "match_resid",
                "match_d2", "pred_shift"):
        out[col] = np.nan
    out["ship_type"] = out["ship_type"].astype(object)
    if dets.empty or states.empty:
        return out
    pr = predict(states, p)
    dx = dets["x"].values[:, None] - pr["px"].values[None, :]
    dy = dets["y"].values[:, None] - pr["py"].values[None, :]
    d2 = mahalanobis2(dx, dy, pr)
    # Cost = -2 log-likelihood ratio against a ship with the base noise only:
    # vague predictions (no course, fast ship) pay for their bigger ellipse.
    logdet = np.log((pr["s_aa"] * pr["s_rr"] - pr["s_ar"]**2).values
                    / (p.sigma_az0**2 * p.sigma_rg0**2))
    cost = d2 + logdet[None, :]
    big = 1e9
    cost = np.where(d2 <= p.gate, cost, big)
    # One "stay unpaired" column per detection, costing the gate: a detection is
    # left alone rather than forced onto a pair worse than the gate.
    n = len(dets)
    dummy = np.full((n, n), big)
    np.fill_diagonal(dummy, p.gate)
    rows, cols = linear_sum_assignment(np.hstack([cost, dummy]))
    for r, c in zip(rows, cols):
        if c >= len(states) or cost[r, c] >= big:
            continue
        s = states.iloc[c]
        out.loc[out.index[r], ["mmsi", "ship_type", "length", "sog", "match_dist",
                               "match_resid", "match_d2", "pred_shift"]] = [
            s["mmsi"], s["ship_type"], s["length"], s["sog"],
            float(np.hypot(dets["x"].iloc[r] - s["x"], dets["y"].iloc[r] - s["y"])),
            float(np.hypot(dx[r, c], dy[r, c])), float(d2[r, c]), float(pr["shift_az"].iloc[c])]
    return out


# ---------------------------------------------------------------- calibration

_FREE = ("bias_az", "bias_rg", "lag_s", "sigma_az0", "sigma_rg0", "sigma_lag_s", "sigma_cog_deg")
_LOG = {"sigma_az0", "sigma_rg0", "sigma_lag_s", "sigma_cog_deg"}   # fitted as log (stay > 0)


def neg_log_likelihood(pairs: pd.DataFrame, p: MatchParams) -> float:
    """-log L of the observed offsets of *correct* pairs under the noise model.

    ``pairs`` needs dx, dy (detection - AIS, map m), ve, vn, heading, theta,
    R, V, sog: e.g. the inliers of data/processed/doppler_check.csv.
    """
    st = pairs.assign(x=0.0, y=0.0)
    pr = predict(st, p)
    d2 = mahalanobis2(pairs["dx"].values - pr["px"].values,
                      pairs["dy"].values - pr["py"].values, pr)
    logdet = np.log(pr["s_aa"] * pr["s_rr"] - pr["s_ar"]**2).values
    return float(0.5 * np.sum(d2 + logdet + 2 * np.log(2 * np.pi)))


def fit_noise_model(pairs: pd.DataFrame, base: MatchParams | None = None,
                    fix: dict | None = None) -> tuple[MatchParams, float]:
    """Maximum-likelihood fit of biases, lag and noise sigmas to correct pairs.

    ``fix`` holds parameters to keep at a given value (e.g. {"lag_s": 0.0}
    for the no-lag model of the likelihood-ratio test). The fit uses the lag
    as a free mean (apply_lag=True); whether the *matcher* applies it is a
    separate choice. Returns the fitted parameters and the minimum -log L.
    """
    from scipy.optimize import minimize

    base = base or MatchParams()
    fix = fix or {}
    free = [n for n in _FREE if n not in fix]

    def unpack(z):
        vals = {n: (np.exp(np.clip(v, -8, 8)) if n in _LOG else v) for n, v in zip(free, z)}
        return MatchParams(**{**asdict(base), **fix, **vals, "apply_lag": True})

    z0 = [np.log(getattr(base, n)) if n in _LOG else getattr(base, n) for n in free]
    # Nelder-Mead can stall in 6-7 dimensions: restart from the best point
    # until -log L stops improving.
    best = None
    for _ in range(10):
        res = minimize(lambda z: neg_log_likelihood(pairs, unpack(z)), z0, method="Nelder-Mead",
                       options={"maxiter": 20000, "xatol": 1e-4, "fatol": 1e-6})
        if best is not None and best.fun - res.fun < 1e-3:
            break
        best, z0 = res, res.x
    best = res if res.fun < best.fun else best
    return unpack(best.x), float(best.fun)
