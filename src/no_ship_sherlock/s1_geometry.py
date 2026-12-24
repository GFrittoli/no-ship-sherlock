"""Read the acquisition geometry of a Sentinel-1 GRD scene from its annotation XML.

Every SAFE product carries, per polarisation, an annotation file with

- the **orbit state vectors**: satellite position and velocity (Earth-fixed,
  metres and m/s) every 10 s around the acquisition;
- the **geolocation grid**: ~200 tie points, each with lat/lon, the azimuth
  time (when the satellite was abeam), the slant-range time (two-way pulse
  travel time) and the incidence angle;
- radar frequency, platform heading, azimuth FM rate, pixel spacing...

The file is read straight from the zip (nothing is extracted).
:class:`SceneGeometry` interpolates the grid at any map position, and gives
the local flight direction there, measured in the same UTM frame as the image.
"""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator

from no_ship_sherlock.doppler import C


def load_annotation(safe_zip: str | Path, pol: str = "vv") -> ET.Element:
    """Parsed annotation XML of one polarisation, read from inside the zip."""
    with zipfile.ZipFile(safe_zip) as zf:
        hits = [n for n in zf.namelist()
                if "/annotation/s1" in n and f"-{pol.lower()}-" in n and n.endswith(".xml")]
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one {pol} annotation in {safe_zip}, got {hits}")
        return ET.fromstring(zf.read(hits[0]))


def _time(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _seconds(times, ref: pd.Timestamp) -> np.ndarray:
    return np.array([(t - ref).total_seconds() for t in times])


def orbit_state_vectors(root: ET.Element) -> pd.DataFrame:
    """time, x, y, z (m) and vx, vy, vz (m/s) of every orbit record."""
    rows = []
    for o in root.findall("generalAnnotation/orbitList/orbit"):
        rows.append({"time": _time(o.findtext("time")),
                     **{k: float(o.findtext(f"position/{k}")) for k in "xyz"},
                     **{f"v{k}": float(o.findtext(f"velocity/{k}")) for k in "xyz"}})
    return pd.DataFrame(rows)


def satellite_speed(root: ET.Element, when: pd.Timestamp) -> float:
    """|V| (m/s) at ``when``: each velocity component interpolated linearly."""
    orb = orbit_state_vectors(root)
    t = _seconds(orb["time"], when)
    v = [np.interp(0.0, t, orb[c]) for c in ("vx", "vy", "vz")]
    return float(np.linalg.norm(v))


def geolocation_grid(root: ET.Element) -> pd.DataFrame:
    """Tie points: azimuth_time, slant_range_time, line, pixel, lat, lon, incidence."""
    rows = []
    for g in root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint"):
        rows.append({"azimuth_time": _time(g.findtext("azimuthTime")),
                     "slant_range_time": float(g.findtext("slantRangeTime")),
                     "line": int(g.findtext("line")), "pixel": int(g.findtext("pixel")),
                     "lat": float(g.findtext("latitude")), "lon": float(g.findtext("longitude")),
                     "incidence": float(g.findtext("incidenceAngle"))})
    return pd.DataFrame(rows)


def azimuth_fm_rate(root: ET.Element, when: pd.Timestamp, slant_range_time) -> np.ndarray:
    """Azimuth FM rate (Hz/s) from the record nearest in time to ``when``.

    Each record is a polynomial in (slant_range_time - t0).
    """
    recs = root.findall("generalAnnotation/azimuthFmRateList/azimuthFmRate")
    best = min(recs, key=lambda r: abs((_time(r.findtext("azimuthTime")) - when).total_seconds()))
    t0 = float(best.findtext("t0"))
    coeffs = [float(c) for c in best.findtext("azimuthFmRatePolynomial").split()]
    dt = np.asarray(slant_range_time) - t0
    return sum(c * dt**i for i, c in enumerate(coeffs))


class SceneGeometry:
    """Acquisition geometry of one scene, queried at map (UTM) positions.

    Args:
        safe_zip: The downloaded ``*.SAFE.zip``.
        crs: Map projection of the positions you will query (the image's).
    """

    def __init__(self, safe_zip: str | Path, crs="EPSG:32633", pol: str = "vv"):
        root = load_annotation(safe_zip, pol)
        info = "generalAnnotation/productInformation/"
        self.pass_direction = root.findtext(info + "pass")
        self.platform_heading = float(root.findtext(info + "platformHeading"))
        self.wavelength = C / float(root.findtext(info + "radarFrequency"))
        self.grid = geolocation_grid(root)
        self.t_ref = self.grid["azimuth_time"].min()
        self.mid_time = self.t_ref + (self.grid["azimuth_time"].max() - self.t_ref) / 2
        self.sat_speed = satellite_speed(root, self.mid_time)
        self._root = root
        self._to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = self._to_map.transform(self.grid["lon"].values, self.grid["lat"].values)
        pts = np.column_stack([x, y])
        values = np.column_stack([
            _seconds(self.grid["azimuth_time"], self.t_ref),
            self.grid["slant_range_time"].values,
            self.grid["incidence"].values,
        ])
        self._interp = LinearNDInterpolator(pts, values)

    def at(self, x, y, step: float = 500.0) -> pd.DataFrame:
        """Geometry at map positions ``x, y`` (arrays, metres).

        Returns azimuth_time (UTC), slant_range_time (s), slant_range (m),
        incidence (deg), heading (deg, flight direction in the *map* frame),
        range_bearing (deg, direction of increasing range in the map frame),
        ground_speed (m/s, how fast the zero-Doppler line sweeps the ground),
        fm_rate (Hz/s).

        The flight direction is the direction in which the azimuth time grows
        fastest (its gradient), so it already includes the UTM grid rotation.
        """
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        v = self._interp(x, y)
        gx = (self._interp(x + step, y) - self._interp(x - step, y)) / (2 * step)
        gy = (self._interp(x, y + step) - self._interp(x, y - step)) / (2 * step)
        az_t, srt, inc = v[:, 0], v[:, 1], v[:, 2]
        heading = np.degrees(np.arctan2(gx[:, 0], gy[:, 0]))      # grad of azimuth time
        range_bearing = np.degrees(np.arctan2(gx[:, 1], gy[:, 1]))  # grad of slant-range time
        ground_speed = 1.0 / np.hypot(gx[:, 0], gy[:, 0])
        when = [self.t_ref + pd.Timedelta(seconds=float(s)) for s in az_t]
        return pd.DataFrame({
            "azimuth_time": when, "slant_range_time": srt, "slant_range": C * srt / 2,
            "incidence": inc, "heading": heading, "range_bearing": range_bearing,
            "ground_speed": ground_speed,
            "fm_rate": azimuth_fm_rate(self._root, self.mid_time, srt),
        })
