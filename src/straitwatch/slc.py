"""Read ship chips from Sentinel-1 IW SLC (single-look complex) products.

An IW SLC product has 3 sub-swaths (iw1-3) per polarisation. Each sub-swath TIFF stacks
about 9 bursts of `linesPerBurst` lines; neighbouring bursts overlap a little in azimuth
and the edges of each burst are invalid (zeros). Pixels are complex numbers (int16 real
and imaginary parts): amplitude AND phase, at ~2.3 m slant-range x ~14 m azimuth spacing
(the GRD product averages them to 10 m x 10 m and drops the phase).

Locating a point: the annotation's geolocation grid gives, at ~200 points, latitude and
longitude together with azimuth time and slant-range time. We interpolate
(lon, lat) -> (azimuth time, slant-range time), which is smooth and single-valued, then
azimuth time -> (burst, line in burst) and slant-range time -> sample. Where two bursts
overlap, the one where the point is farthest from the burst edges is used.

Calibration: sigma0 = |DN|^2 / A^2 with A from the calibration annotation (sigmaNought),
interpolated in range (it hardly changes in azimuth within a burst). We store the
calibrated complex value c = DN / A, so |c|^2 = sigma0 and the phase is kept.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import LinearNDInterpolator


def _t(s: str) -> float:
    """ISO time -> seconds since 2000-01-01 (float)."""
    return (datetime.fromisoformat(s) - datetime(2000, 1, 1)).total_seconds()


def _tag(xml: str, tag: str) -> str:
    return re.search(f"<{tag}(?: [^>]*)?>(.*?)</{tag}>", xml, re.S).group(1)


@dataclass
class SubSwath:
    zip_path: Path
    tiff: str
    lines_per_burst: int
    samples: int
    az_interval: float          # seconds between lines
    range_rate: float           # samples per second of slant-range time
    slant0: float               # slant-range time of sample 0 (s)
    burst_t0: np.ndarray        # azimuth time of each burst's first line
    first_valid: np.ndarray     # (n_bursts, lines) first valid sample, -1 = invalid line
    last_valid: np.ndarray
    to_times: LinearNDInterpolator   # (lon, lat) -> (azimuth time, slant-range time)
    cal_pixels: np.ndarray
    cal_sigma: np.ndarray       # sigmaNought A per calibration pixel (averaged over azimuth)
    incidence: LinearNDInterpolator  # (lon, lat) -> incidence angle (deg)
    range_spacing: float        # slant-range pixel spacing (m)
    az_spacing: float           # azimuth pixel spacing (m)

    def locate(self, lon: float, lat: float):
        """(row in TIFF, sample, margin to the nearest burst edge in lines) or None."""
        t_az, t_rg = np.ravel(self.to_times(lon, lat))
        if not np.isfinite(t_az):
            return None
        sample = (t_rg - self.slant0) * self.range_rate
        if not 0 <= sample < self.samples:
            return None
        best = None
        for b, t0 in enumerate(self.burst_t0):
            line = (t_az - t0) / self.az_interval
            if not 0 <= line < self.lines_per_burst:
                continue
            li = int(line)
            if self.first_valid[b, li] < 0 or not self.first_valid[b, li] <= sample <= self.last_valid[b, li]:
                continue
            valid = np.flatnonzero(self.first_valid[b] >= 0)
            margin = min(li - valid[0], valid[-1] - li)
            if best is None or margin > best[2]:
                best = (b * self.lines_per_burst + li, int(sample), int(margin))
        return best

    def gain(self, samples: np.ndarray) -> np.ndarray:
        return np.interp(samples, self.cal_pixels, self.cal_sigma)

    def read(self, row: int, col: int, h: int, w: int) -> np.ndarray:
        """Calibrated complex window (DN / A) centred on (row, col); zeros outside."""
        r0, c0 = row - h // 2, col - w // 2
        with rasterio.open(f"/vsizip/{self.zip_path}/{self.tiff}") as src:
            a = src.read(1, window=Window(c0, r0, w, h), boundless=True, fill_value=0)
        return a.astype(np.complex64) / self.gain(np.arange(c0, c0 + w))[None, :].astype(np.float32)


def open_subswaths(zip_path: str | Path, pol: str) -> list[SubSwath]:
    zip_path = Path(zip_path)
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    out = []
    for sw in ("iw1", "iw2", "iw3"):
        ann = next(n for n in names if f"/annotation/s1" in n and f"-{sw}-slc-{pol}-" in n)
        cal = next(n for n in names if "/calibration/calibration-" in n and f"-{sw}-slc-{pol}-" in n)
        tif = next(n for n in names if "/measurement/" in n and f"-{sw}-slc-{pol}-" in n)
        x = z.read(ann).decode()
        bursts = re.findall(r"<burst>(.*?)</burst>", x, re.S)
        fv = np.array([list(map(int, _tag(b, "firstValidSample").split())) for b in bursts])
        lv = np.array([list(map(int, _tag(b, "lastValidSample").split())) for b in bursts])
        grid = re.findall(r"<geolocationGridPoint>(.*?)</geolocationGridPoint>", x, re.S)
        G = np.array([[_t(_tag(g, "azimuthTime")), float(_tag(g, "slantRangeTime")),
                       float(_tag(g, "latitude")), float(_tag(g, "longitude")),
                       float(_tag(g, "incidenceAngle"))] for g in grid])
        lonlat = G[:, [3, 2]]
        c = z.read(cal).decode()
        vecs = re.findall(r"<calibrationVector>(.*?)</calibrationVector>", c, re.S)
        pix = np.array(list(map(float, re.search(r"<pixel[^>]*>(.*?)</pixel>", vecs[0], re.S).group(1).split())))
        sig = np.mean([list(map(float, re.search(r"<sigmaNought[^>]*>(.*?)</sigmaNought>", v, re.S)
                                .group(1).split())) for v in vecs], 0)
        out.append(SubSwath(
            zip_path=zip_path, tiff=tif, lines_per_burst=int(_tag(x, "linesPerBurst")),
            samples=int(_tag(x, "samplesPerBurst")), az_interval=float(_tag(x, "azimuthTimeInterval")),
            range_rate=float(_tag(x, "rangeSamplingRate")), slant0=float(_tag(x, "slantRangeTime")),
            burst_t0=np.array([_t(_tag(b, "azimuthTime")) for b in bursts]), first_valid=fv, last_valid=lv,
            to_times=LinearNDInterpolator(lonlat, G[:, :2]), cal_pixels=pix, cal_sigma=sig,
            incidence=LinearNDInterpolator(lonlat, G[:, 4]),
            range_spacing=float(_tag(x, "rangePixelSpacing")),
            az_spacing=float(_tag(x, "azimuthPixelSpacing"))))
    return out


def find(subswaths: list[SubSwath], lon: float, lat: float):
    """The sub-swath and position where the point is farthest from a burst edge."""
    hits = [(s, s.locate(lon, lat)) for s in subswaths]
    hits = [(s, h) for s, h in hits if h is not None]
    if not hits:
        return None
    return max(hits, key=lambda sh: (sh[1][2], min(sh[1][1], sh[0].samples - sh[1][1])))


def recentre(chip: np.ndarray, search: int = 12) -> tuple[int, int]:
    """Offset (rows, cols) of the brightest smoothed spot within the central region."""
    p = np.abs(chip) ** 2
    from scipy.ndimage import uniform_filter
    s = uniform_filter(p, size=(3, 9))
    h, w = s.shape
    rs, cs = max(1, search), max(1, search * 4)
    sub = s[h // 2 - rs:h // 2 + rs, w // 2 - cs:w // 2 + cs]
    r, c = np.unravel_index(np.argmax(sub), sub.shape)
    return int(r - rs), int(c - cs)
