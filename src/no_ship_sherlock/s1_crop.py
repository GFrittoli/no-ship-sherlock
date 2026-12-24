"""Cut the area of interest out of a Sentinel-1 GRD scene and map-project it.

A GRD scene is delivered in *radar geometry*: rows follow the satellite's
flight direction and columns the look direction, so the image is not on a map
grid. Instead it carries **GCPs** (ground control points): a grid of
(row, col) -> (lon, lat) tie points. We use them to

1. find which rows/cols contain our AOI, and read only that window
   (a full scene band is ~25,000 x 16,000 pixels, we need ~1/10 of it);
2. *reproject* the window onto a regular map grid (UTM, 10 m pixels), so
   each pixel has known coordinates and AIS positions can be drawn on top.

Values are the raw digital numbers (DN). For looking at ships we convert to
decibels, ``20 * log10(DN)``, which compresses the huge brightness range of
radar (calm sea is dark, steel hulls are extremely bright).

``crop_to_aoi(..., calibrate=True)`` instead writes **sigma0** (the radar
cross-section per square metre of ground, in dB): the physical quantity, comparable
across the swath, between dates and between satellites. It uses the calibration
look-up table shipped inside every SAFE product: ``sigma0 = DN**2 / A**2``,
where ``A`` varies smoothly across the image.
"""

from __future__ import annotations

import logging
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.transform import GCPTransformer, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator

log = logging.getLogger("no_ship_sherlock.s1_crop")

UTM33N = CRS.from_epsg(32633)  # covers 12-18 E; fine for the Oresund (~12.5 E)


def measurement_path(safe_zip: str | Path, pol: str = "vv") -> str:
    """GDAL path to the polarisation band TIFF inside the downloaded zip."""
    with zipfile.ZipFile(safe_zip) as zf:
        hits = [
            n for n in zf.namelist()
            if "/measurement/" in n and f"-{pol.lower()}-" in n and n.endswith(".tiff")
        ]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pol} measurement in {safe_zip}, got {hits}")
    return f"/vsizip/{Path(safe_zip).resolve()}/{hits[0]}"


def calibration_lut(safe_zip: str | Path, pol: str = "vv"):
    """Read the sigma0 calibration table of one polarisation from the SAFE zip.

    Returns (lines, pixels, A): the table gives A[i, j] at image row lines[i] and
    column pixels[j]; in between we interpolate. sigma0 = DN**2 / A**2.
    """
    with zipfile.ZipFile(safe_zip) as zf:
        hits = [n for n in zf.namelist()
                if "/annotation/calibration/calibration-" in n and f"-{pol.lower()}-" in n]
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one {pol} calibration file in {safe_zip}, got {hits}")
        root = ET.fromstring(zf.read(hits[0]))
    vectors = root.findall(".//calibrationVector")
    lines = np.array([int(v.find("line").text) for v in vectors])
    pixels = np.array(vectors[0].find("pixel").text.split(), dtype=float)
    A = np.array([v.find("sigmaNought").text.split() for v in vectors], dtype=float)
    return lines.astype(float), pixels, A


def sigma0_gain(lut, win: Window) -> np.ndarray:
    """A**2 on every pixel of the window (bilinear interpolation of the table)."""
    lines, pixels, A = lut
    interp = RegularGridInterpolator((lines, pixels), A, bounds_error=False, fill_value=None)
    rows = np.arange(win.row_off, win.row_off + win.height, dtype=float)
    cols = np.arange(win.col_off, win.col_off + win.width, dtype=float)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return (interp(np.stack([rr.ravel(), cc.ravel()], axis=1)).reshape(rr.shape) ** 2).astype("float32")


def aoi_window(gcps: list[GroundControlPoint], aoi: dict[str, float], shape: tuple[int, int],
               pad: int = 200) -> Window:
    """Pixel window (in radar geometry) that contains the whole AOI."""
    t = GCPTransformer(gcps)
    lons = [aoi["lon_min"], aoi["lon_max"], aoi["lon_min"], aoi["lon_max"]]
    lats = [aoi["lat_min"], aoi["lat_min"], aoi["lat_max"], aoi["lat_max"]]
    rows, cols = t.rowcol(lons, lats)
    r0 = max(min(rows) - pad, 0)
    r1 = min(max(rows) + pad, shape[0])
    c0 = max(min(cols) - pad, 0)
    c1 = min(max(cols) + pad, shape[1])
    return Window(c0, r0, c1 - c0, r1 - r0)


def utm_grid(aoi: dict[str, float], res: float = 10.0):
    """Regular UTM 33N grid covering the AOI: returns (transform, width, height)."""
    tr = Transformer.from_crs("EPSG:4326", UTM33N, always_xy=True)
    xs, ys = tr.transform(
        [aoi["lon_min"], aoi["lon_max"], aoi["lon_min"], aoi["lon_max"]],
        [aoi["lat_min"], aoi["lat_min"], aoi["lat_max"], aoi["lat_max"]],
    )
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    width, height = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    return from_origin(x0, y1, res, res), width, height


def crop_to_aoi(safe_zip: str | Path, aoi: dict[str, float], out_path: str | Path,
                pol: str = "vv", res: float = 10.0, calibrate: bool = False) -> Path:
    """Write a UTM GeoTIFF (float32 dB) of the AOI from one GRD scene.

    calibrate=False: 20*log10(DN), the raw amplitude in dB (what detection uses).
    calibrate=True:  10*log10(sigma0), the calibrated backscatter in dB.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(measurement_path(safe_zip, pol)) as src:
        gcps, gcp_crs = src.gcps
        win = aoi_window(gcps, aoi, (src.height, src.width))
        log.info("Reading window rows %d-%d, cols %d-%d of %dx%d",
                 win.row_off, win.row_off + win.height, win.col_off,
                 win.col_off + win.width, src.height, src.width)
        data = src.read(1, window=win).astype("float32")
    # Shift the GCPs so they refer to the window instead of the full scene.
    shifted = [
        GroundControlPoint(row=g.row - win.row_off, col=g.col - win.col_off,
                           x=g.x, y=g.y, z=g.z)
        for g in gcps
    ]
    transform, width, height = utm_grid(aoi, res)
    dst = np.full((height, width), np.nan, dtype="float32")
    data[data == 0] = np.nan  # 0 = no data (outside the swath)
    if calibrate:
        # Intensity, not amplitude: DN**2 / A**2. Reprojection then averages
        # power (the physical quantity) rather than amplitudes.
        data = data ** 2 / sigma0_gain(calibration_lut(safe_zip, pol), win)
    reproject(
        source=data, destination=dst, gcps=shifted, src_crs=gcp_crs,
        dst_transform=transform, dst_crs=UTM33N, resampling=Resampling.bilinear,
        src_nodata=np.nan, dst_nodata=np.nan,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(dst) if calibrate else 20 * np.log10(dst)
    with rasterio.open(
        out_path, "w", driver="GTiff", width=width, height=height, count=1,
        dtype="float32", crs=UTM33N, transform=transform, nodata=np.nan,
        compress="deflate", tiled=True,
    ) as out:
        out.write(db, 1)
    log.info("Wrote %s (%dx%d px, %.0f m)", out_path, width, height, res)
    return out_path
