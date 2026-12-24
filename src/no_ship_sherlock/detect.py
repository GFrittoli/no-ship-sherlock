"""Find ships in a Sentinel-1 image and pair them with AIS.

Input is the AOI GeoTIFF written by :mod:`no_ship_sherlock.s1_crop` (VV in dB on a
regular 10 m grid). Steps:

1. :func:`sea_mask` - separate sea from land using the fact that open sea is
   dark and smooth on average, then shrink the sea away from the coast.
2. :func:`cfar` - Constant False Alarm Rate detector: a pixel is a target if
   it is much brighter than the sea in a ring around it.
3. :func:`group_detections` - join touching target pixels into objects.
4. :func:`match_ais` - pair each object with the nearest unused AIS ship
   within a distance limit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio.transform
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def db_to_linear(db: np.ndarray) -> np.ndarray:
    """Convert amplitude in dB (20*log10(DN)) back to intensity DN**2."""
    return np.power(10.0, db / 10.0)


def sea_mask(db: np.ndarray, block: int = 50, threshold_db: float | None = None,
             coast_buffer: int = 50, min_water_px: int = 500_000) -> np.ndarray:
    """Boolean mask, True = open sea far enough from land to search for ships.

    Args:
        db: Image in dB (NaN = no data).
        block: Size of the averaging window in pixels (50 px = 500 m).
        threshold_db: Smoothed-dB value separating sea (below) from land.
            If None it is chosen automatically with Otsu's method, which picks
            the threshold that best splits a two-peaked histogram.
        coast_buffer: Pixels to shrink the sea away from the coast (50 = 500 m;
            harbours, piers and breakwaters cause many false alarms).
        min_water_px: Water bodies smaller than this are dropped as lakes
            (500,000 px = 50 km2 at 10 m).
    """
    valid = np.isfinite(db)
    filled = np.where(valid, db, np.nanmedian(db))
    smooth = ndimage.median_filter(filled[::5, ::5], size=max(block // 5, 3))
    smooth = np.repeat(np.repeat(smooth, 5, axis=0), 5, axis=1)[: db.shape[0], : db.shape[1]]
    if threshold_db is None:
        threshold_db = otsu_threshold(smooth[valid])
    sea = (smooth < threshold_db) & valid
    # Remove small "sea" specks on land (lakes are kept only if big; harmless)
    # and fill small "land" specks at sea (e.g. a big ship raised the average).
    sea = ndimage.binary_opening(sea, iterations=3)
    sea = ndimage.binary_closing(sea, iterations=10)
    # Lakes are dark and smooth too: keep only large connected water bodies.
    labels, n = ndimage.label(sea)
    if n:
        sizes = ndimage.sum(sea, labels, np.arange(1, n + 1))
        keep = np.flatnonzero(sizes >= min_water_px) + 1
        sea = np.isin(labels, keep)
    sea = ndimage.binary_erosion(sea, iterations=coast_buffer)
    return sea


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: maximises the separation between two groups."""
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    # Empty bins between the two groups all score the same; take the middle
    # of that plateau rather than its first bin.
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    return float(centers[best].mean())


def cfar(intensity: np.ndarray, sea: np.ndarray, guard: int = 31, background: int = 81,
         k: float = 12.0) -> np.ndarray:
    """Cell-averaging CFAR on a ring-shaped background window.

    For every pixel, background statistics are taken from the square of side
    ``background`` minus the inner square of side ``guard`` (the ring), using
    only sea pixels. The pixel is a detection if
    ``intensity > mean + k * std`` of that ring.

    Radar sea clutter has a heavy tail (rare very bright speckle), so a
    "5 sigma" rule that works for Gaussian noise gives thousands of false
    alarms; k = 12 was tuned on the 2026-11-20 Oresund scene.

    Box sums are computed with ``uniform_filter`` (a fast moving average), so
    the cost does not depend on window size.
    """
    x = np.where(sea, intensity, 0.0)
    w = sea.astype(float)

    def box_sum(a: np.ndarray, size: int) -> np.ndarray:
        return ndimage.uniform_filter(a, size=size, mode="constant") * size * size

    n = box_sum(w, background) - box_sum(w, guard)
    s1 = box_sum(x, background) - box_sum(x, guard)
    s2 = box_sum(x * x, background) - box_sum(x * x, guard)
    n = np.maximum(n, 1.0)
    mean = s1 / n
    var = np.maximum(s2 / n - mean**2, 0.0)
    enough = n > 0.25 * (background**2 - guard**2)  # ignore rings that are mostly land
    return sea & enough & (intensity > mean + k * np.sqrt(var))


def group_detections(hits: np.ndarray, db: np.ndarray, transform,
                     min_pixels: int = 6) -> pd.DataFrame:
    """Join touching detection pixels into objects.

    Returns one row per object: x, y (map coords of the brightness-weighted
    centre), row, col, n_pixels, peak_db, length_px (longest bounding-box side).
    """
    labels, n = ndimage.label(hits, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=["x", "y", "row", "col", "n_pixels", "peak_db", "length_px"])
    idx = np.arange(1, n + 1)
    weights = np.where(hits, db_to_linear(np.nan_to_num(db, nan=0.0)), 0.0)
    rows_cols = ndimage.center_of_mass(weights, labels, idx)
    sizes = ndimage.sum(hits, labels, idx)
    peaks = ndimage.maximum(np.nan_to_num(db, nan=-np.inf), labels, idx)
    slices = ndimage.find_objects(labels)
    out = []
    for (r, c), size, peak, sl in zip(rows_cols, sizes, peaks, slices):
        if size < min_pixels:
            continue
        x, y = rasterio.transform.xy(transform, r, c)
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        out.append({"x": x, "y": y, "row": r, "col": c, "n_pixels": int(size),
                    "peak_db": float(peak), "length_px": int(max(h, w))})
    return pd.DataFrame(out)


def match_ais(dets: pd.DataFrame, ships: pd.DataFrame, max_dist: float = 1000.0) -> pd.DataFrame:
    """Pair detections with AIS ships one-to-one, minimising total distance.

    Uses the Hungarian algorithm (``linear_sum_assignment``) on the distance
    matrix, so two detections can never claim the same ship. Pairs further
    apart than ``max_dist`` metres are rejected.

    Returns ``dets`` with extra columns: mmsi, ship_type, length, sog,
    match_dist (NaN for unmatched detections).
    """
    out = dets.copy()
    for col in ("mmsi", "ship_type", "length", "sog", "match_dist"):
        out[col] = np.nan
    out["ship_type"] = out["ship_type"].astype(object)
    if dets.empty or ships.empty:
        return out
    d = np.hypot(dets["x"].values[:, None] - ships["x"].values[None, :],
                 dets["y"].values[:, None] - ships["y"].values[None, :])
    big = 1e9
    rows, cols = linear_sum_assignment(np.where(d <= max_dist, d, big))
    for r, c in zip(rows, cols):
        if d[r, c] > max_dist:
            continue
        s = ships.iloc[c]
        out.loc[out.index[r], ["mmsi", "ship_type", "length", "sog", "match_dist"]] = [
            s["mmsi"], s["ship_type"], s["length"], s["sog"], d[r, c]]
    return out


def unmatched_ais(matched: pd.DataFrame, ships: pd.DataFrame) -> pd.DataFrame:
    """AIS ships that no detection was paired with."""
    return ships[~ships["mmsi"].isin(matched["mmsi"].dropna())]



def median_composite(paths: list, block_rows: int = 1000) -> np.ndarray:
    """Pixel-wise median of several co-registered images (same grid).

    The median over many dates removes things that come and go (ships, wind
    patterns, a wet field on one day) and keeps what is always there (sea
    dark, land bright). Computed in horizontal strips of ``block_rows`` rows
    so only one strip of every image is in memory at a time.
    """
    import rasterio

    srcs = [rasterio.open(p) for p in paths]
    try:
        height, width = srcs[0].height, srcs[0].width
        if any((s.height, s.width) != (height, width) for s in srcs):
            raise ValueError("all images must share the same grid")
        out = np.empty((height, width), dtype="float32")
        for r0 in range(0, height, block_rows):
            win = ((r0, min(r0 + block_rows, height)), (0, width))
            stack = np.stack([s.read(1, window=win) for s in srcs])
            with np.errstate(all="ignore"):
                out[win[0][0]:win[0][1]] = np.nanmedian(stack, axis=0)
        return out
    finally:
        for s in srcs:
            s.close()
