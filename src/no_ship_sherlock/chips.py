"""Cut small square images ("chips") around detected ships, with AIS labels.

Each chip is a size x size window of the dB image centred on a detection.
The label comes from the AIS ship it was paired with: a class (4 groups) and
the length in metres. These chips are the training data for the CNN.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

CLASSES = ["Cargo", "Tanker", "Passenger", "Other"]


def class_index(ship_type) -> int:
    """Map an AIS ship type text to 0..3; every type not named in CLASSES is Other."""
    return CLASSES.index(ship_type) if ship_type in CLASSES else CLASSES.index("Other")


def scene_date(scene: str) -> str:
    """'S1D_IW_GRDH_1SDV_20261002T053204_...' -> '2026-10-02'."""
    m = re.search(r"_(\d{4})(\d{2})(\d{2})T\d{6}_", scene)
    if m is None:
        raise ValueError(f"no date in scene name {scene!r}")
    return "-".join(m.groups())


def training_rows(dets: pd.DataFrame) -> pd.DataFrame:
    """Keep detections paired with AIS, with a known length, that are not fixed objects."""
    keep = dets["mmsi"].notna() & ~dets["static"].astype(bool) & (dets["length"] > 0)
    rows = dets[keep].copy()
    rows["cls"] = rows["ship_type"].map(class_index)
    rows["date"] = rows["scene"].map(scene_date)
    return rows.reset_index(drop=True)


def cut_chip(db: np.ndarray, row: float, col: float, size: int = 64) -> np.ndarray | None:
    """Return the size x size window centred on (row, col), or None if it leaves the image."""
    half = size // 2
    r0, c0 = int(round(row)) - half, int(round(col)) - half
    if r0 < 0 or c0 < 0 or r0 + size > db.shape[0] or c0 + size > db.shape[1]:
        return None
    chip = db[r0:r0 + size, c0:c0 + size]
    if np.isnan(chip).any():
        return None
    return chip.astype(np.float32)


def normalise(chip: np.ndarray) -> np.ndarray:
    """Subtract the chip's median (the local sea level) and divide by 10 dB.

    The sea is brighter on windy days; removing the median makes chips from
    different dates comparable, so the network looks at the ship, not the weather.
    """
    return ((chip - np.median(chip)) / 10.0).astype(np.float32)


# Typical open-sea backscatter, used by the "absolute" normalisation (dB).
SEA_REF_DB = {"vv": -15.0, "vh": -25.0}


def normalise_absolute(chip: np.ndarray, pol: str) -> np.ndarray:
    """(sigma0 dB - typical sea dB) / 10: keeps the absolute brightness.

    Unlike :func:`normalise`, a ship that is 10 dB brighter than another stays
    10 dB brighter. Only meaningful for calibrated (sigma0) chips.
    """
    return ((chip - SEA_REF_DB[pol]) / 10.0).astype(np.float32)


def measure_blob(chip: np.ndarray, threshold_db: float = 8.0, search: int = 5,
                 pixel_m: float = 10.0) -> tuple[float, float]:
    """Length and width (metres) of the bright object at the chip centre.

    1. Pixels brighter than the chip median + threshold_db are "ship".
    2. Keep the connected group that holds the brightest ship pixel within
       `search` pixels of the centre.
    3. Its spread along its long and short axes (eigenvalues of the
       covariance of pixel positions) gives length and width: a uniform bar of
       length L has variance L**2 / 12, so L = sqrt(12 * variance). One pixel
       (variance 1/12 per axis) is added so a 1-pixel-wide ship is 10 m wide, not 0.
    """
    from scipy import ndimage

    bright = chip > np.median(chip) + threshold_db
    c = chip.shape[0] // 2
    box = np.s_[c - search:c + search + 1, c - search:c + search + 1]
    if not bright[box].any():
        return pixel_m, pixel_m  # nothing bright near the centre: one pixel
    labels, _ = ndimage.label(bright, structure=np.ones((3, 3)))
    local = np.where(bright[box], chip[box], -np.inf)
    r, k = np.unravel_index(np.argmax(local), local.shape)
    rows, cols = np.nonzero(labels == labels[c - search + r, c - search + k])
    if len(rows) < 2:
        return pixel_m, pixel_m
    cov = np.cov(np.stack([rows, cols]).astype(float))
    lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
    length, width = np.sqrt(12 * np.maximum(lam, 0) + 1) * pixel_m
    return float(length), float(width)


def split_by_date(dates: np.ndarray, test_dates: list[str]) -> np.ndarray:
    """True where the sample belongs to the test set (whole dates are held out)."""
    return np.isin(dates, test_dates)
