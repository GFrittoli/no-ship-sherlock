"""A handful of hand-made numbers per ship, for the simple (non-CNN) models.

Every number is measured on the calibrated chips (sigma0 in dB, VV and VH):

    log_length, log_width   size of the bright blob (chips.measure_blob), log metres
    peak_vv, peak_vh        brightest pixel within 5 px of the centre (dB)
    sea_vv, sea_vh          chip median: the sea around the ship (dB), i.e. the weather
    contrast_vv             peak_vv - sea_vv (dB)
    ratio_vh_vv             mean of (VH - VV) over the 3x3 pixels around the VV peak (dB)
    n_bright                number of pixels more than 8 dB above the sea (log)

The point is to see how far "looking at a few numbers" gets before a CNN is needed.
"""

from __future__ import annotations

import numpy as np

from no_ship_sherlock.chips import SEA_REF_DB

FEATURE_NAMES = ["log_length", "log_width", "peak_vv", "peak_vh", "sea_vv", "sea_vh",
                 "contrast_vv", "ratio_vh_vv", "n_bright"]


def ship_features(vv: np.ndarray, vh: np.ndarray, length_m: float, width_m: float,
                  search: int = 5) -> np.ndarray:
    """The numbers above for one chip; vv and vh are sigma0 in dB."""
    c = vv.shape[0] // 2
    box = np.s_[c - search:c + search + 1, c - search:c + search + 1]
    r, k = np.unravel_index(np.argmax(vv[box]), vv[box].shape)
    r, k = r + c - search, k + c - search
    sea_vv, sea_vh = float(np.median(vv)), float(np.median(vh))
    peak_vv, peak_vh = float(vv[box].max()), float(vh[box].max())
    near = np.s_[r - 1:r + 2, k - 1:k + 2]
    ratio = float(np.mean(vh[near] - vv[near]))
    n_bright = float(np.log1p((vv > sea_vv + 8.0).sum()))
    return np.array([np.log(length_m), np.log(width_m), peak_vv, peak_vh, sea_vv, sea_vh,
                     peak_vv - sea_vv, ratio, n_bright])


def features_from_abs_chips(X: np.ndarray, pols, meas: np.ndarray) -> np.ndarray:
    """Undo normalise_absolute on (N, 2, H, W) VV+VH chips and measure every ship."""
    pols = list(pols)
    vv = X[:, pols.index("vv")] * 10.0 + SEA_REF_DB["vv"]
    vh = X[:, pols.index("vh")] * 10.0 + SEA_REF_DB["vh"]
    return np.stack([ship_features(a, b, L, W) for a, b, (L, W) in zip(vv, vh, meas)])
