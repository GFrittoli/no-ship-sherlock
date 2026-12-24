"""Data splits from configs/splits.toml (evaluation protocol, docs/evaluation-protocol.md).

    VALIDATION, CALIBRATION   lists of dates
    is_sealed(date)           True for a date in a sealed test month (never score it here)
    assert_not_sealed(dates)  stop a script that is about to use a sealed date
"""

import tomllib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
with open(PROJECT_ROOT / "configs/splits.toml", "rb") as fh:
    SPLITS = tomllib.load(fh)

VALIDATION = list(SPLITS["oresund"]["validation"])
CALIBRATION = list(SPLITS["oresund"]["calibration"])
SEALED_MONTHS = set(SPLITS["oresund"]["test_months"]) | set(SPLITS["great_belt"]["test_months"])


def is_sealed(dates) -> np.ndarray:
    """Element-wise: is this YYYY-MM-DD date in a sealed test month?"""
    return np.isin(np.asarray(dates, dtype=str).astype("<U7"), sorted(SEALED_MONTHS))


def assert_not_sealed(dates, what: str = "data") -> None:
    bad = sorted(set(np.asarray(dates, dtype=str)[is_sealed(dates)]))
    if bad:
        raise SystemExit(f"Refusing: {what} contains sealed test dates {bad} "
                         "(docs/evaluation-protocol.md; only scripts/evaluation/evaluate_test.py may use them)")
