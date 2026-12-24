#!/usr/bin/env python
"""Fit the noise model of the Doppler matcher and write configs/doppler_match.toml.

Uses the correct (non-outlier) pairs of data/processed/doppler_check.csv
(made by scripts/matching/doppler_check.py) and fits, by maximum likelihood:
biases along/across track, the mean AIS lag, the base position noise along
and across track and the ship-to-ship spread of the lag (docs/methods.md §3).
The course error is not identifiable from these data (it grows with speed,
like the lag spread), so it is fixed at a documented value.

Then compares "lag" vs "no lag" with a likelihood-ratio test and bootstraps
95% intervals. The matcher's apply_lag is written as false: whether it helps
the *pairing* is decided by scripts/matching/compare_matchers.py.

Usage:
    python scripts/matching/calibrate_matcher.py [--boot 100]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from no_ship_sherlock.doppler_match import MatchParams, fit_noise_model  # noqa: E402

TABLE = PROJECT_ROOT / "data/processed/doppler_check.csv"
CONFIG = PROJECT_ROOT / "configs/doppler_match.toml"
SIGMA_COG_DEG = 2.0    # typical AIS/GPS course error of a ship under way (fixed, see docstring)
SIGMA_SOG_KN = 0.1     # AIS speed resolution
REPORT = ("bias_az", "bias_rg", "lag_s", "sigma_az0", "sigma_rg0", "sigma_lag_s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boot", type=int, default=100, help="bootstrap resamples")
    args = parser.parse_args()

    t = pd.read_csv(TABLE)
    pairs = t[~t["outlier"]].reset_index(drop=True)
    base = MatchParams(sigma_cog_deg=SIGMA_COG_DEG, sigma_sog_kn=SIGMA_SOG_KN)
    fix = {"sigma_cog_deg": SIGMA_COG_DEG}

    fit, nll = fit_noise_model(pairs, base, fix)
    fit0, nll0 = fit_noise_model(pairs, base, {**fix, "lag_s": 0.0})
    lr = 2 * (nll0 - nll)
    print(f"{len(pairs)} correct pairs (of {len(t)}; outliers left out)")
    print(f"-log L: with lag {nll:.1f}, without {nll0:.1f}; "
          f"likelihood ratio {lr:.1f}, p = {chi2.sf(lr, 1):.1e} (chi-square, 1 dof)")

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(args.boot):
        i = rng.integers(0, len(pairs), len(pairs))
        b, _ = fit_noise_model(pairs.iloc[i].reset_index(drop=True), fit, fix)
        boot.append([getattr(b, n) for n in REPORT])
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    print("\nparameter        fit     95% bootstrap CI")
    for n, l, h in zip(REPORT, lo, hi):
        print(f"  {n:13s} {getattr(fit, n):7.2f}   [{l:.2f}, {h:.2f}]")
    print(f"  sigma_cog_deg {SIGMA_COG_DEG:7.2f}   (fixed)   sigma_sog_kn {SIGMA_SOG_KN} (fixed)")

    out = replace(fit, apply_lag=False,
                  **{k: round(float(getattr(fit, k)), 3) for k in REPORT})
    out.to_toml(CONFIG, header=(
        "Doppler-aware AIS matcher (src/no_ship_sherlock/doppler_match.py), see docs/methods.md §3.\n"
        "Written by scripts/matching/calibrate_matcher.py from data/processed/doppler_check.csv:\n"
        f"maximum-likelihood fit on {len(pairs)} correct pairs, {pairs['scene'].nunique()} images.\n"
        f"Mean AIS lag {fit.lag_s:.2f} s (95% CI {lo[2]:.2f}-{hi[2]:.2f}), "
        f"likelihood-ratio test vs no lag: {lr:.1f} (p = {chi2.sf(lr, 1):.0e}).\n"
        "apply_lag is off by default (decided by scripts/matching/compare_matchers.py).\n"
        "sigma_cog_deg and sigma_sog_kn are fixed (not identifiable), the rest fitted.\n"
        "gate_prob: 0.999 -> squared Mahalanobis gate 13.8 (chi-square, 2 dof)."))
    print(f"\nwrote {CONFIG.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
