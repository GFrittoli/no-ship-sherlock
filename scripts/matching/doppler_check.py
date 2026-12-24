"""Doppler speed check: does a moving ship's along-track shift match AIS?

For every detection that was paired with an AIS ship, this script

1. reads the acquisition geometry (slant range R, satellite speed V,
   incidence, flight direction) at the detection, from the SAFE zip;
2. re-interpolates the ship's AIS track at the exact moment the radar imaged
   *that* spot (its zero-Doppler azimuth time), not at the scene's middle;
3. splits the offset "detection minus AIS" into along-track (azimuth) and
   across-track (ground range) parts;
4. compares the azimuth part with the prediction  dx = -R v_r / V  and inverts
   it to estimate v_r from the image alone.

Writes data/processed/doppler_check.csv and three figures in outputs/, and
prints the statistics (robust fit, correlations, errors, outliers, bias).

Usage:
    python scripts/matching/doppler_check.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from no_ship_sherlock.doppler import (  # noqa: E402
    KNOT, decompose_offset, predicted_azimuth_shift, radial_velocity,
    radial_velocity_from_shift,
)
from no_ship_sherlock.s1_geometry import SceneGeometry  # noqa: E402
from no_ship_sherlock.doppler_match import ais_state as shared_ais_state  # noqa: E402

LABELS = PROJECT_ROOT / "data/processed/labels"
DETS = PROJECT_ROOT / "data/processed/detections_all.csv"
AIS_DIR = PROJECT_ROOT / "data/processed/dma_ais"
SAFE_DIR = PROJECT_ROOT / "data/raw/s1"
OUT_CSV = PROJECT_ROOT / "data/processed/doppler_check.csv"
FIG_DIR = PROJECT_ROOT / "outputs"

MAX_GAP = pd.Timedelta(minutes=5)   # same rule as ais_match.positions_at
PIXEL = 10.0                        # map grid spacing of our crops (m)
STATIONARY_KN = 0.5
OUTLIER_Z = 3.5                     # robust z-score (MAD) above which a pair is an outlier

TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"


def ais_state(track: pd.DataFrame, when: pd.Timestamp) -> dict | None:
    """AIS position and velocity of one ship at ``when`` (map frame).

    Shared with the Doppler matcher (:func:`no_ship_sherlock.doppler_match.ais_state`).
    Ships without a usable speed and course are skipped here: the check needs v_r.
    """
    st = shared_ais_state(track, when, TO_UTM, MAX_GAP)
    if st is None or np.isnan(st["ve"]):
        return None
    st["ais_x"], st["ais_y"] = st.pop("x"), st.pop("y")
    return st


def scene_rows(scene: str, dets: pd.DataFrame) -> list[dict]:
    """One row per matched detection of one scene."""
    geom = SceneGeometry(SAFE_DIR / f"{scene}.SAFE.zip")
    m = dets[(dets["scene"] == scene) & dets["mmsi"].notna()]
    if m.empty:
        return []
    g = geom.at(m["x"].values, m["y"].values)
    day = g["azimuth_time"].iloc[0].strftime("%Y-%m-%d")
    ais = pd.read_parquet(AIS_DIR / f"aisdk-{day}.parquet",
                          columns=["timestamp", "mmsi", "lat", "lon", "sog", "cog"])
    t0 = g["azimuth_time"].min() - MAX_GAP
    t1 = g["azimuth_time"].max() + MAX_GAP
    ais = ais[(ais["timestamp"] >= t0) & (ais["timestamp"] <= t1)
              & ais["mmsi"].isin(m["mmsi"].astype("int64"))].sort_values("timestamp")
    tracks = dict(tuple(ais.groupby("mmsi")))
    rows = []
    for (_, d), (_, gi) in zip(m.iterrows(), g.iterrows()):
        mmsi = int(d["mmsi"])
        st = ais_state(tracks[mmsi], gi["azimuth_time"]) if mmsi in tracks else None
        if st is None:
            continue
        rows.append({
            "scene": scene, "mmsi": mmsi, "ship_type": d["ship_type"], "length": d["length"],
            "static": d["static"], "azimuth_time": gi["azimuth_time"],
            "dt_mid_s": (gi["azimuth_time"] - geom.mid_time).total_seconds(),
            "det_x": d["x"], "det_y": d["y"], **st,
            "R": gi["slant_range"], "V": geom.sat_speed, "theta": gi["incidence"],
            "heading": gi["heading"], "range_bearing": gi["range_bearing"],
            "pass": geom.pass_direction,
        })
    return rows


def bootstrap_theilsen(x, y, n=2000, seed=0):
    """95% CI of the Theil-Sen slope and intercept by resampling pairs."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        s, c, *_ = stats.theilslopes(y[i], x[i])
        out.append((s, c))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5], axis=0)


def robust_z(r):
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return (r - med) / mad


def plots(t: pd.DataFrame, fit: tuple[float, float], rmse: float) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    good, bad = t[~t["outlier"]], t[t["outlier"]]

    def scatter(ax, x, y, xl, yl):
        lim = np.abs(np.r_[good[x], good[y]]).max() * 1.15
        off = ((bad[x].abs() > lim) | (bad[y].abs() > lim)).sum()
        ax.scatter(good[x], good[y], s=18, color=BLUE, alpha=.75, lw=0,
                   label=f"matched ship ({len(good)})")
        ax.scatter(bad[x].clip(-lim, lim), bad[y].clip(-lim, lim), s=22, color=ORANGE,
                   marker="x", lw=1.2, clip_on=False,
                   label=f"outlier ({len(bad)}" + (f"; {off} drawn at the edge)" if off else ")"))
        ax.plot([-lim, lim], [-lim, lim], color=GREY, lw=1, ls="--", label="1:1")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.axhline(0, color=GREY, lw=.5); ax.axvline(0, color=GREY, lw=.5)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.2)

    fig, ax = plt.subplots(figsize=(6, 6))
    scatter(ax, "pred_az", "obs_az", "predicted azimuth shift  -R v_r / V  (m)",
            "observed azimuth offset, detection - AIS (m)")
    xs = np.array(ax.get_xlim())
    ax.plot(xs, fit[1] + fit[0] * xs, color=BLUE, lw=2,
            label=f"Theil-Sen fit: slope {fit[0]:.2f}")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Doppler azimuth shift: observed vs predicted (N = {len(t)})", loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "doppler_predicted_vs_observed.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    scatter(ax, "vr_ais", "vr_sar", "v_r from AIS (m/s, + = away from radar)",
            "v_r estimated from SAR shift (m/s)")
    ax.legend(frameon=False, loc="upper left")
    ax.text(.97, .03, f"RMSE without outliers\n{rmse:.2f} m/s = {rmse / KNOT:.2f} kn",
            transform=ax.transAxes, ha="right", va="bottom", color=INK)
    ax.set_title(f"Radial speed: SAR estimate vs AIS (N = {len(t)})", loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "doppler_speed_sar_vs_ais.png", dpi=150)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    lim = np.abs(good["resid_az"]).max() * 1.1          # outliers would stretch the axis
    bins = np.linspace(-lim, lim, 33)
    a1.hist(good["resid_az"], bins=bins, color=BLUE, alpha=.8, label="along-track residual, observed - predicted")
    a1.hist(good["obs_rg"] - good["obs_rg"].median(), bins=bins, histtype="step", color=INK, lw=1.2,
            label="across-track (range) offset, median removed: control")
    a1.set_xlabel("offset (m)"); a1.set_ylabel("number of ships (outliers excluded)")
    a1.legend(frameon=False, loc="upper left", fontsize=8)
    a1.set_title("Residuals", loc="left")
    lim = 2.5 * lim                                     # room for some outliers; the rest clipped
    a2.scatter(good["sog"], good["resid_az"], s=16, color=BLUE, alpha=.75, lw=0, label="matched ship")
    a2.scatter(bad["sog"], bad["resid_az"].clip(-lim, lim), s=20, color=ORANGE, marker="x", lw=1.2,
               label="outliers (clipped to the axis)")
    a2.axhline(0, color=GREY, lw=1, ls="--")
    a2.set_ylim(-lim * 1.05, lim * 1.05); a2.set_xlabel("AIS speed over ground (kn)")
    a2.set_ylabel("along-track residual, observed - predicted (m)")
    a2.legend(frameon=False, loc="upper left"); a2.grid(alpha=.2)
    a2.set_title("Residual vs ship speed", loc="left")
    fig.suptitle(f"What is left after removing the Doppler shift (N = {len(t)})", x=.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "doppler_residuals.png", dpi=150)
    plt.close(fig)


def main() -> None:
    dets = pd.read_csv(DETS)
    rows, skipped = [], []
    for f in sorted(LABELS.glob("*.csv")):
        scene = f.stem
        if not (SAFE_DIR / f"{scene}.SAFE.zip").exists():
            skipped.append(scene)
            continue
        rows += scene_rows(scene, dets)
    t = pd.DataFrame(rows)

    # Offsets and predictions.
    t["dx"], t["dy"] = t["det_x"] - t["ais_x"], t["det_y"] - t["ais_y"]
    t["obs_az"], t["obs_rg"] = decompose_offset(t["dx"], t["dy"], t["heading"])
    t["vr_ais"] = radial_velocity(t["ve"], t["vn"], t["heading"], t["theta"])
    t["pred_az"] = predicted_azimuth_shift(t["vr_ais"], t["R"], t["V"])
    t["vr_sar"] = radial_velocity_from_shift(t["obs_az"], t["R"], t["V"])
    t["resid_az"] = t["obs_az"] - t["pred_az"]
    t["outlier"] = np.abs(robust_z(t["resid_az"].values)) > OUTLIER_Z

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_CSV, index=False)

    x, y = t["pred_az"].values, t["obs_az"].values
    slope, icpt, lo, hi = stats.theilslopes(y, x)
    ci = bootstrap_theilsen(x, y)
    g = t[~t["outlier"]]
    slope_in, icpt_in, *_ = stats.theilslopes(g["obs_az"], g["pred_az"])
    err = (g["vr_sar"] - g["vr_ais"]).values
    still = t[t["sog"] < STATIONARY_KN]
    moving = g[g["sog"] >= STATIONARY_KN]
    sig_rg = 1.4826 * np.median(np.abs(g["obs_rg"] - g["obs_rg"].median()))
    k = (t["V"] / t["R"]).median()   # m/s of v_r per metre of shift

    print(f"scenes: {t['scene'].nunique()}  skipped (no SAFE zip): {skipped or 'none'}")
    print(f"N matched pairs with AIS track at azimuth time: {len(t)}")
    print(f"  moving (SOG >= {STATIONARY_KN} kn): {(t['sog'] >= STATIONARY_KN).sum()}, "
          f"stationary: {len(still)}")
    print(f"R/V median: {1 / k:.1f} m per m/s; |dt to scene middle| median "
          f"{t['dt_mid_s'].abs().median():.1f} s")
    print("\nobserved az = a + b * predicted az (Theil-Sen, all pairs)")
    print(f"  slope b = {slope:.3f}  bootstrap 95% CI [{ci[0, 0]:.3f}, {ci[1, 0]:.3f}]")
    print(f"  intercept a = {icpt:.1f} m  CI [{ci[0, 1]:.1f}, {ci[1, 1]:.1f}]")
    print(f"  without outliers: slope {slope_in:.3f}, intercept {icpt_in:.1f} m")
    print(f"  Pearson r = {stats.pearsonr(x, y)[0]:.3f} (all), "
          f"{stats.pearsonr(g['pred_az'], g['obs_az'])[0]:.3f} (no outliers)")
    print(f"  Spearman rho = {stats.spearmanr(x, y)[0]:.3f}")
    print(f"\noutliers (|robust z| > {OUTLIER_Z}): {t['outlier'].sum()} = {t['outlier'].mean():.1%}")
    print(f"v_r SAR - AIS (no outliers): RMSE {np.sqrt(np.mean(err**2)):.2f} m/s = "
          f"{np.sqrt(np.mean(err**2)) / KNOT:.2f} kn; bias {err.mean():+.2f} m/s; "
          f"robust sd {1.4826 * np.median(np.abs(err - np.median(err))):.2f} m/s")
    print("\nspread (no outliers)       std     robust sd")
    print(f"  azimuth offset          {g['obs_az'].std():6.1f}  "
          f"{1.4826 * np.median(np.abs(g['obs_az'] - g['obs_az'].median())):6.1f} m")
    print(f"  azimuth residual        {g['resid_az'].std():6.1f}  "
          f"{1.4826 * np.median(np.abs(g['resid_az'] - g['resid_az'].median())):6.1f} m")
    print(f"  range offset (control)  {g['obs_rg'].std():6.1f}  {sig_rg:6.1f} m")
    rc = stats.spearmanr(g["vr_ais"], g["obs_rg"])[0]
    ac = stats.spearmanr(g["vr_ais"], g["obs_az"])[0]
    print(f"  Spearman with v_r_AIS: azimuth {ac:+.3f}, range {rc:+.3f}")
    print("\nprecision floor")
    print(f"  one pixel ({PIXEL:.0f} m) -> {PIXEL * k:.3f} m/s = {PIXEL * k / KNOT:.2f} kn of v_r")
    print(f"  empirical position noise (range robust sd {sig_rg:.1f} m) -> "
          f"{sig_rg * k:.2f} m/s = {sig_rg * k / KNOT:.2f} kn (1 sigma), "
          f"{2 * sig_rg * k / KNOT:.2f} kn at 2 sigma")
    print(f"\nstationary ships (SOG < {STATIONARY_KN} kn, N={len(still)}), systematic bias:")
    if len(still):
        print(f"  mean az {still['obs_az'].mean():+.1f} m (median {still['obs_az'].median():+.1f}), "
              f"mean range {still['obs_rg'].mean():+.1f} m (median {still['obs_rg'].median():+.1f})")
    print(f"moving pairs (no outliers): median range offset {moving['obs_rg'].median():+.1f} m")
    print("\nper ship type (no outliers): N, RMSE v_r m/s")
    for st, gg in g.groupby("ship_type"):
        e = gg["vr_sar"] - gg["vr_ais"]
        print(f"  {st:<12} {len(gg):4d}  {np.sqrt(np.mean(e**2)):.2f}")

    plots(t, (slope, icpt), float(np.sqrt(np.mean(err**2))))
    print(f"\nwrote {OUT_CSV.relative_to(PROJECT_ROOT)} and 3 figures in outputs/")


if __name__ == "__main__":
    main()
