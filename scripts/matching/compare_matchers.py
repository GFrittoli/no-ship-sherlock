#!/usr/bin/env python
"""Compare the old 1 km nearest-AIS matcher with the Doppler-aware one.

For each of the processed scenes that have labels, takes the detections that
are already in data/processed/detections_all.csv (no new detection run), the
open-sea AIS ships of data/processed/labels/<scene>.csv, the day's AIS reports
and the scene geometry from the SAFE zip, and pairs them again with
:func:`no_ship_sherlock.doppler_match.match_ais_doppler` (noise model from
configs/doppler_match.toml), once without and once with the AIS lag correction.

Writes, without touching the existing labels or detections:
    data/processed/labels_doppler/<scene>.csv   detections with the new pairing
    outputs/matcher_comparison.png
and prints: matched counts, pairs kept / re-paired / dropped / added, what
happens to the doppler_check outliers, residual distances, and how many
chip class labels would change.

Usage:
    python scripts/matching/compare_matchers.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Ellipse
from rasterio.windows import from_bounds

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from no_ship_sherlock.chips import training_rows  # noqa: E402
from no_ship_sherlock.doppler_match import (  # noqa: E402
    MatchParams, match_ais_doppler, predict, ship_states,
)
from no_ship_sherlock.s1_geometry import SceneGeometry  # noqa: E402

LABELS = PROJECT_ROOT / "data/processed/labels"
OUT_DIR = PROJECT_ROOT / "data/processed/labels_doppler"
S1 = PROJECT_ROOT / "data/processed/s1"
FIG = PROJECT_ROOT / "outputs/matcher_comparison.png"
NEW_COLS = ["mmsi", "ship_type", "length", "sog", "match_dist", "match_resid", "match_d2",
            "pred_shift"]
GREY, BLUE, ORANGE, INK = "#9c9c9c", "#257de0", "#f47230", "#191919"


def open_sea(ships: pd.DataFrame, scene: str) -> pd.Series:
    """True for AIS ships on open sea: same rule as detect_ships.py (shared mask,
    and a valid pixel in this image)."""
    xy = list(zip(ships["x"], ships["y"]))
    with rasterio.open(S1 / f"{scene}_vv_db.tif") as img:
        valid = np.array([np.isfinite(v[0]) for v in img.sample(xy)])
    with rasterio.open(S1 / "sea_mask.tif") as m:
        sea = np.array([v[0] == 1 for v in m.sample(xy)])
    return pd.Series(valid & sea, index=ships.index)


def scene_compare(scene: str, dets: pd.DataFrame, params: MatchParams) -> tuple:
    """Old and new pairings of one scene, plus the AIS ship states."""
    ships = pd.read_csv(LABELS / f"{scene}.csv")
    ships = ships[open_sea(ships, scene)]
    geom = SceneGeometry(PROJECT_ROOT / f"data/raw/s1/{scene}.SAFE.zip")
    day = geom.mid_time.strftime("%Y-%m-%d")
    ais = pd.read_parquet(PROJECT_ROOT / f"data/processed/dma_ais/aisdk-{day}.parquet",
                          columns=["timestamp", "mmsi", "lat", "lon", "sog", "cog"])
    t0, t1 = geom.mid_time - pd.Timedelta(minutes=6), geom.mid_time + pd.Timedelta(minutes=6)
    ais = ais[(ais["timestamp"] >= t0) & (ais["timestamp"] <= t1)]
    states = ship_states(ships, ais, geom)
    base = dets.drop(columns=[c for c in NEW_COLS if c in dets.columns])
    new = match_ais_doppler(base, states, params)
    lag = match_ais_doppler(base, states, replace(params, apply_lag=True))
    return new, lag, states


def residual_to_prediction(d: pd.DataFrame, states: pd.DataFrame, params: MatchParams):
    """Distance (m) from each paired detection to the Doppler-predicted position
    of the ship it is paired with (NaN if unpaired or ship unknown)."""
    pr = predict(states, params).assign(mmsi=states["mmsi"].values)
    m = d[["x", "y", "mmsi"]].merge(pr[["mmsi", "px", "py"]], on="mmsi", how="left")
    return np.hypot(m["x"] - m["px"], m["y"] - m["py"]).values


def main() -> int:
    params = MatchParams.from_toml(PROJECT_ROOT / "configs/doppler_match.toml")
    allv = pd.read_csv(PROJECT_ROOT / "data/processed/detections_all.csv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    olds, news, lags, examples = [], [], [], []
    for f in sorted(LABELS.glob("*.csv")):
        scene = f.stem
        if not (PROJECT_ROOT / f"data/raw/s1/{scene}.SAFE.zip").exists():
            print(f"skip {scene}: no SAFE zip")
            continue
        old = allv[allv["scene"] == scene].reset_index(drop=True)
        new, lag, states = scene_compare(scene, old, params)
        new.to_csv(OUT_DIR / f"{scene}.csv", index=False)
        old["resid_pred"] = residual_to_prediction(old, states, params)
        new["resid_pred"] = new["match_resid"]
        for d in (old, new, lag):
            d["det_id"] = np.arange(len(d))
        olds.append(old); news.append(new); lags.append(lag)
        examples.append((scene, old, new, states))
    old, new, lag = (pd.concat(x, ignore_index=True) for x in (olds, news, lags))

    o, n = old["mmsi"].notna(), new["mmsi"].notna()
    # Compare *pairs* (scene, detection, ship): a ship can keep its label but move
    # to another detection, or a detection can get another ship.
    po = set(zip(old.loc[o, "scene"], old.loc[o, "det_id"], old.loc[o, "mmsi"]))
    pn = set(zip(new.loc[n, "scene"], new.loc[n, "det_id"], new.loc[n, "mmsi"]))
    ship_o = {(sc, m): d for sc, d, m in po}
    ship_n = {(sc, m): d for sc, d, m in pn}
    det_o = {(sc, d): m for sc, d, m in po}
    det_n = {(sc, d): m for sc, d, m in pn}
    kept = po & pn
    moved = {k for k in ship_o if k in ship_n and ship_o[k] != ship_n[k]}
    other_ship = {k for k in det_o if k in det_n and det_o[k] != det_n[k]}
    dropped = {(sc, d, m) for sc, d, m in po - pn if (sc, m) not in ship_n and (sc, d) not in det_n}
    added = {(sc, d, m) for sc, d, m in pn - po if (sc, m) not in ship_o and (sc, d) not in det_o}
    print(f"scenes: {len(olds)}, detections: {len(old)}")
    print(f"  gate: squared Mahalanobis <= {params.gate:.2f} ({params.gate_prob:.1%} contour)")
    print(f"matched pairs: old {o.sum()}, new {n.sum()}, new with lag correction "
          f"{lag['mmsi'].notna().sum()}")
    print(f"  kept (same detection, same ship): {len(kept)}")
    print(f"  re-paired, ship moved to another detection: {len(moved)}")
    print(f"  re-paired, detection given another ship: {len(other_ship)}")
    print(f"  dropped (neither detection nor ship paired now): {len(dropped)}")
    print(f"  new pairs (neither was paired before): {len(added)}")
    nm = (new["mmsi"] != lag["mmsi"]) & (new["mmsi"].notna() | lag["mmsi"].notna())
    print(f"  lag correction on vs off: {nm.sum()} detections paired differently")

    # The doppler_check outliers: what happens to those detections now?
    chk = pd.read_csv(PROJECT_ROOT / "data/processed/doppler_check.csv")
    bad = chk[chk["outlier"]]
    print(f"\ndoppler_check outliers ({len(bad)}):")
    fixed = 0
    for _, b in bad.iterrows():
        i = old.index[(old["scene"] == b["scene"]) & np.isclose(old["x"], b["det_x"])
                      & np.isclose(old["y"], b["det_y"])][0]
        nm_ = new.loc[i, "mmsi"]
        moved_to = ship_n.get((b["scene"], b["mmsi"]))
        verdict = ("same ship" if nm_ == b["mmsi"] else
                   f"detection paired to {int(nm_)}" if not pd.isna(nm_) else
                   "ship moved to another detection" if moved_to is not None else "pair dropped")
        fixed += verdict != "same ship"
        print(f"  {b['scene'][17:32]} mmsi {b['mmsi']:>10} {b['ship_type']:<10} "
              f"{b['sog']:5.1f} kn  -> {verdict}"
              + ("" if pd.isna(nm_) else f" (d2 {new.loc[i, 'match_d2']:.1f})"))
    print(f"  fixed (no longer paired to the same ship): {fixed} of {len(bad)}")

    def dist(s, name, unit="m", fmt=".0f"):
        s = s.dropna()
        print(f"  {name:48s} N {len(s):3d}  median {s.median():5{fmt}} {unit}  "
              f"90% {s.quantile(.9):5{fmt}} {unit}  max {s.max():5{fmt}} {unit}")
    print("\nresidual distance after matching:")
    dist(old.loc[o, "match_dist"], "old pairs, to AIS position (what old minimises)")
    dist(old.loc[o, "resid_pred"], "old pairs, to Doppler-predicted position")
    dist(new.loc[n, "resid_pred"], "new pairs, to Doppler-predicted position")
    dist(lag.loc[lag["mmsi"].notna(), "match_resid"], "new pairs with lag, to predicted")
    dist(np.sqrt(new.loc[n, "match_d2"]), "new pairs, Mahalanobis distance", "sigma", ".1f")

    # Chips: training rows = paired, not static, known length; class from ship type.
    tr_o = training_rows(old).set_index(["scene", "det_id"])
    tr_n = training_rows(new).set_index(["scene", "det_id"])
    both = tr_o.index.intersection(tr_n.index)
    cls_change = (tr_o.loc[both, "cls"] != tr_n.loc[both, "cls"]).sum()
    ship_change = (tr_o.loc[both, "mmsi"] != tr_n.loc[both, "mmsi"]).sum()
    print(f"\nCNN training rows: old {len(tr_o)}, new {len(tr_n)}")
    print(f"  in both: {len(both)}; of these {ship_change} change ship, {cls_change} change class")
    print(f"  only old (leave training): {len(tr_o.index.difference(tr_n.index))}, "
          f"only new (join training): {len(tr_n.index.difference(tr_o.index))}")
    len_change = (tr_o.loc[both, "length"] - tr_n.loc[both, "length"]).abs()
    print(f"  length label changes > 10 m: {(len_change > 10).sum()}")

    plot(old, new, o, n, examples, moved, params)
    print(f"\nwrote {OUT_DIR.relative_to(PROJECT_ROOT)}/ and {FIG.relative_to(PROJECT_ROOT)}")
    return 0


def pick_example(examples, moved):
    """The ship that moved to another detection with the biggest predicted shift."""
    best = None
    for scene, old, new, states in examples:
        for sc, mmsi in moved:
            if sc != scene:
                continue
            i_new = new.index[new["mmsi"] == mmsi][0]
            i_old = old.index[old["mmsi"] == mmsi][0]
            score = abs(new.loc[i_new, "pred_shift"])
            if best is None or score > best[0]:
                best = (score, scene, i_old, i_new, old, new, states)
    return best


def plot(old, new, o, n, examples, moved, params):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    fig.suptitle(f"Old (nearest AIS within 1 km) vs Doppler-aware matcher, "
                 f"{len(examples)} images, {len(old)} detections", x=0.01, ha="left")
    bins = np.arange(0, 1001, 25)
    a1.hist(old.loc[o, "match_dist"].clip(upper=999), bins=bins, color=GREY, alpha=.8,
            label=f"old pairs: distance to AIS position (N = {o.sum()})")
    a1.hist(old.loc[o, "resid_pred"].clip(upper=999), bins=bins, histtype="step", color=INK,
            lw=1.2, ls="--", label=f"old pairs: distance to Doppler-predicted position (N = {o.sum()})")
    a1.hist(new.loc[n, "resid_pred"].clip(upper=999), bins=bins, histtype="step", color=BLUE,
            lw=2, label=f"new pairs: distance to Doppler-predicted position (N = {n.sum()})")
    a1.set_xlabel("residual distance, detection to (predicted) AIS position (m; > 1 km drawn at 1 km)")
    a1.set_ylabel("number of pairs")
    a1.set_title("How far each detection is from the ship it is paired with", loc="left")
    a1.legend(frameon=False, loc="upper right")
    a1.grid(alpha=.2)

    ex = pick_example(examples, moved)
    if ex is None:
        a2.text(.5, .5, "no re-paired ship", ha="center", transform=a2.transAxes)
        fig.savefig(FIG, dpi=150)
        return
    _, scene, i_old, i_new, od, nd, states = ex
    pr = predict(states, params).assign(mmsi=states["mmsi"].values)
    sn = states[states["mmsi"] == nd.loc[i_new, "mmsi"]].iloc[0]
    pn = pr[pr["mmsi"] == sn["mmsi"]].iloc[0]
    # Centre the window between the AIS position and the predicted one.
    x0, y0, half = (sn["x"] + pn["px"]) / 2, (sn["y"] + pn["py"]) / 2, 700.0
    with rasterio.open(S1 / f"{scene}_vv_db.tif") as src:
        win = from_bounds(x0 - half, y0 - half, x0 + half, y0 + half, src.transform)
        img = src.read(1, window=win)
    lo, hi = np.nanpercentile(img, [2, 99.8])
    im = a2.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(-half, half, -half, half))
    fig.colorbar(im, ax=a2, fraction=0.046, label="VV amplitude, 20·log10(DN) (dB, uncalibrated)")
    a2.scatter(od.loc[i_old, "x"] - x0, od.loc[i_old, "y"] - y0, s=300, facecolors="none",
               edgecolors=ORANGE, lw=2,
               label=f"old matcher's detection ({od.loc[i_old, 'match_dist']:.0f} m from AIS)")
    a2.scatter(nd.loc[i_new, "x"] - x0, nd.loc[i_new, "y"] - y0, s=300, facecolors="none",
               edgecolors="lime", lw=2,
               label=f"new matcher's detection ({nd.loc[i_new, 'match_resid']:.0f} m from prediction)")
    a2.scatter(sn["x"] - x0, sn["y"] - y0, s=160, marker="+", color=BLUE, lw=2.5,
               label=f"AIS position: {sn['ship_type']}, {sn['sog']:.0f} kn")
    a2.annotate("", xy=(pn["px"] - x0, pn["py"] - y0), xytext=(sn["x"] - x0, sn["y"] - y0),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.8))
    a2.scatter(pn["px"] - x0, pn["py"] - y0, s=50, color=BLUE,
               label=f"predicted position (Doppler shift {pn['shift_az']:+.0f} m)")
    # 99.9% gate ellipse: covariance (along, across) rotated into the map.
    M = np.array([[pn["ae"], pn["re"]], [pn["an"], pn["rn"]]])
    S = M @ np.array([[pn["s_aa"], pn["s_ar"]], [pn["s_ar"], pn["s_rr"]]]) @ M.T
    w, v = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    r = np.sqrt(params.gate)
    a2.add_patch(Ellipse((pn["px"] - x0, pn["py"] - y0), 2 * r * np.sqrt(w[1]),
                         2 * r * np.sqrt(w[0]), angle=ang, fill=False, ls="--", color=BLUE,
                         lw=1.5, label=f"gate of the new pair ({params.gate_prob:.1%})"))
    a2.annotate("flight direction", xy=(half * .7 + 200 * pn["ae"], -half * .2 + 200 * pn["an"]),
                xytext=(half * .7, -half * .2), color="white", fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
    a2.set_xlim(-half, half); a2.set_ylim(-half, half)
    a2.set_xlabel("metres east of the window centre"); a2.set_ylabel("metres north of the window centre")
    a2.set_title(f"Example: a ship moved to the detection the Doppler shift predicts, "
                 f"{scene[17:32]} UTC", loc="left", fontsize=10)
    a2.legend(loc="upper left", fontsize=8, framealpha=.85)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    sys.exit(main())
