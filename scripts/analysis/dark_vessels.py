#!/usr/bin/env python
"""Find dark-vessel candidates: moving detections that no AIS ship explains.

For every processed image it takes the detections that are not static and
have no AIS partner, and checks each against the look-alikes in
src/no_ship_sherlock/dark.py (fragment, radar ambiguity, AIS ship nearby, image
edge, too weak). What survives is a dark candidate. Then:

  * injection test: the same checks are run on the AIS-paired ships, as if their
    AIS were missing. The share that survives is how many real dark ships the
    checks would keep (their "recall");
  * every dark candidate gets a type set and a length interval from the random
    forest + conformal prediction (trained on the training dates, calibrated on
    the 7 October calibration dates, as in scripts/evaluation/conformal.py).

Writes outputs/dark/dark_detections.csv (every unpaired detection, with its
reason), outputs/dark/dark_candidates.csv, outputs/dark/summary.json and three
figures (ambiguity offsets, map, sizes and types).

Example:
    python scripts/analysis/dark_vessels.py
"""

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402

from no_ship_sherlock.chips import CLASSES, cut_chip, measure_blob, scene_date  # noqa: E402
from no_ship_sherlock.conformal import (calibrate_length, calibrate_sets,  # noqa: E402
                                   length_interval, prediction_sets)
from no_ship_sherlock.dark import REASONS, ambiguity_offsets, explain, first_reason  # noqa: E402
from no_ship_sherlock.doppler import azimuth_unit, range_unit  # noqa: E402
from no_ship_sherlock.features import features_from_abs_chips, ship_features  # noqa: E402
from no_ship_sherlock.s1_geometry import SceneGeometry  # noqa: E402
from no_ship_sherlock.splits import CALIBRATION, VALIDATION, is_sealed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def prfs_of(safe_zip) -> np.ndarray:
    """The pulse repetition frequencies (Hz) of the three IW sub-swaths."""
    with zipfile.ZipFile(safe_zip) as zf:
        name = next(n for n in zf.namelist()
                    if re.search(r"/annotation/s1[^/]*-vv-[^/]*\.xml$", n))
        text = zf.read(name).decode()
    return np.array(sorted(set(float(v) for v in re.findall(r"<prf>([^<]+)</prf>", text))))


def classifier():
    """Forest + conformal thresholds from the labelled ships (same split as before)."""
    d = dict(np.load(PROJECT_ROOT / "data/processed/chips/chips_s0_vvvh_abs.npz"))
    F = features_from_abs_chips(d["X"], d["pols"], d["meas"])
    test, cal = np.isin(d["date"], VALIDATION), np.isin(d["date"], CALIBRATION)
    train = ~test & ~cal
    clf = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced",
                                 random_state=0, n_jobs=-1).fit(F[train], d["cls"][train])
    reg = RandomForestRegressor(300, min_samples_leaf=3, random_state=0,
                                n_jobs=-1).fit(F[train], np.log(d["length"][train]))
    qc = calibrate_sets(clf.predict_proba(F[cal]), d["cls"][cal], 0.1, per_class=True)
    ql = calibrate_length(np.exp(reg.predict(F[cal])), d["length"][cal], 0.1)
    ais_len = d["meas"][:, 0]
    return clf, reg, qc, ql, ais_len, d["cls"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ais-m", type=float, default=1500.0)
    parser.add_argument("--min-pixels", type=int, default=8)
    args = parser.parse_args()

    dets = pd.read_csv(PROJECT_ROOT / "data/processed/detections_all.csv")
    # Sealed test images (configs/splits.toml) are never scored here.
    dets = dets[~is_sealed(dets["scene"].map(scene_date))]
    out = PROJECT_ROOT / "outputs/dark"
    out.mkdir(parents=True, exist_ok=True)
    rows, inj_rows, offsets, scene_info = [], [], [], {}
    for scene, D in dets.groupby("scene"):
        safe_zip = PROJECT_ROOT / f"data/raw/s1/{scene}.SAFE.zip"
        with rasterio.open(PROJECT_ROOT / f"data/processed/s1/{scene}_vv_db.tif") as src:
            b = src.bounds
        bounds = (b.left, b.bottom, b.right, b.top)
        geom = SceneGeometry(safe_zip)
        g = geom.at([(b.left + b.right) / 2], [(b.bottom + b.top) / 2]).iloc[0]
        amb = ambiguity_offsets(g["ground_speed"], g["fm_rate"], prfs_of(safe_zip))
        scene_info[scene] = {"heading": float(g["heading"]), "ambiguity_m": amb.tolist()}
        ais = pd.read_csv(PROJECT_ROOT / f"data/processed/labels/{scene}.csv")
        paired = set(D["mmsi"].dropna().astype("int64"))
        free_ais = ais[~ais["mmsi"].isin(paired)][["x", "y"]].to_numpy(float)
        moving = D[~D["static"].astype(bool)]
        unpaired = moving[moving["mmsi"].isna()]
        f = explain(unpaired, D, free_ais, g["heading"], amb, bounds,
                    ais_m=args.ais_m, min_pixels=args.min_pixels)
        rows.append(pd.concat([unpaired, f], axis=1))
        # Injection test: pretend the paired ships had no AIS.
        real = moving[moving["mmsi"].notna()]
        inj_rows.append(explain(real, D, free_ais, g["heading"], amb, bounds,
                                ais_m=args.ais_m, min_pixels=args.min_pixels))
        # Offsets from every unpaired detection to every >= 10 dB brighter one,
        # in the satellite's frame (along-track, across-track).
        ax, ay = azimuth_unit(g["heading"])
        rx, ry = range_unit(g["heading"])
        for _, c in unpaired.iterrows():
            o = D[D["peak_db"] >= c["peak_db"] + 10]
            dx, dy = c["x"] - o["x"].to_numpy(), c["y"] - o["y"].to_numpy()
            near = np.hypot(dx, dy) < 9000
            offsets.append(np.column_stack([(dx * ax + dy * ay)[near], (dx * rx + dy * ry)[near]]))
    U = pd.concat(rows)
    U["reason"] = first_reason(U)
    # Distance to land (m), from the shared sea mask on the same 10 m grid: not a
    # reason to drop a detection, but harbours and marinas cluster near the shore.
    from scipy.ndimage import distance_transform_edt
    with rasterio.open(PROJECT_ROOT / "data/processed/s1/sea_mask.tif") as src:
        dist = distance_transform_edt(src.read(1) > 0) * 10.0
    r = np.clip(U["row"].round().astype(int), 0, dist.shape[0] - 1)
    c = np.clip(U["col"].round().astype(int), 0, dist.shape[1] - 1)
    U["dist_land_m"] = dist[r, c]
    U["date"] = U["scene"].map(scene_date)
    inj = pd.concat(inj_rows)
    offsets = np.vstack(offsets)

    # Type set and length interval for each dark candidate.
    clf, reg, qc, ql, ais_meas_len, ais_cls = classifier()
    C = U[U["dark_candidate"]].copy()
    feats, ok = [], []
    for scene, group in C.groupby("scene"):
        imgs = {}
        for pol in ("vv", "vh"):
            with rasterio.open(PROJECT_ROOT / f"data/processed/s1/{scene}_{pol}_s0.tif") as src:
                imgs[pol] = src.read(1)
        for i, r in group.iterrows():
            vv = cut_chip(imgs["vv"], r["row"], r["col"])
            vh = cut_chip(imgs["vh"], r["row"], r["col"])
            if vv is None or vh is None:
                continue
            L, W = measure_blob(vv)
            feats.append(ship_features(vv, vh, L, W))
            ok.append(i)
    C = C.loc[ok]
    F = np.stack(feats)
    P = clf.predict_proba(F)
    sets = prediction_sets(P, qc)
    lo, hi = length_interval(np.exp(reg.predict(F)), ql)
    C["measured_length_m"] = np.exp(F[:, 0])
    C["pred_type"] = [CLASSES[k] for k in P.argmax(1)]
    C["type_set_90"] = ["/".join(c for c, s in zip(CLASSES, row) if s) for row in sets]
    C["pred_length_m"] = np.exp(reg.predict(F))
    C["length_lo_m"], C["length_hi_m"] = lo, hi
    for k, c in enumerate(CLASSES):
        C[f"p_{c}"] = P[:, k]

    keep_cols = ["scene", "date", "x", "y", "row", "col", "n_pixels", "peak_db", "length_px",
                 "dist_land_m"]
    U[keep_cols + REASONS + ["reason", "parent_az_offset"]].to_csv(out / "dark_detections.csv", index=False)
    C[keep_cols + ["measured_length_m", "pred_type", "type_set_90", "pred_length_m",
                   "length_lo_m", "length_hi_m"] + [f"p_{c}" for c in CLASSES]].to_csv(
        out / "dark_candidates.csv", index=False)

    counts = U["reason"].value_counts().to_dict()
    survive = float(inj["dark_candidate"].mean())
    summary = {
        "images": int(dets["scene"].nunique()),
        "unpaired_moving_detections": int(len(U)),
        "first_reason_counts": counts,
        "flag_rates_unpaired": {r: float(U[r].mean()) for r in REASONS},
        "injection_test": {"paired_ships": int(len(inj)), "survive_all_checks": survive,
                           "flag_rates": {r: float(inj[r].mean()) for r in REASONS}},
        "dark_candidates": int(len(C)),
        "dark_per_image_median": float(C.groupby("scene").size().reindex(
            dets["scene"].unique(), fill_value=0).median()),
        "candidate_pred_type": C["pred_type"].value_counts().to_dict(),
        "candidate_single_answer_share": float((sets.sum(1) == 1).mean()),
        "candidates_within_1500m_of_land": float((C["dist_land_m"] < 1500).mean()),
        "unpaired_within_1500m_of_land_by_reason": U.assign(near=U["dist_land_m"] < 1500)
            .groupby("reason")["near"].mean().to_dict(),
        "candidate_measured_length_median_m": float(C["measured_length_m"].median()),
        "ais_measured_length_median_m": float(np.median(ais_meas_len)),
        "estimated_real_dark_ships": float(len(C) / survive) if survive else None,
        "scenes": scene_info,
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}, indent=1))

    # Figure 1: where do the brighter neighbours sit? A pile-up at the predicted
    # ambiguity distance along track (and ~0 across) is the ghost signature.
    amb_all = np.concatenate([v["ambiguity_m"] for v in scene_info.values()])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    fig.suptitle("Faint unpaired detections vs every ≥10 dB brighter detection within 9 km "
                 f"({len(offsets)} pairs, {summary['images']} images)")
    h = axs[0].hist2d(offsets[:, 0] / 1e3, offsets[:, 1] / 1e3, bins=[90, 90],
                      range=[[-9, 9], [-9, 9]], cmap="magma", cmin=1)
    fig.colorbar(h[3], ax=axs[0], label="number of pairs per 200 m × 200 m cell")
    axs[0].set_xlabel("along-track offset, faint − bright (km)")
    axs[0].set_ylabel("across-track (range) offset (km)")
    axs[0].set_title("offset map (satellite frame)")
    sel = np.abs(offsets[:, 1]) < 300
    axs[1].hist(offsets[sel, 0] / 1e3, bins=180, range=(-9, 9), color="tab:blue")
    for k, a in enumerate(sorted(set(np.round(amb_all, -2)))):
        for s in (-1, 1):
            axs[1].axvline(s * a / 1e3, ls="--", c="tab:red", lw=0.8,
                           label="predicted ambiguity distance" if (k == 0 and s == 1) else None)
    axs[1].set_xlabel("along-track offset (km), pairs within 300 m across-track")
    axs[1].set_ylabel("number of pairs per 100 m bin")
    axs[1].set_title("along-track profile"); axs[1].legend(fontsize=8)
    fig.savefig(out / "ambiguity_offsets.png", dpi=110, bbox_inches="tight")

    # Figure 2: map of all unpaired detections by reason, on the sea mask.
    with rasterio.open(PROJECT_ROOT / "data/processed/s1/sea_mask.tif") as src:
        sea, b = src.read(1), src.bounds
    fig, ax = plt.subplots(figsize=(7, 11), layout="constrained")
    ax.imshow(sea > 0, cmap="Blues", alpha=0.35, extent=[b.left / 1e3, b.right / 1e3,
                                                          b.bottom / 1e3, b.top / 1e3])
    colours = {"fragment": "tab:gray", "ambiguity": "tab:purple", "ais_nearby": "tab:green",
               "edge": "tab:olive", "weak": "lightgray", "dark candidate": "tab:red"}
    for reason, c in colours.items():
        s = U[U["reason"] == reason]
        ax.scatter(s["x"] / 1e3, s["y"] / 1e3, s=12 if reason == "dark candidate" else 5, c=c,
                   label=f"{reason} ({len(s)})", zorder=3 if reason == "dark candidate" else 2)
    ax.set_xlabel("easting, UTM 33N (km)"); ax.set_ylabel("northing, UTM 33N (km)")
    ax.set_title(f"Unpaired moving detections, {summary['images']} images\n"
                 "colour = first reason that explains it; blue = sea")
    ax.legend(loc="lower left", fontsize=8, markerscale=2)
    fig.savefig(out / "dark_map.png", dpi=110, bbox_inches="tight")

    # Figure 3: sizes and predicted types of dark candidates vs AIS ships.
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    fig.suptitle(f"{len(C)} dark candidates compared with the {len(ais_meas_len)} AIS-paired ships")
    bins = np.logspace(1, np.log10(400), 30)
    axs[0].hist(ais_meas_len, bins=bins, density=True, alpha=0.5, label="AIS-paired ships")
    axs[0].hist(C["measured_length_m"], bins=bins, density=True, alpha=0.5, label="dark candidates")
    axs[0].set_xscale("log"); axs[0].set_xlabel("length measured on the image (m, log scale)")
    axs[0].set_ylabel("share per metre (density)"); axs[0].legend(); axs[0].set_title("size")
    x = np.arange(len(CLASSES))
    ais_share = np.bincount(ais_cls, minlength=len(CLASSES)) / len(ais_cls)
    dark_share = C["pred_type"].value_counts().reindex(CLASSES, fill_value=0).to_numpy() / len(C)
    axs[1].bar(x - 0.2, ais_share, 0.4, label="AIS ships (true type)")
    axs[1].bar(x + 0.2, dark_share, 0.4, label="dark candidates (forest's top guess)")
    axs[1].set_xticks(x, CLASSES); axs[1].set_ylabel("share of ships")
    axs[1].set_title("type"); axs[1].legend()
    fig.savefig(out / "dark_sizes_types.png", dpi=110, bbox_inches="tight")
    print("Saved outputs/dark/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
