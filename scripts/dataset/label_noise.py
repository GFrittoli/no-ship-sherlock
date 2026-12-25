#!/usr/bin/env python
"""Label-noise checks on the v2 training labels (experiment plan v2 §8). Nothing here is scored.

Three flags per labelled chip (training + calibration + validation dates; sealed never loaded):
  inconsistent  the same MMSI carries a different class, or a length differing by > 20%, on another date
                (AIS static data is typed in by crews, so this is a lower bound on AIS errors)
  near_gate     the AIS pairing was among the 5% least certain (largest Doppler-aware matcher distance
                match_d2): the detection may belong to a neighbouring ship
  cl_flag       confident learning (Northcutt et al. 2021): out-of-fold class probabilities from a random
                forest on the 9 measured features (5 folds grouped by date); a chip is flagged if the
                probability of its given label is below that class's average self-confidence while
                another class is above its own threshold

Then an audit sheet for a manual check against a public ship register: 100 chips drawn at random
(gives an unbiased label-error rate with a Clopper-Pearson interval) + 100 flagged chips (tests
whether the flags find errors). Columns to fill: register_type, register_length_m, verdict.

Writes outputs/label_noise/{label_noise.json, flags.csv, audit_sheet.csv}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.features import features_from_abs_chips

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", default="chips_s0_vvvh_abs_v2.npz")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    d = np.load(PROJECT_ROOT / "data/processed/chips" / args.chips)
    df = pd.DataFrame({k: d[k] for k in ("mmsi", "date", "scene", "cls", "length", "ship_type")})

    # 1. Same vessel, different labels on different dates
    g = df.groupby("mmsi")
    n_cls = g["cls"].transform("nunique")
    rel = g["length"].transform(lambda s: (s.max() - s.min()) / s.median())
    df["inconsistent"] = (n_cls > 1) | (rel > 0.2)

    # 2. Least certain AIS pairings
    dets = pd.read_csv(PROJECT_ROOT / "data/processed/detections_all.csv",
                       usecols=["scene", "mmsi", "match_d2", "match_dist"]).dropna(subset=["mmsi"])
    dets["mmsi"] = dets["mmsi"].astype("int64")
    df = df.merge(dets.drop_duplicates(["scene", "mmsi"]), on=["scene", "mmsi"], how="left")
    gate = df["match_d2"].quantile(0.95)
    df["near_gate"] = df["match_d2"] >= gate

    # 3. Confident learning with out-of-fold forest probabilities
    F = features_from_abs_chips(d["X"], d["pols"], d["meas"])
    y = df["cls"].to_numpy()
    P = np.zeros((len(y), len(CLASSES)))
    for tr, te in GroupKFold(5).split(F, y, df["date"]):
        clf = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced",
                                     random_state=args.seed, n_jobs=-1).fit(F[tr], y[tr])
        P[te] = clf.predict_proba(F[te])
    thr = np.array([P[y == k, k].mean() for k in range(len(CLASSES))])
    above = P >= thr
    above[np.arange(len(y)), y] = False
    df["cl_flag"] = (P[np.arange(len(y)), y] < thr[y]) & above.any(1)
    df["cl_suggested"] = [CLASSES[int(np.argmax(np.where(a, p, -1)))] if f else "" for a, p, f
                          in zip(above, P, df["cl_flag"])]
    df["p_given"] = P[np.arange(len(y)), y]

    out = PROJECT_ROOT / "outputs/label_noise"
    out.mkdir(parents=True, exist_ok=True)
    flags = ["inconsistent", "near_gate", "cl_flag"]
    df["n_flags"] = df[flags].sum(axis=1)
    summ = {"n_chips": len(df), "n_vessels": int(df["mmsi"].nunique()), "match_d2_gate_95pct": float(gate)}
    for f in flags:
        summ[f] = {"share": float(df[f].mean()),
                   "by_class": {c: float(df.loc[df["cls"] == k, f].mean()) for k, c in enumerate(CLASSES)}}
    summ["any_flag_share"] = float((df["n_flags"] > 0).mean())
    summ["overlap_inconsistent_and_cl"] = float((df["inconsistent"] & df["cl_flag"]).mean())
    df.to_csv(out / "flags.csv", index=False)

    rng = np.random.default_rng(args.seed)
    rand = df.sample(100, random_state=args.seed).assign(sample="random")
    rest = df.drop(rand.index)
    flagged = rest[rest["n_flags"] > 0].sort_values(["n_flags", "p_given"], ascending=[False, True])
    flagged = flagged.groupby("cls", group_keys=False).head(25)
    flagged = pd.concat([flagged, rest[rest["n_flags"] > 0].drop(flagged.index)]).head(100).assign(sample="flagged")
    sheet = pd.concat([rand, flagged]).sample(frac=1, random_state=int(rng.integers(1e9)))
    cols = ["sample", "mmsi", "date", "ship_type", "length", "inconsistent", "near_gate", "cl_flag", "cl_suggested"]
    sheet = sheet[cols].rename(columns={"ship_type": "ais_type", "length": "ais_length_m"})
    sheet["register_type"] = ""
    sheet["register_length_m"] = ""
    sheet["verdict"] = ""   # ok / wrong_type / wrong_length / not_found
    sheet.to_csv(out / "audit_sheet.csv", index=False)
    json.dump(summ, open(out / "label_noise.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
