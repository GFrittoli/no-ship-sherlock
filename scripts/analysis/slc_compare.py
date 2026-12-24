#!/usr/bin/env python
"""SLC pilot: does SLC tell ship types apart better than GRD? (experiment plan v2 §9)

Same ships in both products: the SLC chips (scripts/analysis/slc_chips.py) are joined with the GRD
chips (chips_s0_vvvh_abs_v2.npz) by (MMSI, date). Three feature sets, one model family
(random forest with class weights, the ladder's settings), so the difference is the data:

  GRD        the 9 hand-made features on GRD chips (src/no_ship_sherlock/features.py)
  SLC        the same 9 features measured on SLC intensity (metre-scaled blob, see below)
  SLC+phase  SLC plus 2 features that need the complex data: azimuth and range sub-look correlation

Evaluation: leave-one-date-out cross-validation over the pilot dates (each date is held
out once; its ships are predicted by a forest trained on the other dates), 5 seeds.
Pooled out-of-fold predictions -> macro-F1, balanced accuracy, length MdAPE, per-class
F1; paired cluster bootstrap over dates for SLC - GRD and SLC+phase - GRD.
Decision rule (fixed in the plan): propose a full SLC download only if macro-F1 improves by
>= 0.05 with the 95% interval above 0, or length MdAPE improves by >= 20% (relative).

SLC features: power |c|^2 smoothed over 1 line x 2 samples (~14 m x 7 m on the ground),
in dB; the blob is measured with pixel positions converted to metres (azimuth spacing,
ground-range spacing = slant spacing / sin(incidence)). Sub-look coherence: the azimuth
(or range) spectrum of the chip is split into two halves, giving two images of the same
scene seen from slightly different angles; for distributed sea clutter they decorrelate,
for a solid, man-made scatterer they stay coherent: gamma = |sum s1 s2*| / sqrt(sum|s1|^2 sum|s2|^2)
over the ship's pixels.

Writes outputs/slc_pilot/{slc_compare.json, slc_compare.md}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.evaluate import cluster_draw, full_scores, per_class_prf
from no_ship_sherlock.features import features_from_abs_chips

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def blob_metric(db, dy, dx, threshold=8.0, search_m=60.0, below_peak=12.0):
    """Length, width (m) and the ship mask, with anisotropic pixels of dy x dx metres.

    Single-look images have strong sidelobes (the -13 dB sinc streaks of bright points), so
    a pixel is "ship" only if it is both threshold dB above the sea AND within below_peak dB
    of the brightest pixel near the centre.
    """
    cy0, cx0 = db.shape[0] // 2, db.shape[1] // 2
    near = db[cy0 - max(1, int(search_m / dy)):cy0 + max(1, int(search_m / dy)) + 1,
              cx0 - max(1, int(search_m / dx)):cx0 + max(1, int(search_m / dx)) + 1]
    bright = (db > np.median(db) + threshold) & (db > near.max() - below_peak)
    cy, cx = db.shape[0] // 2, db.shape[1] // 2
    ry, rx = max(1, int(search_m / dy)), max(1, int(search_m / dx))
    box = np.s_[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1]
    if not bright[box].any():
        return dy, dx, np.zeros_like(bright)
    lab, _ = ndimage.label(bright, structure=np.ones((3, 3)))
    local = np.where(bright[box], db[box], -np.inf)
    r, k = np.unravel_index(np.argmax(local), local.shape)
    mask = lab == lab[cy - ry + r, cx - rx + k]
    rows, cols = np.nonzero(mask)
    if len(rows) < 2:
        return dy, dx, mask
    cov = np.cov(np.stack([rows * dy, cols * dx]))
    lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
    cell = np.sqrt(dy * dx)
    L, W = np.sqrt(12 * np.maximum(lam, 0) + cell**2)
    return float(L), float(W), mask


def sublook_correlation(c, mask, axis, pad=3):
    """Correlation of the two sub-look intensities along `axis` around the ship.

    The spectrum along `axis` is split at its energy centroid (TOPS spectra are not centred
    at zero frequency) into two halves: two looks at the scene from slightly different angles.
    Sea speckle in the two looks is independent (correlation ~ 0); a solid man-made scatterer
    looks the same in both (correlation ~ 1). Pearson correlation of |s1|^2 and |s2|^2 over
    the ship mask grown by `pad` pixels.
    """
    if mask.sum() < 3:
        return 0.0
    n = c.shape[axis]
    F = np.fft.fft(c, axis=axis)
    power = np.mean(np.abs(F) ** 2, axis=1 - axis)
    ang = np.angle(np.sum(power * np.exp(2j * np.pi * np.arange(n) / n)))
    centre = int(round(ang / (2 * np.pi) * n)) % n
    idx = (np.arange(n) - centre) % n                # frequency offset from the centroid
    half = (idx < n // 2)
    shape = [1, 1]
    shape[axis] = n
    s1 = np.fft.ifft(F * half.reshape(shape), axis=axis)
    s2 = np.fft.ifft(F * (~half).reshape(shape), axis=axis)
    m = ndimage.binary_dilation(mask, iterations=pad)
    a, b = np.abs(s1[m]) ** 2, np.abs(s2[m]) ** 2
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def slc_features(X, rg_spacing, az_spacing, inc_deg):
    out = []
    for c, rs, az, inc in zip(X, rg_spacing, az_spacing, inc_deg):
        gr = rs / np.sin(np.radians(inc))
        p = [ndimage.uniform_filter(np.abs(ch) ** 2, size=(1, 2)) for ch in c]
        vv, vh = (10 * np.log10(np.maximum(q, 1e-8)) for q in p)
        L, W, mask = blob_metric(vv, az, gr)
        sea_vv, sea_vh = float(np.median(vv)), float(np.median(vh))
        cy, cx = vv.shape[0] // 2, vv.shape[1] // 2
        box = np.s_[cy - 4:cy + 5, cx - 16:cx + 17]
        pv, ph = float(np.sort(vv[box].ravel())[-5:].mean()), float(np.sort(vh[box].ravel())[-5:].mean())
        ratio = float(np.mean(vh[mask] - vv[mask])) if mask.any() else ph - pv
        n_bright = float(np.log1p(mask.sum() * az * gr / 100.0))   # in 10 m x 10 m units, like GRD
        base = [np.log(L), np.log(W), pv, ph, sea_vv, sea_vh, pv - sea_vv, ratio, n_bright]
        # Sea sub-looks in these images are not independent (correlation ~0.6, though white noise
        # gives 0, checked): use the ship's correlation minus that of a sea strip of the same chip.
        sea = np.zeros_like(mask)
        sea[2:22, 20:120] = True
        phase = [sublook_correlation(c[0], mask, ax) - sublook_correlation(c[0], sea, ax, pad=0)
                 for ax in (0, 1)]
        out.append(base + phase)
    return np.array(out)


def lodo(F, y, logL, dates, seeds):
    """Leave-one-date-out predictions for every seed."""
    preds, lens = [], []
    for s in seeds:
        P, Lp = np.zeros(len(y), int), np.zeros(len(y))
        for d in np.unique(dates):
            te = dates == d
            clf = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=s,
                                         n_jobs=-1).fit(F[~te], y[~te])
            reg = RandomForestRegressor(300, min_samples_leaf=3, random_state=s, n_jobs=-1).fit(F[~te], logL[~te])
            P[te], Lp[te] = clf.predict(F[te]), np.exp(reg.predict(F[te]))
        preds.append(P)
        lens.append(Lp)
    return preds, lens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grd-chips", default="chips_s0_vvvh_abs_v2.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()

    files = sorted((PROJECT_ROOT / "data/processed/slc_chips").glob("*.npz"))
    S = [np.load(f, allow_pickle=True) for f in files]
    key = lambda m, d: [f"{a}_{b}" for a, b in zip(m, d)]  # noqa: E731
    sk = sum((key(s["mmsi"], s["date"]) for s in S), [])
    G = np.load(PROJECT_ROOT / "data/processed/chips" / args.grd_chips)
    gk = {k: i for i, k in enumerate(key(G["mmsi"], G["date"]))}
    both = [i for i, k in enumerate(sk) if k in gk]
    gi = np.array([gk[sk[i]] for i in both])
    cat = lambda f: np.concatenate([s[f] for s in S])  # noqa: E731
    Xs = np.concatenate([s["X"] for s in S])[both]
    y, length, dates = cat("cls")[both].astype(int), cat("length")[both].astype(float), cat("date")[both].astype(str)
    print(f"{len(files)} SLC images, {len(sk)} SLC ships, {len(both)} also in the GRD chips; "
          f"classes {np.bincount(y, minlength=4).tolist()}")

    F_grd = features_from_abs_chips(G["X"][gi], G["pols"], G["meas"][gi])
    F_slc_all = slc_features(Xs, cat("range_spacing_m")[both], cat("az_spacing_m")[both], cat("incidence_deg")[both])
    sets = {"GRD": F_grd, "SLC": F_slc_all[:, :9], "SLC+phase": F_slc_all}
    logL = np.log(length)
    res, oof = {"n_ships": len(both), "n_dates": len(set(dates)), "classes": CLASSES}, {}
    for name, F in sets.items():
        preds, lens = lodo(F, y, logL, dates, args.seeds)
        oof[name] = (preds, lens)
        sc = [full_scores(y, p, length, ln) for p, ln in zip(preds, lens)]
        per = [per_class_prf(y, p, classes=range(4)) for p in preds]
        res[name] = {k: float(np.mean([s[k] for s in sc])) for k in sc[0]} | {
            "per_class_f1": dict(zip(CLASSES, np.mean([r["f1"] for r in per], 0).tolist()))}
        print(f"{name:10s} macro-F1 {res[name]['macro_f1']:.3f}  balanced {res[name]['balanced_accuracy']:.3f}  "
              f"length MdAPE {100 * res[name]['length_mdape']:.1f}%")
    rng = np.random.default_rng(0)
    for cand in ("SLC", "SLC+phase"):
        dF, dL = [], []
        for _ in range(args.bootstrap):
            i = cluster_draw(rng, dates)
            m = lambda nm, k: np.mean([full_scores(y[i], p[i], length[i], ln[i])[k] for p, ln in zip(*oof[nm])])  # noqa: E731
            dF.append(m(cand, "macro_f1") - m("GRD", "macro_f1"))
            dL.append(m(cand, "length_mdape") - m("GRD", "length_mdape"))
        dmf = res[cand]["macro_f1"] - res["GRD"]["macro_f1"]
        rel = (res["GRD"]["length_mdape"] - res[cand]["length_mdape"]) / res["GRD"]["length_mdape"]
        ci = np.percentile(dF, [2.5, 97.5]).tolist()
        res[f"{cand}_minus_GRD"] = {"macro_f1": dmf, "macro_f1_ci95": ci,
                                    "length_mdape": res[cand]["length_mdape"] - res["GRD"]["length_mdape"],
                                    "length_mdape_ci95": np.percentile(dL, [2.5, 97.5]).tolist(),
                                    "length_relative_improvement": rel,
                                    "decision_rule_met": bool((dmf >= 0.05 and ci[0] > 0) or rel >= 0.20)}
        print(f"{cand} - GRD: macro-F1 {dmf:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], length MdAPE relative "
              f"improvement {100 * rel:+.0f}%  -> decision rule met: {res[f'{cand}_minus_GRD']['decision_rule_met']}")
    out = PROJECT_ROOT / "outputs/slc_pilot"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "slc_compare.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
