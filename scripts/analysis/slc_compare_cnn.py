#!/usr/bin/env python
"""SLC pilot, second arm (experiment plan v2 §9): the self-supervised ResNet fine-tuned on each product.

Same 257 ships as scripts/analysis/slc_compare.py. Inputs, both covering 640 m x 640 m around the ship:
  GRD  the 64 x 64 px sigma0 chips at 10 m (VV, VH), as in training
  SLC  intensity |c|^2 averaged over 2 range samples, resampled (bilinear, on linear power) to a
       square 5 m ground grid (azimuth spacing, ground range = slant spacing / sin(incidence)),
       central 128 x 128 px, then dB and the same absolute normalisation ((dB - sea ref) / 10)
Model: ResNet-18 from the self-supervised backbone (models/ssl_resnet18_v2_backbone.pt), with the
tuned settings of the final model (outputs/tuning/resnet_ssl_best.json), class weights, rotations
and mirrors. Evaluation: leave-one-date-out over the 10 dates, 3 seeds, pooled out-of-fold
predictions; macro-F1, balanced accuracy, length MdAPE; paired date-cluster bootstrap of SLC - GRD;
same decision rule as the forest arm.

Writes outputs/slc_pilot/slc_compare_cnn.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from no_ship_sherlock.chips import SEA_REF_DB
from no_ship_sherlock.evaluate import cluster_draw, full_scores
from no_ship_sherlock.manifest import make_deterministic
from no_ship_sherlock.model import ResNetShip, augment, class_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRID_M, SIZE = 5.0, 128


def slc_to_grid(c, rg, az, inc):
    gr = rg / np.sin(np.radians(inc))
    out = []
    for ch, pol in zip(c, ("vv", "vh")):
        p = ndimage.uniform_filter(np.abs(ch) ** 2, size=(1, 2))
        g = ndimage.zoom(p, (az / GRID_M, gr / GRID_M), order=1)
        h, w = g.shape
        g = g[h // 2 - SIZE // 2:h // 2 + SIZE // 2, w // 2 - SIZE // 2:w // 2 + SIZE // 2]
        out.append((10 * np.log10(np.maximum(g, 1e-6)) - SEA_REF_DB[pol]) / 10.0)
    return np.stack(out).astype(np.float32)


def run(X, y, logL, dates, seed, p, device):
    P, Lp = np.zeros(len(y), int), np.zeros(len(y))
    for d in np.unique(dates):
        te = dates == d
        make_deterministic(seed)
        model = ResNetShip(4, pretrained=False)
        model.backbone.load_state_dict(torch.load(PROJECT_ROOT / "models/ssl_resnet18_v2_backbone.pt"))
        model = model.to(device)
        heads = [q for n, q in model.named_parameters() if not n.startswith("backbone")]
        opt = torch.optim.Adam([{"params": model.backbone.parameters(), "lr": p["lr"]},
                                {"params": heads, "lr": 10 * p["lr"]}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p["epochs"])
        ce = nn.CrossEntropyLoss(weight=class_weights(y[~te], 4).to(device))
        hub = nn.SmoothL1Loss()
        Xtr, ytr, Ltr = torch.tensor(X[~te]), torch.tensor(y[~te]), torch.tensor(logL[~te], dtype=torch.float32)
        for _ in range(p["epochs"]):
            model.train()
            order = torch.randperm(len(ytr))
            for s in range(0, len(order), p["batch"]):
                i = order[s:s + p["batch"]]
                a, b = model(augment(Xtr[i]).to(device))
                loss = ce(a, ytr[i].to(device)) + p["length_weight"] * hub(b, Ltr[i].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            a, b = model(torch.tensor(X[te]).to(device))
        P[te], Lp[te] = a.argmax(1).cpu().numpy(), np.exp(b.cpu().numpy())
    return P, Lp


def main() -> int:
    files = sorted((PROJECT_ROOT / "data/processed/slc_chips").glob("*.npz"))
    S = [np.load(f, allow_pickle=True) for f in files]
    cat = lambda f: np.concatenate([s[f] for s in S])  # noqa: E731
    G = np.load(PROJECT_ROOT / "data/processed/chips/chips_s0_vvvh_abs_v2.npz")
    gk = {f"{m}_{d}": i for i, (m, d) in enumerate(zip(G["mmsi"], G["date"]))}
    keys = [f"{m}_{d}" for m, d in zip(cat("mmsi"), cat("date"))]
    both = np.array([i for i, k in enumerate(keys) if k in gk])
    gi = np.array([gk[keys[i]] for i in both])
    Xs_raw = np.concatenate([s["X"] for s in S])[both]
    Xs = np.stack([slc_to_grid(c, r, a, n) for c, r, a, n in zip(
        Xs_raw, cat("range_spacing_m")[both], cat("az_spacing_m")[both], cat("incidence_deg")[both])])
    del Xs_raw
    Xg = G["X"][gi].astype(np.float32)
    y, L, dates = cat("cls")[both].astype(int), cat("length")[both].astype(float), cat("date")[both].astype(str)
    p = json.load(open(PROJECT_ROOT / "outputs/tuning/resnet_ssl_best.json"))["best"]["params"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(y)} ships, {len(set(dates))} dates; SLC grid {Xs.shape[1:]}, GRD {Xg.shape[1:]}", flush=True)
    oof, res = {}, {"n_ships": len(y), "params": p}
    for name, X in (("GRD", Xg), ("SLC", Xs)):
        preds, lens = [], []
        for seed in (0, 1, 2):
            P, Lp = run(X, y, np.log(L), dates, seed, p, device)
            preds.append(P)
            lens.append(Lp)
            print(f"  {name} seed {seed}: macro-F1 {full_scores(y, P, L, Lp)['macro_f1']:.3f}", flush=True)
        oof[name] = (preds, lens)
        sc = [full_scores(y, a, L, b) for a, b in zip(preds, lens)]
        res[name] = {k: float(np.mean([s[k] for s in sc])) for k in ("macro_f1", "balanced_accuracy", "accuracy",
                                                                    "length_mdape")}
        print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in res[name].items()), flush=True)
    rng = np.random.default_rng(0)
    m = lambda nm, i, k: np.mean([full_scores(y[i], a[i], L[i], b[i])[k] for a, b in zip(*oof[nm])])  # noqa: E731
    dF = []
    for _ in range(2000):
        i = cluster_draw(rng, dates)
        dF.append(m("SLC", i, "macro_f1") - m("GRD", i, "macro_f1"))
    ci = np.percentile(dF, [2.5, 97.5]).tolist()
    dmf = res["SLC"]["macro_f1"] - res["GRD"]["macro_f1"]
    rel = (res["GRD"]["length_mdape"] - res["SLC"]["length_mdape"]) / res["GRD"]["length_mdape"]
    res["SLC_minus_GRD"] = {"macro_f1": dmf, "macro_f1_ci95": ci, "length_relative_improvement": rel,
                            "decision_rule_met": bool((dmf >= 0.05 and ci[0] > 0) or rel >= 0.20)}
    print(f"SLC - GRD (ResNet): macro-F1 {dmf:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], length relative improvement "
          f"{100 * rel:+.0f}% -> decision rule met: {res['SLC_minus_GRD']['decision_rule_met']}")
    json.dump(res, open(PROJECT_ROOT / "outputs/slc_pilot/slc_compare_cnn.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
