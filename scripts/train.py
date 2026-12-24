#!/usr/bin/env python
"""Train ShipNet on the chips (several random seeds) and score it on VALIDATION dates.

Reads data/processed/chips/<--chips> (from scripts/make_chips.py).
The validation set is every chip from --val-dates (whole images held out; default:
the 9 November dates of configs/splits.toml). They were called "test" before the
evaluation protocol (docs/evaluation-protocol.md): every score this script prints is a
VALIDATION score, used to choose between models. The sealed test dates are refused here;
only scripts/evaluate_test.py may score them, once.

Each seed is one complete training from a different random start. Training
noise shows up as the spread between seeds; test-set noise (only ~200 test
ships) as the bootstrap interval. Both are reported.

Writes, for --tag NAME:
    models/shipnet_NAME.pt                 weights of the seed-0 network
    outputs/runs/NAME/metrics.json          every score, per seed and summarised
    outputs/runs/NAME/training_curves.png   seed 0, epoch by epoch
    outputs/runs/NAME/test_results.png      confusion (all seeds) and lengths

Examples:
    python scripts/train.py --tag baseline                                  # original input
    python scripts/train.py --chips chips_s0.npz --tag s0                   # step 1
    python scripts/train.py --chips chips_s0_vvvh.npz --tag s0_vvvh         # step 2
    python scripts/train.py --chips chips_s0_vvvh.npz --scalars --tag s0_vvvh_meas  # step 3
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from straitwatch.chips import CLASSES, split_by_date  # noqa: E402
from straitwatch.evaluate import baselines as simple_rules, confusion, scores_of, summarise  # noqa: E402
from straitwatch.model import ResNetShip, ShipNet, augment, class_weights  # noqa: E402
from straitwatch.manifest import make_deterministic, refuse_overwrite, write_manifest  # noqa: E402
from straitwatch.splits import VALIDATION, assert_not_sealed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# All November images: 198 ships. Called "test" from run 2B until protocol-v1; now the
# VALIDATION set (configs/splits.toml). The old name is kept so other scripts still import it.
DEFAULT_TEST = VALIDATION
K = len(CLASSES)


def predict(model, X, S, device, batch: int = 256):
    """Class probabilities and predicted length (m) for every chip, in batches (eval mode, so
    batching does not change the result; all at once ran out of GPU memory on 1,588 chips)."""
    model.eval()
    P, L = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            scores, pred_logL = model(X[i:i + batch].to(device), S[i:i + batch].to(device))
            P.append(torch.softmax(scores, 1).cpu().numpy())
            L.append(np.exp(pred_logL.cpu().numpy()))
    return np.concatenate(P), np.concatenate(L)


def train_one(seed, Xtr, Str, ytr, Ltr, Xte, Ste, yte, Lte, args, device):
    if args.deterministic:
        make_deterministic(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if args.arch == "shipnet":
        model = ShipNet(K, in_ch=Xtr.shape[1], n_scalars=Str.shape[1]).to(device)
    else:
        model = ResNetShip(K, pretrained=args.arch == "resnet18_imagenet")
        if args.arch == "resnet18_ssl":
            # Start from the backbone learnt without labels on our own radar chips.
            model.backbone.load_state_dict(torch.load(PROJECT_ROOT / args.ssl_weights))
        model = model.to(device)
    w = class_weights(ytr.numpy(), K).to(device) if args.class_weights else None
    ce = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
    huber = nn.SmoothL1Loss()
    if args.arch in ("resnet18_imagenet", "resnet18_ssl"):
        # Fine-tuning: the pretrained layers move slowly (they already know useful
        # patterns), the new output layers learn 10x faster.
        heads = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
        opt = torch.optim.Adam([{"params": model.backbone.parameters(), "lr": args.lr},
                                {"params": heads, "lr": 10 * args.lr}], weight_decay=1e-4)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Cosine schedule: big steps at the start, ever smaller steps at the end,
    # so the weights settle instead of jumping around until the last epoch.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(ytr))
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            # Rotating/mirroring the image doesn't change length or width,
            # so the measured numbers go in unchanged.
            xb = augment(Xtr[idx]) if args.augment else Xtr[idx]
            scores, pred_logL = model(xb.to(device), Str[idx].to(device))
            loss = ce(scores, ytr[idx].to(device)) + (args.length_weight if args.length_head else 0.0) * huber(
                pred_logL, Ltr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        p_tr, l_tr = predict(model, Xtr, Str, device)
        p_te, l_te = predict(model, Xte, Ste, device)
        tr = scores_of(ytr.numpy(), p_tr.argmax(1), np.exp(Ltr.numpy()), l_tr)
        te = scores_of(yte.numpy(), p_te.argmax(1), np.exp(Lte.numpy()), l_te)
        history.append((total / len(ytr), tr["accuracy"], te["accuracy"],
                        tr["length_mae_median"], te["length_mae_median"]))
        if epoch % 10 == 0 or epoch == 1:
            print(f"  seed {seed} epoch {epoch:3d}  loss {total / len(ytr):.3f}  "
                  f"acc train {tr['accuracy']:.0%} test {te['accuracy']:.0%}  "
                  f"length err train {tr['length_mae_median']:.0f} m "
                  f"test {te['length_mae_median']:.0f} m", flush=True)
    p_te, l_te = predict(model, Xte, Ste, device)
    return model, p_te.argmax(1), l_te, np.array(history)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", default="chips.npz", help="file in data/processed/chips/")
    parser.add_argument("--tag", required=True, help="name of this experiment (output folder)")
    parser.add_argument("--channels", type=int, nargs="*", default=None,
                        help="which image layers to use (default: all in the file)")
    parser.add_argument("--ssl-weights", default="models/ssl_resnet18_backbone.pt",
                        help="backbone from scripts/pretrain_ssl.py (for --arch resnet18_ssl)")
    parser.add_argument("--arch", choices=["shipnet", "resnet18_imagenet", "resnet18_scratch",
                                           "resnet18_ssl"],
                        default="shipnet", help="our small CNN, or ResNet-18 pretrained on "
                        "ImageNet (transfer learning), or the same ResNet-18 from random weights")
    parser.add_argument("--scalars", action="store_true",
                        help="also give the network the measured log length and log width")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="starting learning rate; it then decreases smoothly to 0")
    parser.add_argument("--length-weight", type=float, default=1.0,
                        help="how much the length error counts next to the class error")
    parser.add_argument("--val-dates", "--test-dates", dest="test_dates", nargs="+",
                        default=DEFAULT_TEST, help="validation dates (old name: --test-dates)")
    parser.add_argument("--drop-dates", nargs="*", default=[],
                        help="dates left out completely (use the real test dates here "
                             "while tuning on validation dates passed as --test-dates)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--no-class-weights", dest="class_weights", action="store_false",
                        help="plain cross-entropy (every ship counts the same)")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="ablation: soften the one-hot targets (robustness to label noise)")
    parser.add_argument("--no-length-head", dest="length_head", action="store_false",
                        help="ablation: train the class head only (length loss weight 0)")
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="no random rotations/mirrors during training")
    parser.add_argument("--train-dates-frac", type=float, default=1.0,
                        help="use only this fraction of the training dates (learning curve); "
                             "the dates are drawn at random with --dates-seed")
    parser.add_argument("--dates-seed", type=int, default=0)
    parser.add_argument("--holdout", default=None,
                        help="chips of another strait (e.g. data/processed/great_belt/chips/"
                             "chips_s0_vvvh_abs.npz): every seed is also scored there, never trained on")
    parser.add_argument("--calib-dates", nargs="*", default=[],
                        help="dates kept out of training AND test: the model's answers on them "
                             "calibrate the uncertainty (scripts/conformal.py)")
    parser.add_argument("--deterministic", action="store_true",
                        help="identical numbers on rerun (slower GPU kernels)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow reusing an existing --tag (scratch runs only)")
    args = parser.parse_args()
    refuse_overwrite(PROJECT_ROOT / "outputs/runs" / args.tag, args.overwrite)
    write_manifest(PROJECT_ROOT / "outputs/runs" / args.tag, args,
                   [PROJECT_ROOT / "data/processed/chips" / args.chips]
                   + ([PROJECT_ROOT / args.ssl_weights] if args.arch == "resnet18_ssl" else []))

    d = dict(np.load(PROJECT_ROOT / "data/processed/chips" / args.chips))
    keep = ~np.isin(d["date"], args.drop_dates)
    d = {k: (v[keep] if v.ndim and len(v) == len(keep) else v) for k, v in d.items()}
    X = d["X"] if d["X"].ndim == 4 else d["X"][:, None]       # (N, C, 64, 64)
    if args.channels is not None:
        X = X[:, args.channels]
    assert_not_sealed(d["date"], f"chips file {args.chips}")
    test = split_by_date(d["date"], args.test_dates)
    if args.train_dates_frac < 1.0:
        # Learning curve: keep a random subset of the training DATES (whole images),
        # leave the test dates as they are.
        train_dates = np.array(sorted(set(d["date"][~test])))
        rng = np.random.default_rng(args.dates_seed)
        n = max(1, round(args.train_dates_frac * len(train_dates)))
        chosen = rng.choice(train_dates, n, replace=False)
        use = test | np.isin(d["date"], chosen)
        X, d = X[use], {k: (v[use] if v.ndim and len(v) == len(use) else v) for k, v in d.items()}
        test = test[use]
    calib = np.isin(d["date"], args.calib_dates)
    train = ~test & ~calib
    X = torch.tensor(X)
    y = torch.tensor(d["cls"], dtype=torch.long)
    logL = torch.tensor(np.log(d["length"]), dtype=torch.float32)
    if args.scalars:
        # log metres, then standardised with the TRAINING mean and spread only
        # (using test numbers here would leak information from the test set).
        S = np.log(d["meas"])
        mu, sd = S[train].mean(0), S[train].std(0)
        S = torch.tensor((S - mu) / sd, dtype=torch.float32)
    else:
        S = torch.zeros(len(y), 0)
    if args.holdout:
        # Another strait: same layers, scalars standardised with the Øresund TRAINING numbers.
        h = np.load(PROJECT_ROOT / args.holdout)
        assert_not_sealed(h["date"], f"hold-out chips {args.holdout}")
        Xho = torch.tensor(h["X"][:, args.channels] if args.channels is not None else h["X"])
        Sho = (torch.tensor((np.log(h["meas"]) - mu) / sd, dtype=torch.float32) if args.scalars
               else torch.zeros(len(Xho), 0))
        probs_ho, lens_ho = [], []
    Xtr, Str, ytr, Ltr = X[train], S[train], y[train], logL[train]
    Xte, Ste, yte, Lte = X[test], S[test], y[test], logL[test]
    Xca, Sca = X[calib], S[calib]
    print(f"[{args.tag}] chips {args.chips}, layers {X.shape[1]}, scalars {S.shape[1]}")
    print(f"train {len(ytr)} chips ({len(set(d['date'][train]))} dates), "
          f"test {len(yte)} chips ({len(set(d['date'][test]))} dates)"
          + (f", calibration {int(calib.sum())} chips" if calib.any() else ""))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    y_te, true_len = yte.numpy(), np.exp(Lte.numpy())
    preds, lens, per_seed, hist0 = [], [], [], None
    probs_te, probs_ca, lens_ca = [], [], []
    for seed in args.seeds:
        model, pred, pred_len, hist = train_one(seed, Xtr, Str, ytr, Ltr, Xte, Ste, yte, Lte,
                                                args, device)
        preds.append(pred)
        lens.append(pred_len)
        probs_te.append(predict(model, Xte, Ste, device)[0])
        if args.holdout:
            ph, lh = predict(model, Xho, Sho, device)
            probs_ho.append(ph)
            lens_ho.append(lh)
        if calib.any():
            pc, lc = predict(model, Xca, Sca, device)
            probs_ca.append(pc)
            lens_ca.append(lc)
        per_seed.append(scores_of(y_te, pred, true_len, pred_len))
        print(f"  seed {seed}: " + ", ".join(f"{k} {v:.3f}" for k, v in per_seed[-1].items()))
        # Every seed's weights (audit §7: never keep only one), for scripts/evaluate_test.py.
        (PROJECT_ROOT / "models" / args.tag).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), PROJECT_ROOT / f"models/{args.tag}/seed{seed}.pt")
        if hist0 is None:
            hist0 = hist
            torch.save(model.state_dict(), PROJECT_ROOT / f"models/shipnet_{args.tag}.pt")

    # Simple rules (need no learning), then scores with error bars (math.md §25).
    baselines = simple_rules(ytr.numpy(), y_te, np.exp(Ltr.numpy()), true_len, K)
    majority = baselines["majority_class"]
    per_seed, summary = summarise(y_te, true_len, preds, lens, n_boot=args.bootstrap)
    names = list(summary)
    conf = confusion(y_te, preds, K)

    out = PROJECT_ROOT / "outputs/runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    # Every seed's test predictions, so two runs can be compared ship by ship
    # (scripts/paired_compare.py).
    np.savez(out / "test_predictions.npz", y=y_te, true_len=true_len, preds=np.array(preds),
             lens=np.array(lens), probs=np.array(probs_te), date=d["date"][test],
             mmsi=d["mmsi"][test])
    if calib.any():
        np.savez(out / "calib_predictions.npz", y=d["cls"][calib], true_len=d["length"][calib],
                 probs=np.array(probs_ca), lens=np.array(lens_ca), date=d["date"][calib],
                 mmsi=d["mmsi"][calib])
    holdout = None
    if args.holdout:
        preds_ho = [p.argmax(1) for p in probs_ho]
        _, holdout = summarise(h["cls"], h["length"], preds_ho, lens_ho, n_boot=args.bootstrap)
        np.savez(out / "holdout_predictions.npz", y=h["cls"], true_len=h["length"],
                 preds=np.array(preds_ho), lens=np.array(lens_ho), probs=np.array(probs_ho),
                 date=h["date"], mmsi=h["mmsi"])
        print(f"\nHOLD-OUT STRAIT ({args.holdout}, {len(h['cls'])} ships): "
              + ", ".join(f"{k} {v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                          for k, v in holdout.items()))
    json.dump({"arch": args.arch, "channels": args.channels, "scalars": bool(args.scalars),
               "scalar_mu": mu.tolist() if args.scalars else None,
               "scalar_sd": sd.tolist() if args.scalars else None, "seeds": args.seeds,
               "in_ch": int(X.shape[1]), "chips": args.chips},
              open(PROJECT_ROOT / f"models/{args.tag}/recipe.json", "w"), indent=1)
    json.dump({"tag": args.tag, "chips": args.chips, "holdout_chips": args.holdout,
               "holdout_summary": holdout, "class_weights": args.class_weights,
               "augment": args.augment, "train_dates_frac": args.train_dates_frac,
               "label_smoothing": args.label_smoothing, "length_head": args.length_head,
               "calib_dates": args.calib_dates, "arch": args.arch, "layers": int(X.shape[1]),
               "scalars": int(S.shape[1]), "n_train": int(len(ytr)), "n_test": int(len(yte)),
               "test_dates": args.test_dates, "seeds": args.seeds, "epochs": args.epochs,
               "lr": args.lr, "per_seed": per_seed, "summary": summary,
               "baselines": baselines, "majority_class": CLASSES[majority],
               "confusion_all_seeds": conf.tolist(), "classes": CLASSES},
              open(out / "metrics.json", "w"), indent=1)

    print(f"\nVALIDATION [{args.tag}] ({len(y_te)} ships, {len(args.seeds)} seeds; "
          "mean ± seed sd [95% bootstrap interval])")
    fmt = {"accuracy": "{:.1%}", "balanced_accuracy": "{:.1%}", "macro_f1": "{:.3f}",
           "length_mae_median": "{:.1f} m"}
    for k in names:
        s = summary[k]
        print(f"  {k:20s} {fmt[k].format(s['mean'])} ± {fmt[k].format(s['seed_sd'])} "
              f"[{fmt[k].format(s['ci95'][0])}, {fmt[k].format(s['ci95'][1])}]")
    print(f"  always '{CLASSES[majority]}' accuracy {baselines['always_majority_accuracy']:.1%}, "
          f"chance balanced accuracy {1 / K:.0%}, always-median length error "
          f"{baselines['always_median_length_mae']:.1f} m")
    print("  confusion summed over seeds (rows = true, columns = predicted):")
    print("            " + " ".join(f"{c[:6]:>7s}" for c in CLASSES))
    for c, row in zip(CLASSES, conf):
        print(f"  {c:9s} " + " ".join(f"{v:7d}" for v in row))

    h = hist0
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    fig.suptitle(f"[{args.tag}] training curves, seed {args.seeds[0]} "
                 "(one point per epoch = one pass over the training chips)")
    ax[0].plot(h[:, 0]); ax[0].set_title("training loss"); ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("cross-entropy + w × Huber(log length) (no unit)")
    ax[1].plot(h[:, 1], label="train"); ax[1].plot(h[:, 2], label="validation")
    ax[1].axhline(baselines["always_majority_accuracy"], ls="--", c="gray",
                  label=f"always {CLASSES[majority]}")
    ax[1].set_title("class accuracy"); ax[1].legend(); ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("fraction of chips with the right class")
    ax[2].plot(h[:, 3], label="train"); ax[2].plot(h[:, 4], label="validation")
    ax[2].axhline(baselines["always_median_length_mae"], ls="--", c="gray", label="always median")
    ax[2].set_title("median length error"); ax[2].legend(); ax[2].set_xlabel("epoch")
    ax[2].set_ylabel("median |predicted − AIS length| (m)")
    fig.savefig(out / "training_curves.png", dpi=110, bbox_inches="tight")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle(f"[{args.tag}] results on the validation dates "
                 f"({len(y_te)} ships × {len(args.seeds)} seeds)")
    rowfrac = conf / conf.sum(1, keepdims=True)
    im = ax[0].imshow(rowfrac, cmap="Blues", vmin=0, vmax=1)
    ax[0].set_xticks(range(K), CLASSES); ax[0].set_yticks(range(K), CLASSES)
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true (AIS)")
    for i in range(K):
        for j in range(K):
            ax[0].text(j, i, f"{rowfrac[i, j]:.0%}", ha="center", va="center",
                       color="white" if rowfrac[i, j] > 0.6 else "black")
    ax[0].set_title(f"confusion, share of each true class "
                    f"(balanced acc {summary['balanced_accuracy']['mean']:.0%})")
    fig.colorbar(im, ax=ax[0], fraction=0.046, label="fraction of the true class's validation ships")
    ax[1].scatter(true_len, lens[0], s=15, label=f"validation ship (seed {args.seeds[0]})")
    lim = [0, max(true_len.max(), lens[0].max()) * 1.05]
    ax[1].plot(lim, lim, "k--", lw=1, label="perfect prediction (1:1)")
    ax[1].legend(loc="upper left"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("AIS length (m)"); ax[1].set_ylabel("predicted length (m)")
    ax[1].set_title(f"length (median error {summary['length_mae_median']['mean']:.0f} m)")
    fig.savefig(out / "test_results.png", dpi=110, bbox_inches="tight")
    print(f"\nSaved models/shipnet_{args.tag}.pt and {out.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
