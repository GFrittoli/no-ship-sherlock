#!/usr/bin/env python
"""Self-supervised pretraining of ResNet-18 on unlabelled radar chips (SimCLR).

Reads data/processed/chips/unlabelled.npz (scripts/dataset/make_unlabelled_chips.py):
training dates only, no labels. Each step takes a batch of chips, makes two
random SAR views of each (src/no_ship_sherlock/ssl.py), and trains the network so the
two views of a chip match each other and not the other chips (NT-Xent loss).

Memory: mixed precision (float16 activations) and --batch 128 (256 views of
128 x 128 px) keep the GPU under ~4 GB of its 6 GB; the chips sit in RAM (~3k x
2 x 80 x 80 floats, well under 1 GB).

Writes models/ssl_resnet18_backbone.pt (for train.py --arch resnet18_ssl),
outputs/runs/ssl_pretrain/loss.png and a log line per epoch.

Example:
    python scripts/training/pretrain_ssl.py --epochs 300
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from no_ship_sherlock.model import ResNetShip  # noqa: E402
from no_ship_sherlock.ssl import SimCLR, nt_xent, sar_views  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chips", default="unlabelled.npz")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="models/ssl_resnet18_backbone.pt")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    d = np.load(PROJECT_ROOT / "data/processed/chips" / args.chips)
    X = torch.tensor(d["X"])
    print(f"{len(X)} unlabelled chips from {len(set(d['date']))} dates, "
          f"kinds {dict(zip(*np.unique(d['kind'], return_counts=True)))}")
    device = "cuda"
    net = ResNetShip(pretrained=False)               # random start: no ImageNet, no labels
    model = SimCLR(net.backbone, net.prepare).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler()
    X = X.to(device)
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(X), device=device)
        total, n = 0.0, 0
        for start in range(0, len(order) - args.batch + 1, args.batch):   # full batches only
            xb = X[order[start:start + args.batch]]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nt_xent(model(sar_views(xb)), model(sar_views(xb)), args.temperature)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            n += 1
        sched.step()
        history.append(total / n)
        if epoch % 10 == 0 or epoch == 1:
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"epoch {epoch:4d}  loss {total / n:.3f}  (chance {np.log(2 * args.batch - 1):.2f})"
                  f"  GPU peak {mem:.1f} GB  {time.time() - t0:.0f} s", flush=True)

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    torch.save(model.backbone.state_dict(), out)
    run = PROJECT_ROOT / "outputs/runs/ssl_pretrain"
    run.mkdir(parents=True, exist_ok=True)
    json.dump({"chips": args.chips, "n_chips": int(len(X)), "epochs": args.epochs,
               "batch": args.batch, "lr": args.lr, "temperature": args.temperature,
               "loss": history}, open(run / "history.json", "w"))
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.plot(range(1, len(history) + 1), history, label="NT-Xent loss")
    ax.axhline(np.log(2 * args.batch - 1), ls="--", c="gray",
               label=f"random guessing: ln(2·{args.batch} − 1) = {np.log(2 * args.batch - 1):.2f}")
    ax.set_xlabel("epoch (one pass over the unlabelled chips)")
    ax.set_ylabel("contrastive loss (no unit; lower = views matched better)")
    ax.set_title(f"Self-supervised pretraining on {len(X)} unlabelled chips")
    ax.legend()
    fig.savefig(run / "loss.png", dpi=110, bbox_inches="tight")
    print(f"Saved {args.out} and outputs/runs/ssl_pretrain/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
