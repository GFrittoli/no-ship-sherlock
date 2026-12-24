#!/usr/bin/env python
"""THE ONLY script allowed to score the sealed test sets (docs/evaluation-protocol.md).

For each frozen model (models/<tag>/seed*.pt + recipe.json from scripts/training/train.py) it
scores a sealed chips file (scripts/dataset/make_chips.py --sealed), and:
  * refuses unless configs/splits.toml is frozen and the code is at or after protocol-v1;
  * refuses to score the same model on the same set twice (unless --force, which is logged);
  * appends to outputs/test_access_log.jsonl: time, git commit, set, tag, SHA-256 of every
    weight file, so every look at the test set is on record;
  * reports all ships, new vessels (MMSI never in the model's training chips) and seen
    vessels, with a cluster bootstrap over dates.
Writes outputs/test/<set>/<tag>/{metrics.json, predictions.npz}.

Example (once, at the end):
    python scripts/evaluation/evaluate_test.py --set oresund_test \\
        --chips data/processed/chips/sealed_s0_vvvh_abs.npz --tags resnet18_ssl_v2 ladder_forest_v2
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.evaluate import per_class_prf, summarise
from no_ship_sherlock.model import ResNetShip, ShipNet
from no_ship_sherlock.splits import SPLITS, VALIDATION, CALIBRATION, is_sealed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG = PROJECT_ROOT / "outputs/test_access_log.jsonl"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models(tag: str, device: str):
    rec = json.load(open(PROJECT_ROOT / f"models/{tag}/recipe.json"))
    models = []
    for s in rec["seeds"]:
        if rec["arch"] == "shipnet":
            m = ShipNet(len(CLASSES), in_ch=rec["in_ch"],
                        n_scalars=len(rec["scalar_mu"]) if rec["scalars"] else 0)
        else:
            m = ResNetShip(len(CLASSES), pretrained=False)
        m.load_state_dict(torch.load(PROJECT_ROOT / f"models/{tag}/seed{s}.pt", map_location=device))
        models.append(m.to(device).eval())
    return rec, models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=["oresund_test", "great_belt_test"])
    parser.add_argument("--chips", required=True, help="sealed chips file (make_chips.py --sealed)")
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--force", action="store_true", help="score again (logged as forced)")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    if SPLITS["status"] != "frozen":
        raise SystemExit("configs/splits.toml is not frozen")
    if subprocess.run(["git", "merge-base", "--is-ancestor", "protocol-v1", "HEAD"],
                      cwd=PROJECT_ROOT).returncode != 0:
        raise SystemExit("HEAD does not contain the protocol-v1 tag")
    if git("status", "--porcelain", "--", "src", "scripts", "configs"):
        raise SystemExit("uncommitted changes in src/, scripts/ or configs/: commit first")
    done = [json.loads(line) for line in open(LOG)] if LOG.exists() else []

    h = np.load(PROJECT_ROOT / args.chips)
    if not is_sealed(h["date"]).all():
        raise SystemExit("this chips file contains non-sealed dates")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for tag in args.tags:
        if any(e["set"] == args.set and e["tag"] == tag for e in done) and not args.force:
            raise SystemExit(f"{tag} was already scored on {args.set} (see {LOG}); use --force")
        rec, models = load_models(tag, device)
        X = torch.tensor(h["X"][:, rec["channels"]] if rec["channels"] is not None else h["X"])
        S = (torch.tensor((np.log(h["meas"]) - rec["scalar_mu"]) / np.array(rec["scalar_sd"]),
                          dtype=torch.float32) if rec["scalars"] else torch.zeros(len(X), 0))
        probs, lens = [], []
        with torch.no_grad():
            for m in models:
                p, logL = [], []
                for i in range(0, len(X), 256):
                    a, b = m(X[i:i + 256].to(device), S[i:i + 256].to(device))
                    p.append(torch.softmax(a, 1).cpu().numpy())
                    logL.append(b.cpu().numpy())
                probs.append(np.concatenate(p))
                lens.append(np.exp(np.concatenate(logL)))
        preds = [p.argmax(1) for p in probs]
        tr = np.load(PROJECT_ROOT / "data/processed/chips" / rec["chips"])
        train_mmsi = tr["mmsi"][~np.isin(tr["date"], VALIDATION + CALIBRATION)]
        seen = np.isin(h["mmsi"], train_mmsi)
        res = {}
        for name, m in (("all", np.ones(len(seen), bool)), ("new_vessels", ~seen), ("seen_vessels", seen)):
            _, summ = summarise(h["cls"][m], h["length"][m], [p[m] for p in preds],
                                [ln[m] for ln in lens], n_boot=args.bootstrap, groups=h["date"][m])
            per = [per_class_prf(h["cls"][m], p[m], classes=range(len(CLASSES))) for p in preds]
            res[name] = {"n": int(m.sum()), "n_dates": len(set(h["date"][m])),
                         "n_vessels": len(set(h["mmsi"][m])), "summary": summ,
                         "per_class": {c: {k: float(np.mean([r[k][i] for r in per]))
                                           for k in ("precision", "recall", "f1")}
                                       for i, c in enumerate(CLASSES)}}
            print(f"{args.set} {tag} [{name}, {m.sum()} chips]: " + ", ".join(
                f"{k} {v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for k, v in summ.items()))
        out = PROJECT_ROOT / "outputs/test" / args.set / tag
        out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "metrics.json", "w"), indent=1)
        np.savez(out / "predictions.npz", y=h["cls"], true_len=h["length"], preds=np.array(preds),
                 lens=np.array(lens), probs=np.array(probs), date=h["date"], mmsi=h["mmsi"])
        entry = {"time": dt.datetime.now(dt.timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"),
                 "set": args.set, "chips": args.chips, "tag": tag, "forced": args.force,
                 "weights_sha256": {p.name: sha256(p) for p in sorted((PROJECT_ROOT / "models" / tag).glob("seed*.pt"))}}
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "a") as fh:
            fh.write(json.dumps(entry) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
