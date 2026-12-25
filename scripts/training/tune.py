#!/usr/bin/env python
"""Equal-budget random search with grouped cross-validation over training dates.

configs/search_v2.toml declares, per model family, the search space and the budget
(written before any trial). For each trial: sample the hyperparameters, run the family's
script (train.py or baseline_ladder.py) once per fold with that fold's training dates as
--val-dates and the validation + calibration dates dropped, average macro-F1 over folds.
Every trial is appended to outputs/tuning/<family>.jsonl; the best is written to
outputs/tuning/<family>_best.json. Fold runs are deleted after reading (disk).

Example:
    python scripts/training/tune.py --family forest
"""

import argparse
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from no_ship_sherlock.splits import CALIBRATION, VALIDATION, assert_not_sealed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIAL = {"script", "rung", "arch", "ssl_weights"}


def sample(space: dict, rng) -> dict:
    out = {}
    for k, spec in space.items():
        if k in SPECIAL:
            continue
        if "log" in spec:
            out[k] = float(np.exp(rng.uniform(*np.log(spec["log"]))))
        elif "uniform" in spec:
            out[k] = float(rng.uniform(*spec["uniform"]))
        elif "int" in spec:
            out[k] = int(rng.integers(spec["int"][0], spec["int"][1] + 1))
        else:
            out[k] = spec["choice"][rng.integers(len(spec["choice"]))]
            out[k] = out[k].item() if hasattr(out[k], "item") else out[k]
    return out


def folds_of(dates, n: int, seed: int) -> list[list[str]]:
    train_dates = sorted(set(dates) - set(VALIDATION) - set(CALIBRATION))
    order = np.random.default_rng(seed).permutation(train_dates)
    return [sorted(order[i::n].tolist()) for i in range(n)]


def run_fold(fam: dict, params: dict, chips: str, fold: list[str], tag: str) -> float:
    drop = VALIDATION + CALIBRATION
    if fam["script"] == "ladder":
        cmd = ["scripts/training/baseline_ladder.py", "--chips", chips, "--rungs", fam["rung"], "--seeds", "0",
               "--suffix", tag, "--params", json.dumps(params), "--val-dates", *fold,
               "--drop-dates", *drop, "--overwrite"]
        run_tag = fam["rung"] + tag
    else:
        cmd = ["scripts/training/train.py", "--chips", chips, "--arch", fam["arch"], "--seeds", "0",
               "--tag", tag, "--val-dates", *fold, "--drop-dates", *drop, "--bootstrap", "10",
               "--overwrite", "--lr", str(params["lr"]), "--epochs", str(params["epochs"]),
               "--batch", str(params["batch"]), "--length-weight", str(params["length_weight"])]
        if "ssl_weights" in fam:
            cmd += ["--ssl-weights", fam["ssl_weights"]]
        run_tag = tag
    subprocess.run([sys.executable, *cmd], cwd=PROJECT_ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    out = PROJECT_ROOT / "outputs/runs" / run_tag
    score = json.load(open(out / "metrics.json"))["per_seed"][0]["macro_f1"]
    shutil.rmtree(out)
    shutil.rmtree(PROJECT_ROOT / "models" / run_tag, ignore_errors=True)
    (PROJECT_ROOT / f"models/shipnet_{run_tag}.pt").unlink(missing_ok=True)
    return float(score)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True)
    parser.add_argument("--config", default="configs/search_v2.toml")
    args = parser.parse_args()
    cfg = tomllib.load(open(PROJECT_ROOT / args.config, "rb"))
    tdir = PROJECT_ROOT / cfg.get("out_dir", "outputs/tuning")   # v3: outputs/tuning_v3
    fam = cfg["family"][args.family]
    d = np.load(PROJECT_ROOT / "data/processed/chips" / cfg["chips"])
    assert_not_sealed(d["date"], cfg["chips"])
    folds = folds_of(d["date"], cfg["folds"], cfg["fold_seed"])
    rng = np.random.default_rng(1000 + sorted(cfg["family"]).index(args.family))
    log = tdir / f"{args.family}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    trials = [json.loads(line) for line in open(log)] if log.exists() else []
    planned = [sample(fam, rng) for _ in range(cfg["budget"])]   # all trials fixed up front
    for t in range(len(trials), cfg["budget"]):   # resumes after an interruption
        params = planned[t]
        scores = [run_fold(fam, params, cfg["chips"], f, f"_tune_{args.family}_{t}_f{k}")
                  for k, f in enumerate(folds)]
        rec = {"trial": t, "params": params, "fold_macro_f1": scores, "macro_f1": float(np.mean(scores))}
        with open(log, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        trials.append(rec)
        print(f"[{args.family}] trial {t}: {params} -> macro-F1 {rec['macro_f1']:.3f} "
              f"(folds {', '.join(f'{s:.3f}' for s in scores)})", flush=True)
    best = max(trials, key=lambda r: r["macro_f1"])
    json.dump({"family": args.family, "best": best, "n_trials": len(trials), "folds": folds},
              open(tdir / f"{args.family}_best.json", "w"), indent=1)
    print(f"[{args.family}] best: {best['params']} macro-F1 {best['macro_f1']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
