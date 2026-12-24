#!/usr/bin/env python
"""Full classifier report from saved validation predictions (no retraining needed).

For each run tag (outputs/runs/<tag>/test_predictions.npz, any model: CNN or
simple), prints and saves:
  * accuracy, balanced accuracy, macro-F1: mean over seeds ± seed sd [95% bootstrap interval]
  * per class: precision, recall, F1 (mean over seeds) and the number of validation ships

Writes outputs/runs/class_report_<name>.md and .json.

Example:
    python scripts/evaluation/class_report.py --name best --tags resnet18_ssl resnet18_scratch ladder_forest
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.evaluate import per_class_prf, summarise

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def report(tag: str, n_boot: int) -> dict:
    p = np.load(PROJECT_ROOT / "outputs/runs" / tag / "test_predictions.npz")
    _, summary = summarise(p["y"], p["true_len"], list(p["preds"]), list(p["lens"]), n_boot=n_boot)
    per = [per_class_prf(p["y"], pr, classes=range(len(CLASSES))) for pr in p["preds"]]
    classes = {c: {k: float(np.mean([r[k][i] for r in per])) for k in ("precision", "recall", "f1")}
               | {"support": int(per[0]["support"][i])} for i, c in enumerate(CLASSES)}
    return {"summary": summary, "per_class": classes, "n_seeds": len(p["preds"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    res = {t: report(t, args.bootstrap) for t in args.tags}
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    lines = ["| run | accuracy % | balanced accuracy % | macro-F1 |", "|---|---|---|---|"]
    for t, r in res.items():
        s = r["summary"]
        cell = lambda k, f: (f"{f(s[k]['mean'])} ± {f(s[k]['seed_sd'])} "  # noqa: E731
                             f"[{f(s[k]['ci95'][0])}, {f(s[k]['ci95'][1])}]")
        lines.append(f"| {t} | {cell('accuracy', pct)} | {cell('balanced_accuracy', pct)} | "
                     f"{cell('macro_f1', lambda v: f'{v:.3f}')} |")
    lines += ["", "Per class (mean over seeds): precision / recall / F1, validation ships in brackets", "",
              "| run | " + " | ".join(f"{c} ({res[args.tags[0]]['per_class'][c]['support']})"
                                      for c in CLASSES) + " |",
              "|---|" + "---|" * len(CLASSES)]
    for t, r in res.items():
        lines.append(f"| {t} | " + " | ".join(
            f"{pct(v['precision'])} / {pct(v['recall'])} / {v['f1']:.2f}"
            for v in r["per_class"].values()) + " |")
    text = "\n".join(lines)
    print(text)
    out = PROJECT_ROOT / "outputs/runs" / f"class_report_{args.name}"
    out.with_suffix(".md").write_text(text + "\n")
    json.dump(res, open(out.with_suffix(".json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
