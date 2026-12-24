#!/usr/bin/env python
"""Full validation report for experiment plan v2 (docs/experiment-plan-v2.md §5-§6).

For each run tag it reads outputs/runs/<tag>/test_predictions.npz (predictions on the
VALIDATION dates; the file name predates the protocol) and computes every score of the
plan for all ships, new vessels and seen vessels, with seed spread and a cluster
bootstrap over dates (and, for comparison, over ships). Then the pre-declared paired
comparisons: difference in macro-F1 and in median % length error with a paired cluster
bootstrap, an exact McNemar test (on the seeds' majority vote), and Benjamini-Hochberg
at 10% FDR across the comparisons.

Writes outputs/runs/report_<name>.{md,json}.

Example:
    python scripts/evaluation/report_v2.py --name v2 --train-chips chips_s0_vvvh_abs_v2.npz \\
        --tags resnet18_ssl_v2 ladder_forest_v2 ... \\
        --compare resnet18_ssl_v2:resnet18_scratch_v2 resnet18_ssl_v2:ladder_forest_v2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from no_ship_sherlock.chips import CLASSES
from no_ship_sherlock.evaluate import (benjamini_hochberg, cluster_draw, ece_reference, full_scores,
                                  mcnemar_exact, per_class_prf, summarise_full)
from no_ship_sherlock.splits import CALIBRATION, VALIDATION

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HEAD = ["macro_f1", "macro_f1_enough", "balanced_accuracy", "accuracy", "accuracy_minus_majority", "mcc", "log_loss", "log_loss_prior_corrected", "brier", "brier_prior_corrected", "ece", "ece_reference", "ece_prior_corrected", "length_mdape",
        "length_median_abs_m", "length_bias_m"]


def load(tag):
    p = np.load(PROJECT_ROOT / "outputs/runs" / tag / "test_predictions.npz")
    order = np.lexsort((p["mmsi"], p["date"]))
    out = {k: (p[k][:, order] if p[k].ndim > 1 and k in ("preds", "lens", "probs") else p[k][order])
           for k in p.files}
    return out


def fmt(k, s):
    pct = k in ("macro_f1", "macro_f1_enough", "ece_reference", "balanced_accuracy", "accuracy", "accuracy_minus_majority", "length_mdape",
                "ece", "ece_prior_corrected")
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.2f}")
    return f"{f(s['mean'])} ± {f(s['seed_sd'])} [{f(s['ci95'][0])}, {f(s['ci95'][1])}]"


def paired(a, b, n_boot, rng):
    """b - a on the same ships, resampling whole dates (identical draws for both)."""
    dates = a["date"]
    diffs = {"macro_f1": [], "length_mdape": []}
    def mean_scores(r, i):
        s = [full_scores(r["y"][i], p[i], r["true_len"][i], ln[i]) for p, ln in zip(r["preds"], r["lens"])]
        return {k: np.mean([x[k] for x in s]) for k in diffs}
    full_a, full_b = mean_scores(a, np.arange(len(dates))), mean_scores(b, np.arange(len(dates)))
    for _ in range(n_boot):
        i = cluster_draw(rng, dates)
        sa, sb = mean_scores(a, i), mean_scores(b, i)
        for k in diffs:
            diffs[k].append(sb[k] - sa[k])
    res = {}
    for k, v in diffs.items():
        v = np.array(v)
        better = v > 0 if k == "macro_f1" else v < 0
        res[k] = {"diff": float(full_b[k] - full_a[k]), "ci95": np.percentile(v, [2.5, 97.5]).tolist(),
                  "p_two_sided": float(min(1.0, 2 * min(better.mean(), 1 - better.mean())))}
    vote = lambda r: np.array([np.bincount(col, minlength=len(CLASSES)).argmax() for col in r["preds"].T])  # noqa: E731
    res["mcnemar_majority_vote"] = mcnemar_exact(vote(b) == b["y"], vote(a) == a["y"])
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--train-chips", required=True, help="chips the runs were trained on (for seen MMSIs)")
    parser.add_argument("--compare", nargs="*", default=[], help="pairs reference:candidate")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    tr = np.load(PROJECT_ROOT / "data/processed/chips" / args.train_chips)
    trn = ~np.isin(tr["date"], VALIDATION + CALIBRATION)
    train_mmsi = tr["mmsi"][trn]
    majority = int(np.bincount(tr["cls"][trn]).argmax())
    n_k = np.bincount(tr["cls"][trn], minlength=len(CLASSES))
    class_w = n_k.sum() / (len(CLASSES) * n_k)            # the weights used in training
    runs = {t: load(t) for t in args.tags}
    rep = {"runs": {}, "comparisons": {}}
    for t, r in runs.items():
        seen = np.isin(r["mmsi"], train_mmsi)
        rep["runs"][t] = {}
        for sub, m in (("all", np.ones(len(seen), bool)), ("new_vessels", ~seen), ("seen_vessels", seen)):
            probs = r["probs"][:, m] if "probs" in r else None
            _, summ = summarise_full(r["y"][m], r["true_len"][m], [p[m] for p in r["preds"]],
                                     [ln[m] for ln in r["lens"]], probs, groups=r["date"][m],
                                     n_boot=args.bootstrap, majority=majority)
            if probs is not None:
                ref = [ece_reference(pr) for pr in probs]
                summ["ece_reference"] = {"mean": float(np.mean(ref)), "seed_sd": float(np.std(ref)),
                                         "per_seed": ref, "ci95": [float(min(ref)), float(max(ref))]}
                # Prior correction: training with class weights w_k inflates rare classes'
                # probabilities by w_k; divide by w_k and renormalise (docs/methods.md §7).
                pc = probs / class_w
                pc /= pc.sum(-1, keepdims=True)
                _, sc = summarise_full(r["y"][m], r["true_len"][m], [p[m] for p in r["preds"]],
                                       [ln[m] for ln in r["lens"]], pc, groups=r["date"][m],
                                       n_boot=args.bootstrap)
                for k in ("log_loss", "brier", "ece"):
                    summ[f"{k}_prior_corrected"] = sc[k]
            per = [per_class_prf(r["y"][m], p[m], classes=range(len(CLASSES))) for p in r["preds"]]
            rep["runs"][t][sub] = {"n_chips": int(m.sum()), "n_dates": len(set(r["date"][m])),
                                   "n_vessels": len(set(r["mmsi"][m])), "summary": summ,
                                   "per_class": {c: {k: float(np.mean([x[k][i] for x in per]))
                                                     for k in ("precision", "recall", "f1")}
                                                 for i, c in enumerate(CLASSES)}}
        _, ship_level = summarise_full(r["y"], r["true_len"], list(r["preds"]), list(r["lens"]),
                                       n_boot=2000)
        rep["runs"][t]["all"]["ship_level_ci95_macro_f1"] = ship_level["macro_f1"]["ci95"]
        print(f"{t}: macro-F1 new vessels {fmt('macro_f1', rep['runs'][t]['new_vessels']['summary']['macro_f1'])}")

    rng = np.random.default_rng(0)
    for pair in args.compare:
        a, b = pair.split(":")
        rep["comparisons"][pair] = paired(runs[a], runs[b], min(args.bootstrap, 5000), rng)
    if rep["comparisons"]:
        ps = [c["macro_f1"]["p_two_sided"] for c in rep["comparisons"].values()]
        for (pair, c), ok in zip(rep["comparisons"].items(), benjamini_hochberg(ps, 0.10)):
            c["bh_fdr10_reject"] = bool(ok)

    L = [f"# Validation report `{args.name}` ({len(VALIDATION)} validation dates)", "",
         "Mean over 5 seeds ± seed sd [95% cluster bootstrap over dates]; percentages for macro-F1, "
         "balanced accuracy, accuracy, length MdAPE (median absolute % error) and ECE.",
         "",
         "* Intervals resample whole dates. With only 9 validation dates such intervals cover the truth about "
         "90% of the time in simulation, not 95%: read them as roughly 90% intervals.",
         "* The class set is fixed across bootstrap draws (draws missing a class are redrawn). "
         "`macro_f1_enough` averages F1 over the types with at least 10 ships in that subset (listed per table).",
         "* Class decisions are the argmax of the class-weighted model (they target balanced accuracy). "
         "The prior correction (÷ class weight) is applied only to the probabilities for log-loss, Brier and ECE.",
         "* `ece_reference` is the ECE a perfectly calibrated model would show on the same number of ships "
         "(labels drawn from its own probabilities; range over seeds): an ECE near it is no evidence of miscalibration.",
         ""]
    for sub in ("new_vessels", "all", "seen_vessels"):
        n = rep["runs"][args.tags[0]][sub]
        meta = n["summary"]["_meta"]
        cnt = ", ".join(f"{c} {k}" for c, k in zip(CLASSES, meta["class_counts"]))
        enough = ", ".join(CLASSES[i] for i in meta["classes_in_macro_f1_enough"])
        L += [f"## {sub.replace('_', ' ')} ({n['n_chips']} chips, {n['n_vessels']} vessels, {n['n_dates']} dates)", "",
              f"Ships per type: {cnt}. `macro_f1_enough` over: {enough}. "
              f"Redrawn bootstrap draws: {100 * meta['redrawn_share']:.0f}%.", "",
              "| run | " + " | ".join(HEAD) + " |", "|---|" + "---|" * len(HEAD)]
        for t in args.tags:
            s = rep["runs"][t][sub]["summary"]
            L.append(f"| {t} | " + " | ".join(fmt(k, s[k]) if k in s else "–" for k in HEAD) + " |")
        L += ["", f"Per type, {sub.replace('_', ' ')}: precision / recall / F1 (%)", "",
              "| run | " + " | ".join(f"{c} ({k})" for c, k in zip(CLASSES, meta["class_counts"])) + " |",
              "|---|" + "---|" * len(CLASSES)]
        for t in args.tags:
            pc = rep["runs"][t][sub]["per_class"]
            L.append(f"| {t} | " + " | ".join(f"{100 * v['precision']:.0f} / {100 * v['recall']:.0f} / "
                                              f"{100 * v['f1']:.0f}" for v in pc.values()) + " |")
        L.append("")
    if rep["comparisons"]:
        L += ["", "## Pre-declared comparisons (candidate − reference, all ships)", "",
              "| reference → candidate | Δ macro-F1 (pts) [95%] | p | Δ length MdAPE (pts) [95%] | McNemar p | BH 10% |",
              "|---|---|---|---|---|---|"]
        for pair, c in rep["comparisons"].items():
            m, l = c["macro_f1"], c["length_mdape"]
            L.append(f"| {pair.replace(':', ' → ')} | {100 * m['diff']:+.1f} [{100 * m['ci95'][0]:+.1f}, "
                     f"{100 * m['ci95'][1]:+.1f}] | {m['p_two_sided']:.3f} | {100 * l['diff']:+.1f} "
                     f"[{100 * l['ci95'][0]:+.1f}, {100 * l['ci95'][1]:+.1f}] | "
                     f"{c['mcnemar_majority_vote']['p']:.3f} | {'yes' if c['bh_fdr10_reject'] else 'no'} |")
    text = "\n".join(L)
    print(text)
    out = PROJECT_ROOT / f"outputs/runs/report_{args.name}"
    out.with_suffix(".md").write_text(text + "\n")
    json.dump(rep, open(out.with_suffix(".json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
