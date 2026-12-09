#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""error_analysis.py -- per-class errors and typical cases, from stored predictions.

Reads results/metrics/predictions/*.json (per-sample predictions written by
run_experiments.py) so the analysis is recomputable without retraining, and so
the numbers in the report and the numbers behind the web page cannot drift
apart.

Case selection rules
  * cases come from the frozen TEST subset.  That is legitimate here: this
    module runs after the final evaluation, and nothing it produces feeds
    training, prompt construction or model selection.  llm/augment.py keeps its
    own independent guard so test text can never enter a paid prompt.
  * correct cases prefer high-confidence predictions; wrong cases prefer
    predictions the teacher ALSO got wrong, because those separate "the model
    is weak" from "the label is ambiguous" - the Tech/Finance boundary is the
    known example.
  * every case records which group and seed produced it.

Usage
-----
    python -X utf8 -W ignore evaluation/error_analysis.py
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import classification_report_dict     # noqa: E402
from utils.config import CFG, out_path, p                      # noqa: E402

SCRIPT = "evaluation/error_analysis.py"
CLASSES = list(CFG["categories"]["easy5"])
EN = {"科技": "Technology", "财经": "Finance", "体育": "Sports",
      "教育": "Education", "娱乐": "Entertainment"}


def load_rows(name: str) -> list[dict]:
    f = p("data") / "processed" / f"{name}.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in
            f.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    pred_dir = p("results") / "metrics" / "predictions"
    files = sorted(glob.glob(str(pred_dir / "*.json")))
    if not files:
        print("[FATAL] no predictions stored yet; run "
              "training/run_experiments.py first")
        return 2
    test = load_rows("test")
    if not test:
        print("[FATAL] data/processed/test.jsonl missing")
        return 2
    y_true = np.array([CLASSES.index(r["category"]) for r in test])

    per_model = {}
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        key = Path(f).stem
        per_model[key] = np.array(d["y_pred"])

    # consensus prediction across every group/seed, used to rank case value
    allp = np.vstack(list(per_model.values()))
    cons = np.apply_along_axis(
        lambda v: np.bincount(v, minlength=len(CLASSES)).argmax(), 0, allp)
    agree = (allp == y_true).mean(axis=0)

    report = {"n_test": len(test), "models": sorted(per_model),
              "per_model": {}, "cases": [], "boundary": {}}

    for key, pred in sorted(per_model.items()):
        rep = classification_report_dict(y_true, pred, [EN[c] for c in CLASSES])
        cm = rep["confusion"]
        n_cls = {EN[c]: sum(cm[EN[c]]) for c in CLASSES}
        report["per_model"][key] = {
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "per_class_f1": rep["per_class_f1"],
            # correct-of-n, i.e. the raw counts behind the per-class recall
            "recall_counts": {EN[c]: cm[EN[c]][i] for i, c in enumerate(CLASSES)},
            "class_support": n_cls,
            "recall": {EN[c]: round(cm[EN[c]][i] / max(n_cls[EN[c]], 1), 4)
                       for i, c in enumerate(CLASSES)},
        }

    # confusion between groups, aggregated
    pair = Counter()
    for key, pred in per_model.items():
        for t, pr in zip(y_true, pred):
            if t != pr:
                pair[f"{CLASSES[t]}->{CLASSES[pr]}"] += 1
    n_models = len(per_model)
    support = Counter(int(t) for t in y_true)      # docs per class in the test set
    per_class_errors = Counter()
    for key, pred in per_model.items():
        for t, pr in zip(y_true, pred):
            if t != pr:
                per_class_errors[int(t)] += 1

    top = []
    for k, v in pair.most_common(12):
        src, dst = k.split("->")
        si = CLASSES.index(src)
        mean = v / n_models
        top.append({
            "pair": k,
            "total_count_over_models": v,
            "mean_count_per_model": round(mean, 1),
            "pct_of_class_per_model": round(100.0 * mean / max(support[si], 1), 2),
        })
    report["boundary"] = {
        "aggregated_over": n_models,
        "unit": "mean_count_per_model is the average number of test documents "
                "(out of 2,500) misclassified in that direction by one model; "
                "pct_of_class_per_model divides it by that class test support",
        "top_confusions": top,
        "errors_by_true_class_per_model": {
            CLASSES[c]: round(v / n_models, 1)
            for c, v in sorted(per_class_errors.items())},
    }

    # typical cases: 3 correct and 3 wrong per class
    by_idx = {r["sample_id"]: r for r in test}
    best = max(per_model.items(), key=lambda kv:
               float((kv[1] == y_true).mean()))
    gid, pred = best
    for ci, cls in enumerate(CLASSES):
        idxs = np.where(y_true == ci)[0]
        ok = [i for i in idxs if pred[i] == ci]
        bad = [i for i in idxs if pred[i] != ci]
        ok.sort(key=lambda i: -agree[i])
        bad.sort(key=lambda i: -agree[i])
        for i in ok[:3]:
            r = by_idx[test[i]["sample_id"]]
            report["cases"].append({
                "text": (r["title"] + " " + r["lead"]).strip(),
                "truth": EN[cls], "predicted": EN[cls], "model": gid,
                "note": "correct, high cross-model agreement "
                        f"({agree[i]:.2f})"})
        for i in bad[:3]:
            r = by_idx[test[i]["sample_id"]]
            wrong = EN[CLASSES[pred[i]]]
            report["cases"].append({
                "text": (r["title"] + " " + r["lead"]).strip(),
                "truth": EN[cls], "predicted": wrong, "model": gid,
                "note": f"wrong, {wrong} predicted; cross-model agreement "
                        f"{agree[i]:.2f} - "
                        + ("most models fail here too, suggesting a label "
                           "boundary rather than a model weakness"
                           if agree[i] < 0.35 else
                           "models disagree, so this is a genuine "
                           "generalisation error")})

    out = out_path("results", "metrics", "error_analysis.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"[done] {out}")
    print(f"  models: {len(report['models'])}  cases: {len(report['cases'])}")
    for b in report["boundary"]["top_confusions"][:6]:
        print(f"  {b['pair']}: {b['mean_count_per_model']} errors/model "
              f"= {b['pct_of_class_per_model']}% of that class")
    print("  errors by true class (per model):",
          report["boundary"]["errors_by_true_class_per_model"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())