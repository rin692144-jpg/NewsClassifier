#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""deploy_accuracy.py -- full test-set accuracy for every deployment runtime.

benchmark.py measures latency, size and a 64-document checkpoint-reproduction
sanity check.  It deliberately cannot answer the deployment question that
matters: does the ONNX / INT8 model KEEP the accuracy of the PyTorch model
on the complete frozen test set?  This script closes that gap.

For each runtime (torch FP32, onnxruntime FP32, onnxruntime INT8 dynamic):
  * every test document is run, batched, single process
  * accuracy / macro-F1 / per-class F1 are computed
  * argmax agreement and max probability difference are taken against the
    torch logits so a "fast but different" model can never masquerade as
    the evaluated one

The torch row is cross-checked against the best-seed row of
results/metrics/experiments.csv (the exported checkpoint IS that seed);
a mismatch is recorded loudly, not hidden.

Output:
  results/deployment/deployment_full_accuracy.json   (standalone)
  merged into results/deployment/deployment.json as "full_test_accuracy"

Usage:
    python -X utf8 -W ignore evaluation/deploy_accuracy.py --group M2b
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import out_path, p          # noqa: E402
from utils.dataio import load_subset          # noqa: E402
from utils.textclean import build_input       # noqa: E402

SCRIPT = "evaluation/deploy_accuracy.py"


def _softmax(a):
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _metrics(y, pred, classes):
    from evaluation.metrics import classification_report_dict
    rep = classification_report_dict(np.asarray(y), np.asarray(pred), classes)
    return {"accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"],
            "per_class_f1": rep.get("per_class_f1")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", default="M2b")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    from web.inference import load
    m = load(args.group)
    net, enc = m["net"], m["enc"]
    net.eval()
    classes = list(m["blob"]["labels"])
    form = m["blob"]["input_form"]
    seed = m["blob"].get("seed")

    rows = load_subset(ROOT, "test")
    texts = [build_input(r, form) for r in rows]
    y = np.array([classes.index(r["category"]) for r in rows])
    print(f"[info] test={len(rows)} docs, classes={classes}, "
          f"checkpoint seed={seed}", flush=True)

    X = enc.encode_batch(texts)[0]
    probs_t, preds_t = [], []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch):
            lg = net(X[i:i + args.batch]).numpy()
            pr = _softmax(lg)
            probs_t.append(pr)
            preds_t.append(pr.argmax(1))
    probs_t = np.concatenate(probs_t)
    preds_t = np.concatenate(preds_t)
    torch_metrics = _metrics(y, preds_t, classes)

    # cross-check against the formal matrix (same group, same seed row)
    match = {"group": args.group, "seed": seed, "expected": None,
             "got": torch_metrics["accuracy"], "matches": None}
    try:
        with open(out_path("results", "metrics", "experiments.csv"),
                  encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["group"] == args.group and seed is not None \
                        and r["seed"] == str(seed):
                    match["expected"] = float(r["accuracy"])
                    match["got_f1"] = torch_metrics["macro_f1"]
                    match["expected_f1"] = float(r["macro_f1"])
                    match["matches"] = (
                        abs(float(r["accuracy"]) - torch_metrics["accuracy"])
                        < 1e-9
                        and abs(float(r["macro_f1"]) - torch_metrics["macro_f1"])
                        < 1e-9)
                    break
    except FileNotFoundError:
        pass
    print(f"[check] torch row vs experiments.csv: {match}", flush=True)

    runtimes = {"torch_fp32": {**torch_metrics,
                               "agreement_vs_torch": 1.0,
                               "max_prob_abs_diff_vs_torch": 0.0}}

    ck = p("checkpoints")
    for key, fname in (("onnx_fp32", f"{args.group}.onnx"),
                       ("int8_quint8", f"{args.group}_int8.onnx")):
        path = ck / fname
        if not path.exists():
            runtimes[key] = {"status": "missing", "path": str(fname)}
            print(f"[warn] {fname} not found - run benchmark.py first",
                  flush=True)
            continue
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(path), so,
                                    providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        probs, preds = [], []
        for i in range(0, len(texts), args.batch):
            got = sess.run(None, {iname: X[i:i + args.batch].numpy()
                                  .astype("int64")})[0]
            pr = _softmax(got)
            probs.append(pr)
            preds.append(pr.argmax(1))
        probs = np.concatenate(probs)
        preds = np.concatenate(preds)
        mm = _metrics(y, preds, classes)
        agree = float((preds == preds_t).mean())
        diff = float(np.abs(probs - probs_t).max())
        runtimes[key] = {**mm, "agreement_vs_torch": round(agree, 6),
                         "max_prob_abs_diff_vs_torch": round(diff, 8)}
        print(f"[{key}] acc={mm['accuracy']:.4f} "
              f"macroF1={mm['macro_f1']:.4f} agree={agree:.4f} "
              f"maxdiff={diff:.2e}", flush=True)

    out = {
        "group": args.group,
        "checkpoint_seed": seed,
        "test_n": int(len(y)),
        "input_form": form,
        "max_len": int(enc.max_len),
        "runtimes": runtimes,
        "torch_matches_experiments_csv": match,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "all three rows are the SAME weights run in three "
                "runtimes over the complete frozen test set; agreement "
                "and max probability difference are against the torch "
                "logits computed in this process",
    }
    dst = out_path("results", "deployment", "deployment_full_accuracy.json")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"[done] {dst}", flush=True)

    dep = out_path("results", "deployment", "deployment.json")
    if dep.exists():
        d = json.loads(dep.read_text(encoding="utf-8"))
        d["full_test_accuracy"] = {
            "test_n": out["test_n"], "checkpoint_seed": seed,
            "runtimes": runtimes, "measured_at": out["measured_at"],
            "torch_matches_experiments_csv": match,
            "note": "benchmark.py's accuracy block stays as the 64-doc "
                    "reproduction check; this block is the full test set",
        }
        dep.write_text(json.dumps(d, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"[done] merged into {dep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
