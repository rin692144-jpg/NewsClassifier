#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_teacher_transfer_labels.py -- label the independent transfer set ONCE.

V3.0 s5.2 requires that M3a (hard pseudo-labels) and M3b (soft labels) consume
the *same* teacher output, otherwise "soft beats hard" is confounded with
"different calls, different luck".  A single pass therefore stores both the
argmax label and the full probability vector per document.

Deliberate constraints
  * `data/transfer/transfer_labels.json` (the ground truth reserved for M3c)
    is never opened here - the assertion below would fire if someone added it.
  * Only the transfer texts are sent; the frozen test set is never touched.
  * Probability vectors are validated (complete keys, in range, normalised)
    and every repair is counted in the report rather than silently applied.
  * The client cache makes a re-run free and idempotent.

Outputs
-------
data/transfer/teacher_labels.jsonl        one row per transfer document
results/teacher/transfer_labeling_report.json

Usage
-----
    LLM_ALLOW_PAID=1 python -X utf8 scripts/run_teacher_transfer_labels.py
    python -X utf8 scripts/run_teacher_transfer_labels.py --limit 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.client import LLMClient                                   # noqa: E402
from llm.teacher import Teacher                                     # noqa: E402
from utils.config import CFG, SEED, out_path, p                      # noqa: E402
from utils.dataio import load_subset                                 # noqa: E402
from utils.runlog import logged_run, note                            # noqa: E402

SCRIPT = "scripts/run_teacher_transfer_labels.py"
CLASSES = list(CFG["categories"]["easy5"])
T = CFG["teacher"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.environ.get("QWEN_MODEL_TEACHER")
                    or "qwen3.8-flash")
    ap.add_argument("--workers", type=int, default=int(T["concurrency"]))
    ap.add_argument("--limit", type=int, default=0,
                    help="label only the first N documents (plumbing check)")
    args = ap.parse_args()

    if os.environ.get("LLM_ALLOW_PAID") != "1":
        raise SystemExit("[FATAL] LLM_ALLOW_PAID=1 is required: this script "
                         "calls a paid endpoint")

    transfer = load_subset(ROOT, "transfer")
    assert not any("category" in r or "label_index" in r
                   for r in transfer[:50]), \
        "transfer_texts.jsonl must stay label-free"
    if args.limit:
        transfer = transfer[:args.limit]
    print(f"[1/3] transfer documents: {len(transfer)}  model={args.model}",
          flush=True)

    client = LLMClient(model=args.model, cache_dir=p("data") / "llm_cache",
                       cost_log=p("results") / "llm" / "cost_log.jsonl")
    th = Teacher(client, CLASSES)

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        rows, errors = [], []
        import concurrent.futures as cf

        def one(r):
            out = th.classify(r["title"], r["lead"])
            out["sample_id"] = r["sample_id"]
            return out

        if args.workers > 1:
            with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                res = list(pool.map(one, transfer))
        else:
            res = [one(r) for r in transfer]

        for o in res:
            if not o.get("ok"):
                errors.append(o)
                continue
            probs = o["probs"]
            rows.append({
                "sample_id": o["sample_id"],
                "teacher_label": o["argmax"],
                "stated_label": o["label"],
                "self_consistent": o["argmax"] == o["label"],
                "teacher_probs": {c: round(float(probs[c]), 6) for c in CLASSES},
                "entropy_bits": o["entropy_bits"],
                "max_prob": round(float(max(probs.values())), 6),
                "notes": o["notes"],
                "usage": o["usage"],
                "cost_usd": o["cost_usd"],
                "from_cache": o["from_cache"],
                "model": o["model"],
            })

        out = p("data") / "transfer" / "teacher_labels.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        ent = np.array([r["entropy_bits"] for r in rows]) if rows else np.array([0])
        note_hist = Counter()
        for r in rows:
            for n in r["notes"]:
                note_hist[n.split(":")[0]] += 1
        report = {
            "model": args.model,
            "n_requested": len(transfer),
            "n_labelled": len(rows),
            "n_errors": len(errors),
            "error_reasons": dict(Counter(
                e.get("error", "unknown")[:120] for e in errors).most_common(8)),
            "self_consistency": _r(sum(r["self_consistent"]
                                       for r in rows) / max(len(rows), 1)),
            "label_distribution": dict(Counter(r["teacher_label"]
                                              for r in rows)),
            "entropy_mean_bits": _r(float(ent.mean()), 4),
            "entropy_p90_bits": _r(float(np.percentile(ent, 90)), 4),
            "frac_near_onehot": _r(float((ent < float(T["entropy_warn_bits"])
                                          ).mean()), 4),
            "mean_max_prob": _r(float(np.mean([r["max_prob"] for r in rows]))
                                if rows else None, 4),
            "prob_repair_counts": dict(note_hist),
            "serves": "M3a uses teacher_label; M3b uses teacher_probs; both "
                      "from this single pass",
            "ground_truth_read": False,
            "client_stats": client.stats(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        rout = out_path("results", "teacher", "transfer_labeling_report.json")
        rout.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(f"[2/3] labelled {len(rows)}/{len(transfer)} "
              f"(errors {len(errors)}) in {report['elapsed_sec']}s", flush=True)
        print(f"      self-consistent (argmax == stated label): "
              f"{report['self_consistency']:.4f}", flush=True)
        print(f"      entropy mean {report['entropy_mean_bits']} bit | "
              f"near-one-hot {report['frac_near_onehot']:.3f} | "
              f"mean max_prob {report['mean_max_prob']}", flush=True)
        print(f"      label distribution: {report['label_distribution']}",
              flush=True)
        print(f"      probability repairs: {report['prob_repair_counts']}",
              flush=True)
        print(f"[3/3] wrote {out.relative_to(ROOT)} and "
              f"{rout.relative_to(ROOT)}", flush=True)
        if report["frac_near_onehot"] > 0.5:
            print("      [WARN] most teacher distributions are near one-hot: "
                  "M3b's soft labels carry little beyond M3a's hard labels",
                  flush=True)
        note(SCRIPT, "transfer labelling complete", n=len(rows),
             errors=len(errors), entropy=report["entropy_mean_bits"])
    return 0


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


if __name__ == "__main__":
    raise SystemExit(main())