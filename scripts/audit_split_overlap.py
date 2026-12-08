#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""audit_split_overlap.py -- verbatim passage overlap between formal subsets.

Whole-document Jaccard de-duplication (prepare_dataset.py) cannot catch two
template documents that share one long passage and differ elsewhere.  This
audit measures exactly that, for every ordered pair of formal subsets, and
reports the distribution of best overlaps plus concrete examples.

Run it before any experiment is trained: a train document that quotes the test
set inflates every accuracy number.

    python -X utf8 scripts/audit_split_overlap.py
    python -X utf8 scripts/audit_split_overlap.py --min-chars 80
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path                      # noqa: E402
from utils.dataio import load_subset                               # noqa: E402
from utils.overlap import build_index                              # noqa: E402
from utils.runlog import logged_run, note                          # noqa: E402

SCRIPT = "scripts/audit_split_overlap.py"
SUBSETS = ["train", "valid", "extra_real", "transfer", "test"]
TEXT = lambda r: (r.get("title", "") + " " +                  # noqa: E731
                  (r.get("body_clean") or r.get("lead") or "")).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-chars", type=int, default=60,
                    help="a passage overlap of at least this many consecutive "
                         "characters counts as a leak")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--step", type=int, default=20)
    args = ap.parse_args()

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        data = {}
        for name in SUBSETS:
            rows = load_subset(ROOT, name)
            # NOTE: the transfer set is read as text only.  This audit compares
            # strings, so it has no need for the isolated ground truth, and
            # touching transfer_labels.json here would violate the M3c-only
            # contract that tests/test_data_isolation.py enforces.
            data[name] = rows
            print(f"      {name:11s} {len(rows):5d} docs", flush=True)

        print(f"\n[1/2] pairwise verbatim overlap "
              f"(window={args.window}, step={args.step})", flush=True)
        report = []
        examples = []
        for i, a in enumerate(SUBSETS):
            idx = build_index(data[a], TEXT, lambda r: r["sample_id"],
                               L=args.window, step=args.step)
            for b in SUBSETS[i + 1:]:
                hits = []
                for r in data[b]:
                    q = idx.query(TEXT(r))
                    if q and q[0]["min_shared_chars"] >= args.min_chars:
                        hits.append((r["sample_id"], q[0]["overlap_doc"],
                                     q[0]["min_shared_chars"]))
                hits.sort(key=lambda x: -x[2])
                share = len(hits) / max(len(data[b]), 1)
                mx = hits[0][2] if hits else 0
                report.append({"pair": f"{a}~{b}", "n_b": len(data[b]),
                               "docs_with_overlap": len(hits),
                               "share_pct": round(share * 100, 3),
                               "max_shared_chars": mx})
                print(f"      {a+'~'+b:24s} {len(hits):5d}/{len(data[b]):5d} "
                      f"({share*100:5.2f}%)  max_shared={mx} chars", flush=True)
                for h in hits[:5]:
                    examples.append({"pair": f"{a}~{b}", "doc_b": h[0],
                                     "doc_a": h[1], "min_shared_chars": h[2]})

        print("\n[2/2] writing artefacts ...", flush=True)
        import csv
        out = out_path("results", "calibration", "split_overlap_audit.csv")
        with open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report[0].keys()))
            w.writeheader(); w.writerows(report)
        (out_path("results", "calibration", "split_overlap_examples.json")
         ).write_text(json.dumps(examples, ensure_ascii=False, indent=1),
                      encoding="utf-8")
        worst = max(report, key=lambda r: r["share_pct"])
        print(f"      worst pair {worst['pair']}: {worst['share_pct']}% "
              f"of the second side quotes >= {args.min_chars} chars from the "
              f"first; max {worst['max_shared_chars']} chars", flush=True)
        print(f"      {out.name}, split_overlap_examples.json  "
              f"({time.time()-t0:.1f}s)", flush=True)
        note(SCRIPT, "overlap audit complete", min_chars=args.min_chars,
             worst=worst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())