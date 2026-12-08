#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_category_cues.py -- per-category discriminative cue terms.

llm/filter_data.py needs a cheap, offline, reproducible way to ask "does this
generated sample actually look like its declared category?".  A trained
classifier would work but is circular: it is fitted on real data that still
carries source-line fingerprints, so clean synthetic text would be penalised
for being clean, and a disagreement would measure domain shift rather than
label quality.

So the cue test is purely lexical and precomputed: for every category take the
terms whose within-category document frequency is high relative to the rest of
the training side (log-likelihood ratio, i.e. simple log-odds with a
prior), which is a standard keyword-significance measure and needs no model.

Sources are the LABELED training-side resources only (train + extra_real).
The transfer set is deliberately excluded: it is defined as an unlabeled
transfer set, and reading its ground truth here to build a filter would break
the V3.0 s3 contract that only experiment M3c may see those labels.  valid and
test are never read either.

Output: configs/category_cues.json
Usage:  python -X utf8 scripts/build_category_cues.py
"""
from __future__ import annotations

import argparse
import collections as coll
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, p                          # noqa: E402
from utils.dataio import load_subset                            # noqa: E402
from utils.runlog import logged_run, note                       # noqa: E402
from utils.tfidf import tokenise                                # noqa: E402

SCRIPT = "scripts/build_category_cues.py"
CLASSES = list(CFG["categories"]["easy5"])
LABEL_EN = CFG["categories"]["label_en"]


def main() -> int:
    import jieba
    jieba.setLogLevel(60)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-df", type=int, default=3)
    args = ap.parse_args()

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        # labeled training-side resources ONLY - see the module docstring
        sources = ["train", "extra_real"]
        assert "transfer" not in sources
        docs = []
        for name in sources:
            rows = load_subset(ROOT, name)
            docs += [(r["category"], tokenise(r["title"] + " " + r["body_clean"]))
                     for r in rows]
        print(f"[1/3] labeled training-side docs: {len(docs)} "
              f"({', '.join(sources)}; transfer excluded by contract)",
              flush=True)

        df_in = coll.defaultdict(coll.Counter)
        df_any = coll.Counter()
        n_in = coll.Counter()
        for cat, toks in docs:
            uniq = set(t for t in toks.split() if len(t) >= 2)
            n_in[cat] += 1
            for w in uniq:
                df_in[cat][w] += 1
                df_any[w] += 1
        total = len(docs)

        print("[2/3] log-odds keyword significance per category ...", flush=True)
        cues = {}
        for cat in CLASSES:
            p1 = n_in[cat] / total
            scores = []
            for w, c in df_in[cat].items():
                if c < args.min_df:
                    continue
                # log P(w | in cat) - log P(w | not in cat)
                a = math.log((c + 0.5) / (n_in[cat] - c + 0.5))
                rest = total - n_in[cat]
                b = math.log((df_any[w] - c + 0.5) / (rest - (df_any[w] - c) + 0.5))
                scores.append((w, round(a - b, 3), c, df_any[w]))
            scores.sort(key=lambda x: -x[1])
            cues[cat] = scores[:args.top]
            print(f"      {cat} ({LABEL_EN[cat]}): "
                  f"{[w for w, _, _, _ in cues[cat][:10]]}", flush=True)

        print("[3/3] writing configs/category_cues.json ...", flush=True)
        out = p("configs") / "category_cues.json"
        out.write_text(json.dumps({
            "version": "category_cues_v1",
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sources": sources,
            "sources_note": "labeled training-side only; the unlabeled transfer "
                            "set is excluded so that its ground truth stays "
                            "reserved for M3c",
            "n_docs": total, "seed": SEED,
            "method": "log-odds of within-category vs out-of-category document "
                      "frequency over jieba tokens of length >= 2; no trained "
                      "model is used so that the label-consistency test does "
                      "not inherit real-data source-line fingerprints",
            "min_df": args.min_df, "top": args.top,
            "cues": {c: [{"term": w, "score": sc, "df_in": di, "df_all": da}
                         for w, sc, di, da in v] for c, v in cues.items()},
            "usage": "llm/filter_data.py requires at least one cue of the "
                     "declared category to appear in title+lead, and records "
                     "when another category's cues dominate",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"      {out}  ({time.time()-t0:.1f}s)", flush=True)
        note(SCRIPT, "category cues built", n_docs=total, classes=CLASSES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())