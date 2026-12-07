#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_vocab.py -- shared character/word vocabularies, training-side only.

V3.0 s3.6: every core experiment (M1..M3c) must share ONE vocabulary so that
parameter counts and input spaces are identical, and no vocabulary may be
fitted on the test set.

Sources are therefore restricted to training-side resources
(`vocab.sources` in configs/base.yaml = train + extra_real + transfer, plus
the augmented set once it exists).  `valid` and `test` are read ONLY to
measure out-of-vocabulary rates; they never contribute a single token.

The vocabulary is fitted on `title + body_clean`, a superset of every
candidate input view (title / title+lead / title+head128 / full), so no input
form can suffer artificial OOV inflation.

Outputs
-------
data/processed/vocab_char.json      {"<PAD>":0,"<UNK>":1,"科":2,...}
data/processed/vocab_word.json      jieba-word vocabulary (comparison model)
data/processed/vocab_meta.json      sources, sizes, seeds, coverage policy
results/eda/vocab_oov_stats.csv     OOV rate per subset per view

Usage
-----
    python -X utf8 scripts/build_vocab.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p                   # noqa: E402
from utils.dataio import load_subset                              # noqa: E402
from utils.runlog import logged_run, note                         # noqa: E402

SCRIPT = "scripts/build_vocab.py"
V = CFG["vocab"]
SOURCES = list(V["sources"])
ALL_SUBSETS = ["train", "valid", "extra_real", "transfer", "test"]
_HEAD_CHARS = int(CFG["calibration"]["head_chars"])


def _head(r: dict) -> str:
    """`head` is not persisted for every subset; derive it identically."""
    return r.get("head") or r["body_clean"][:_HEAD_CHARS]


VIEWS = {
    "title": lambda r: r["title"],
    "title_lead": lambda r: (r["title"] + " " + r["lead"]).strip(),
    "title_head128": lambda r: (r["title"] + " " + _head(r)).strip(),
    "full": lambda r: (r["title"] + " " + r["body_clean"]).strip(),
}


def build(rows_char: Counter, rows_word: Counter):
    char = {"<PAD>": 0, "<UNK>": 1}
    for ch, c in rows_char.most_common(int(V["char_max_size"]) - 2):
        if c < int(V["char_min_freq"]):
            break
        char[ch] = len(char)
    word = {"<PAD>": 0, "<UNK>": 1}
    for w, c in rows_word.most_common(int(V["word_max_size"]) - 2):
        if c < int(V["word_min_freq"]):
            break
        word[w] = len(word)
    return char, word


def main() -> int:
    import jieba
    jieba.setLogLevel(60)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra-source-file", nargs="*", default=[],
                    help="additional training-side JSONL (e.g. augmented data)")
    args = ap.parse_args()

    with logged_run(SCRIPT, {"sources": SOURCES,
                             "extra_files": args.extra_source_files if False
                             else args.extra_source_file}):
        t0 = time.time()
        print(f"[1/4] loading training-side sources: {SOURCES}", flush=True)
        docs: list[dict] = []
        for name in SOURCES:
            rows = load_subset(ROOT, name)
            docs.extend(rows)
            print(f"      {name:<11s} {len(rows):>5d} docs", flush=True)
        for extra in args.extra_source_file:
            path = Path(extra)
            if not path.is_absolute():
                path = ROOT / path
            rows = [json.loads(l) for l in
                    open(path, encoding="utf-8") if l.strip()]
            docs.extend(rows)
            print(f"      {path.name:<11s} {len(rows):>5d} docs (extra)",
                  flush=True)
        print(f"      total fitting docs: {len(docs)}", flush=True)
        if not docs:
            print("[FATAL] no training-side documents", file=sys.stderr)
            return 2

        print("[2/4] counting characters and words ...", flush=True)
        cc, wc = Counter(), Counter()
        for r in docs:
            text = r["title"] + " " + r["body_clean"]
            cc.update(text)
            wc.update(jieba.cut(text))
        print(f"      distinct chars={len(cc)}  distinct words={len(wc)} "
              f"({time.time()-t0:.1f}s)", flush=True)

        char, word = build(cc, wc)
        print(f"      vocab_char size={len(char)}  vocab_word size={len(word)}",
              flush=True)

        print("[3/4] OOV measurement on every subset (measurement only, "
              "never fitted) ...", flush=True)
        rows_out = []
        subsets = {}
        for name in ALL_SUBSETS:
            subsets[name] = load_subset(ROOT, name)
        for rep_name, vocab, kind in (("char", char, "character"),
                                      ("word", word, "jieba token")):
            unk = vocab["<UNK>"]
            for sname, rows in subsets.items():
                for view, fn in VIEWS.items():
                    n_tok = n_oov = n_doc_all_oov = 0
                    lens = []
                    for r in rows:
                        toks = (list(fn(r)) if rep_name == "char"
                                else list(jieba.cut(fn(r))))
                        o = sum(1 for t in toks if t not in vocab)
                        n_tok += len(toks)
                        n_oov += o
                        if toks and o == len(toks):
                            n_doc_all_oov += 1
                        lens.append(min(len(toks), 512))
                    lens_sorted = sorted(lens)
                    rows_out.append({
                        "representation": rep_name,
                        "subset": sname,
                        "view": view,
                        "n_docs": len(rows),
                        "n_tokens": n_tok,
                        "oov_tokens": n_oov,
                        "oov_rate_pct": round(n_oov / max(n_tok, 1) * 100, 3),
                        "docs_fully_oov_pct":
                            round(n_doc_all_oov / max(len(rows), 1) * 100, 3),
                        "token_len_p50": lens_sorted[len(lens_sorted) // 2],
                        "token_len_p90": lens_sorted[int(len(lens_sorted) * .9)],
                        "token_len_max": lens_sorted[-1],
                        "vocab_size": len(vocab),
                        "used_for_fitting": sname in SOURCES,
                        "kind": kind,
                    })
                    if sname == "test" and view == "title_lead":
                        print(f"      {rep_name:<4s} test/title_lead  "
                              f"OOV={n_oov/max(n_tok,1)*100:5.2f}%  "
                              f"p50_len={lens_sorted[len(lens_sorted)//2]}",
                              flush=True)

        print("[4/4] writing artefacts ...", flush=True)
        for name, vocab in (("vocab_char", char), ("vocab_word", word)):
            out = out_path("data", "processed", f"{name}.json")
            out.write_text(json.dumps({
                "meta": {"size": len(vocab), "seed": SEED,
                         "sources": SOURCES,
                         "specials": {"<PAD>": 0, "<UNK>": 1},
                         "fitted_on": "title + body_clean (superset of all "
                                      "candidate input views)",
                         "excluded_from_fitting": ["valid", "test"]},
                "index": vocab,
            }, ensure_ascii=False), encoding="utf-8")
            print(f"      {out.relative_to(ROOT)}  ({len(vocab)} entries)",
                  flush=True)
        meta = out_path("data", "processed", "vocab_meta.json")
        meta.write_text(json.dumps({
            "seed": SEED,
            "sources": SOURCES,
            "n_fitting_docs": len(docs),
            "char": {"distinct_seen": len(cc), "kept": len(char),
                     "max_size": int(V["char_max_size"]),
                     "min_freq": int(V["char_min_freq"])},
            "word": {"distinct_seen": len(wc), "kept": len(word),
                     "max_size": int(V["word_max_size"]),
                     "min_freq": int(V["word_min_freq"])},
            "policy": "shared by M1..M3c; valid/test measured but never fitted",
            "rebuild_trigger": "must be rebuilt (and all core groups retrained) "
                               "when data/augmented/ is added, per V3.0 s3.6",
            "status": "provisional - augmented set not generated yet",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        csv_out = out_path("results", "eda", "vocab_oov_stats.csv")
        with open(csv_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"      {csv_out.name}  rows={len(rows_out)}", flush=True)
        print(f"[done] {time.time()-t0:.1f}s", flush=True)
        note(SCRIPT, "vocab built", char=len(char), word=len(word),
             n_docs=len(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())