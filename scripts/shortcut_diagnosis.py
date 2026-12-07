#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""shortcut_diagnosis.py -- quantify non-topical shortcut features.

V3.0 s6.  News wire text carries *source fingerprints* ("新浪财经讯",
"本报讯（记者…）", byline lines) that correlate with the category far more
strongly than topic semantics do.  A model can therefore score well while
learning the wrong thing, and LLM-generated text (which has no bylines) then
sits in a different feature space.

This script measures, on the dev pool only:

  src_only            binary presence of each source marker in the first 600
                      chars  -> how much signal the fingerprint alone carries
  raw_head40          first 40 chars of the UNCLEANED body
  clean_head40        first 40 chars of the CLEANED body
  title_only          title only
  raw_full            title + uncleaned body
  clean_full          title + cleaned body          (= the `full` input form)
  clean_full_nomark   clean_full with every source marker deleted everywhere

Outputs
-------
results/eda/shortcut_diagnosis.csv
results/eda/fig07_shortcut_diagnosis.png
results/logs/run_log.jsonl (via utils.runlog)

Usage
-----
    python scripts/shortcut_diagnosis.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p                 # noqa: E402
from utils.plotstyle import base_style                          # noqa: E402
from utils.runlog import logged_run, note                       # noqa: E402
from utils.textclean import SOURCE_MARKERS                      # noqa: E402
from utils.tfidf import (assert_ngrams_active, make_vectorizer,  # noqa: E402
                         tokenise)

base_style()
import matplotlib.pyplot as plt                                 # noqa: E402

SCRIPT = "scripts/shortcut_diagnosis.py"
LABEL_EN = CFG["categories"]["label_en"]
CATSETS = {
    "easy5": list(CFG["categories"]["easy5"]),
    "hard5": list(CFG["categories"]["hard5"]),
}
TRAIN_PER_CLASS = 50          # the low-resource setting that matters


def load_dev():
    train = defaultdict(list)
    ev = defaultdict(list)
    with open(p(CFG["paths"]["dev_pool"]), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["dev_split"] == "dev_train":
                train[r["category"]].append(r)
            elif r["dev_split"] == "dev_eval":
                ev[r["category"]].append(r)
    for d in (train, ev):
        for c in d:
            d[c].sort(key=lambda x: x["dev_index"])
    return train, ev


def recipe_text(r: dict, name: str) -> str:
    if name == "src_only":
        return " ".join(m for m in SOURCE_MARKERS
                        if m in r["raw_text"][:600]) or "__none__"
    if name == "raw_head40":
        return r["body_raw"][:40]
    if name == "clean_head40":
        return r["body_clean"][:40]
    if name == "title_only":
        return r["title"]
    if name == "raw_full":
        return (r["title"] + " " + r["body_raw"]).strip()
    if name == "clean_full":
        return (r["title"] + " " + r["body_clean"]).strip()
    if name == "clean_full_nomark":
        t = r["title"] + " " + r["body_clean"]
        for m in SOURCE_MARKERS:
            t = t.replace(m, " ")
        return " ".join(t.split())
    raise ValueError(name)


def ci95(acc, n):
    return 1.96 * math.sqrt(max(acc * (1 - acc), 1e-9) / max(n, 1))


def main() -> int:
    import jieba
    jieba.setLogLevel(60)
    recipes = ["src_only", "raw_head40", "clean_head40", "title_only",
               "raw_full", "clean_full", "clean_full_nomark"]

    with logged_run(SCRIPT, {"recipes": recipes,
                             "train_per_class": TRAIN_PER_CLASS}):
        t0 = time.time()
        train, ev = load_dev()
        rows = []
        guard_done = False
        print(f"[1/2] {len(recipes)} recipes x {len(CATSETS)} catsets "
              f"x {TRAIN_PER_CLASS}/class ...", flush=True)
        for catset, classes in CATSETS.items():
            for name in recipes:
                t1 = time.time()
                tr_x, tr_y, te_x, te_y = [], [], [], []
                for li, c in enumerate(classes):
                    for r in train[c][:TRAIN_PER_CLASS]:
                        tr_x.append(recipe_text(r, name))
                        tr_y.append(li)
                    for r in ev[c]:
                        te_x.append(recipe_text(r, name))
                        te_y.append(li)
                # NOTE: a *callable* analyzer makes sklearn ignore ngram_range,
                # and one that returns a str degenerates to per-character
                # features.  Tokenise explicitly, then use the shared factory.
                if name != "src_only":
                    tr_x = [tokenise(t) for t in tr_x]
                    te_x = [tokenise(t) for t in te_x]
                    vec = make_vectorizer(max_features=50000,
                                          ngram_min=1, ngram_max=2)
                else:
                    vec = make_vectorizer(max_features=None, ngram_min=1,
                                          ngram_max=1, binary=True)
                if not guard_done:
                    info = assert_ngrams_active(
                        vec, tr_x,
                        expect_order=1 if name == "src_only" else 2)
                    print(f"      ngram guard ({name}): {info}", flush=True)
                    guard_done = True
                Xtr = vec.fit_transform(tr_x)
                Xte = vec.transform(te_x)
                clf = LinearSVC(C=1.0, max_iter=20000).fit(Xtr, tr_y)
                pred = clf.predict(Xte)
                acc = accuracy_score(te_y, pred)
                mf1 = f1_score(te_y, pred, average="macro")
                rows.append({
                    "catset": catset, "recipe": name,
                    "train_per_class": TRAIN_PER_CLASS,
                    "n_train": len(tr_x), "n_eval": len(te_x), "seed": SEED,
                    "accuracy": round(acc, 4),
                    "acc_ci95_halfwidth": round(ci95(acc, len(te_x)), 4),
                    "macro_f1": round(mf1, 4),
                    "vocab_size": Xtr.shape[1],
                    "elapsed_sec": round(time.time() - t1, 2),
                })
                print(f"      {catset:<6s} {name:<18s} acc={acc*100:5.2f}% "
                      f"(+-{ci95(acc,len(te_x))*100:.2f}) macroF1={mf1*100:5.2f}% "
                      f"vocab={Xtr.shape[1]:>6d}", flush=True)

        print("[2/2] writing outputs ...", flush=True)
        csv_out = out_path("results", "eda", "shortcut_diagnosis.csv")
        with open(csv_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150,
                                 sharey=True)
        order = recipes
        for ax, catset in zip(axes, CATSETS):
            vals = [next(r["accuracy"] * 100 for r in rows
                          if r["catset"] == catset and r["recipe"] == nm)
                    for nm in order]
            errs = [next(r["acc_ci95_halfwidth"] * 100 for r in rows
                          if r["catset"] == catset and r["recipe"] == nm)
                    for nm in order]
            colors = ["#c0392b" if nm in ("src_only", "raw_head40")
                      else "#2980b9" for nm in order]
            ax.barh(range(len(order))[::-1], vals, xerr=errs, color=colors,
                    alpha=.88, capsize=3)
            ax.set_yticks(range(len(order))[::-1])
            ax.set_yticklabels(order, fontsize=8)
            ax.axvline(100 / len(CATSETS[catset]), color="black", ls=":",
                       lw=1, label="chance")
            ax.set_xlabel("accuracy % (95% CI)", fontsize=8.5)
            ax.set_title(f"{catset}  ({TRAIN_PER_CLASS}/class train)", fontsize=10)
            ax.legend(fontsize=7.5, loc="lower right")
            ax.tick_params(labelsize=8)
        fig.suptitle("Shortcut-feature diagnosis: how much accuracy comes from "
                     "NON-topical cues?", fontsize=12)
        fig.text(0.01, 0.012,
                 f"scope=dev_sample  train=dev_train[:{TRAIN_PER_CLASS}]/class, "
                 f"eval=dev_eval fixed  seed={SEED}  model=TF-IDF+LinearSVC  "
                 f"red = fingerprint/position shortcuts, blue = topical views  "
                 f"clean_full == the `full` calibration input form  "
                 f"source=results/eda/shortcut_diagnosis.csv",
                 fontsize=6.5, color="#555555")
        fig.tight_layout(rect=(0, .06, 1, .93))
        fig_out = out_path("results", "eda", "fig07_shortcut_diagnosis.png")
        fig.savefig(fig_out)
        plt.close(fig)
        print(f"      {csv_out.name}\n      {fig_out.name}", flush=True)
        note(SCRIPT, "shortcut diagnosis complete", n_cells=len(rows),
             elapsed_sec=round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())