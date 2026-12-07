#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""task_calibration.py -- the 24-cell difficulty matrix (V3.0 s10.3).

4 input forms x 2 category sets x 3 training sizes = 24 TF-IDF + LinearSVC
cells, built ONLY from the dev pool (never the formal test set).

Design rules (V3.0 s3 / s10.3)
  * training subsets are nested:  train50 < train100 < train250
    (ordered by dev_index, so the same documents are reused)
  * the evaluation set is FIXED (dev_eval, 300 docs/class) for every cell
  * the TF-IDF vocabulary is fitted on that cell's training texts only
  * categories shared between the two sets use the same documents

Outputs
-------
results/calibration/task_calibration.csv     one row per cell
results/calibration/calibration_log.json     config + per-cell timings
results/eda/fig06_task_calibration.png       heatmaps + learning curves

Usage
-----
    python scripts/task_calibration.py --smoke     # 1 form x 1 size, fast
    python scripts/task_calibration.py
"""
from __future__ import annotations

import argparse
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
from utils.textclean import build_input                         # noqa: E402
from utils.tfidf import (assert_ngrams_active, make_vectorizer,  # noqa: E402
                         tokenise)

base_style()
import matplotlib.pyplot as plt                                 # noqa: E402

SCRIPT = "scripts/task_calibration.py"
CAL = CFG["calibration"]
LABEL_EN = CFG["categories"]["label_en"]
CATSETS = {
    "easy5": list(CFG["categories"]["easy5"]),
    "hard5": list(CFG["categories"]["hard5"]),
}


def load_dev():
    path = p(CFG["paths"]["dev_pool"])
    if not path.exists():
        raise SystemExit(f"[FATAL] dev pool missing: {path}")
    train = defaultdict(list)
    ev = defaultdict(list)
    with open(path, "r", encoding="utf-8") as fh:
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
            d[c].sort(key=lambda r: r["dev_index"])
    return train, ev


def ci95(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(max(acc * (1 - acc), 1e-9) / max(n, 1))


def tokenize(text: str) -> str:
    return tokenise(text)


def _main() -> int:
    import jieba
    jieba.setLogLevel(60)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forms", nargs="*", default=list(CAL["input_forms"]))
    ap.add_argument("--sizes", nargs="*", type=int,
                    default=list(CAL["train_sizes_per_class"]))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.forms, args.sizes = ["title_lead"], [50]

    train, ev = load_dev()
    for name, d in (("dev_train", train), ("dev_eval", ev)):
        avail = {c: len(v) for c, v in sorted(d.items())}
        print(f"      {name}: {avail}", flush=True)

    # ---- token cache, keyed by (form, sample_id) --------------------------
    print("[1/3] tokenizing dev documents per input form ...", flush=True)
    t0 = time.time()
    cache: dict[tuple[str, str], str] = {}
    all_docs = {}
    for cat in train:
        for r in train[cat] + ev[cat]:
            all_docs[r["sample_id"]] = r
    for form in args.forms:
        for sid, r in all_docs.items():
            cache[(form, sid)] = tokenize(build_input(r, form))
    print(f"      {len(cache)} tokenized strings ({time.time()-t0:.1f}s)",
          flush=True)

    rows = []
    guard_done = False
    print("[2/3] running calibration cells ...", flush=True)
    for catset, classes in CATSETS.items():
        missing = [c for c in classes if c not in train or c not in ev]
        if missing:
            print(f"      [WARN] {catset}: missing dev docs for {missing}",
                  flush=True)
            continue
        for form in args.forms:
            for size in args.sizes:
                t1 = time.time()
                tr_x, tr_y = [], []
                for li, c in enumerate(classes):
                    for r in train[c][:size]:
                        tr_x.append(cache[(form, r["sample_id"])])
                        tr_y.append(li)
                te_x, te_y = [], []
                for li, c in enumerate(classes):
                    for r in ev[c]:
                        te_x.append(cache[(form, r["sample_id"])])
                        te_y.append(li)
                vec = make_vectorizer(
                    max_features=int(CAL["tfidf_max_features"]),
                    ngram_min=int(CAL["tfidf_ngram_min"]),
                    ngram_max=int(CAL["tfidf_ngram_max"]))
                if not guard_done:
                    # fail loudly instead of silently reporting unigram numbers
                    info = assert_ngrams_active(
                        vec, tr_x, expect_order=int(CAL["tfidf_ngram_max"]))
                    print(f"      ngram guard: {info}", flush=True)
                    guard_done = True
                Xtr = vec.fit_transform(tr_x)
                Xte = vec.transform(te_x)
                clf = LinearSVC(C=float(CAL["svm_C"]),
                                max_iter=int(CAL["svm_max_iter"]))
                clf.fit(Xtr, tr_y)
                pred = clf.predict(Xte)
                acc = accuracy_score(te_y, pred)
                mf1 = f1_score(te_y, pred, average="macro")
                pf1 = f1_score(te_y, pred, average=None)
                rows.append({
                    "catset": catset,
                    "classes": "|".join(classes),
                    "input_form": form,
                    "train_per_class": size,
                    "n_train": len(tr_x),
                    "n_eval": len(te_x),
                    "seed": SEED,
                    "accuracy": round(acc, 4),
                    "acc_ci95_halfwidth": round(ci95(acc, len(te_x)), 4),
                    "macro_f1": round(mf1, 4),
                    "per_class_f1": "|".join(f"{v:.3f}" for v in pf1),
                    "vocab_size": Xtr.shape[1],
                    "elapsed_sec": round(time.time() - t1, 2),
                })
                print(f"      {catset:<6s} {form:<14s} {size:>3d}/class  "
                      f"n_tr={len(tr_x):>4d} n_ev={len(te_x):>4d}  "
                      f"acc={acc*100:5.2f}% (+-{ci95(acc,len(te_x))*100:.2f})  "
                      f"macroF1={mf1*100:5.2f}%  vocab={Xtr.shape[1]:>6d}  "
                      f"({time.time()-t1:.1f}s)", flush=True)

    print("[3/3] writing outputs ...", flush=True)
    csv_out = out_path("results", "calibration", "task_calibration.csv")
    with open(csv_out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log_out = out_path("results", "calibration", "calibration_log.json")
    with open(log_out, "w", encoding="utf-8") as fh:
        json.dump({
            "script": SCRIPT,
            "seed": SEED,
            "model": "TF-IDF(word 1-2gram, sublinear_tf, lowercase=False) + "
                     "LinearSVC; built by utils.tfidf.make_vectorizer, "
                     "ngram_range verified by assert_ngrams_active",
            "tfidf": {"max_features": int(CAL["tfidf_max_features"]),
                      "ngram": [int(CAL["tfidf_ngram_min"]),
                                int(CAL["tfidf_ngram_max"])],
                      "C": float(CAL["svm_C"])},
            "eval_set": "dev_eval (300 docs/class), fixed across all cells",
            "train_nesting": "train[size] = dev_train[:size] ordered by dev_index",
            "vocab_scope": "fitted on each cell's own training texts only",
            "determinism": "LinearSVC/liblinear is deterministic; the only "
                           "randomness is the dev sampling (seed above)",
            "forms": args.forms,
            "sizes": args.sizes,
            "n_cells": len(rows),
            "total_elapsed_sec": round(time.time() - t0, 1),
        }, fh, ensure_ascii=False, indent=1)

    fig_out = make_figure(rows, args.forms, args.sizes)
    print(f"      {csv_out.name}\n      {log_out.name}\n      {fig_out.name}",
          flush=True)
    note(SCRIPT, "calibration complete", n_cells=len(rows),
         forms=args.forms, sizes=args.sizes)
    return 0


def make_figure(rows, forms, sizes):
    if len(rows) < 2:
        return Path("(skipped)")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=150,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row_i, catset in enumerate(CATSETS):
        sub = [r for r in rows if r["catset"] == catset]
        if not sub:
            continue
        ax_h = axes[row_i][0]
        Z = np.full((len(forms), len(sizes)), np.nan)
        F = np.full((len(forms), len(sizes)), np.nan)
        for r in sub:
            if r["input_form"] in forms and r["train_per_class"] in sizes:
                i = forms.index(r["input_form"])
                j = sizes.index(r["train_per_class"])
                Z[i, j] = r["accuracy"] * 100
                F[i, j] = r["macro_f1"] * 100
        im = ax_h.imshow(Z, cmap="RdYlGn", vmin=55, vmax=100, aspect="auto")
        ax_h.set_xticks(range(len(sizes)))
        ax_h.set_xticklabels([f"{s}/class\n({s*len(CATSETS[catset])} docs)"
                              for s in sizes], fontsize=8)
        ax_h.set_yticks(range(len(forms)))
        ax_h.set_yticklabels(forms, fontsize=8.5)
        for i in range(len(forms)):
            for j in range(len(sizes)):
                if not np.isnan(Z[i, j]):
                    ax_h.text(j, i, f"{Z[i,j]:.1f}\n(F1 {F[i,j]:.1f})",
                              ha="center", va="center", fontsize=7.5,
                              color="black")
        ax_h.set_title(f"{catset}  accuracy % (Macro-F1 in brackets)", fontsize=10)
        fig.colorbar(im, ax=ax_h, shrink=.85, label="accuracy %")

        ax_l = axes[row_i][1]
        cmap = plt.get_cmap("tab10")
        for k, form in enumerate(forms):
            pts = [(r["train_per_class"], r["accuracy"] * 100)
                   for r in sub if r["input_form"] == form]
            pts.sort()
            if pts:
                xs, ys = zip(*pts)
                ax_l.plot(xs, ys, marker="o", color=cmap(k), label=form, lw=1.6)
        ax_l.set_xscale("log")
        ax_l.set_xticks(sizes)
        ax_l.set_xticklabels([str(s) for s in sizes], fontsize=8)
        ax_l.set_xlabel("training docs per class (log scale)", fontsize=8.5)
        ax_l.set_ylabel("accuracy %", fontsize=8.5)
        ax_l.set_title(f"{catset}  learning curve (fixed dev_eval)", fontsize=10)
        ax_l.legend(fontsize=7.5, loc="lower right")
        ax_l.set_ylim(50, 100)
        ax_l.tick_params(labelsize=8)
    fig.suptitle("Task difficulty calibration: TF-IDF + LinearSVC on the dev "
                 "pool (24-cell matrix)", fontsize=12)
    fig.text(0.01, 0.012,
             f"scope=dev_sample  eval=dev_eval fixed (300 docs/class)  "
             f"train nested by dev_index  vocab fitted per cell  seed={SEED}  "
             f"model=TF-IDF(word 1-2gram)+LinearSVC(C=1.0)  "
             f"source=results/calibration/task_calibration.csv  "
             f"decision rule (V3.0 s8): prefer a cell whose 50/class accuracy "
             f"lands in 70-88% and whose 250/class accuracy stays <=95%",
             fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, .05, 1, .95))
    out = out_path("results", "eda", "fig06_task_calibration.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    with logged_run(SCRIPT, {"argv": sys.argv[1:]}):
        return _main()


if __name__ == "__main__":
    raise SystemExit(main())