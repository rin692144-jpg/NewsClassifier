#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pilot_student_model.py -- V3.0 s8 indicator 2: student representation choice.

Runs 3 seeds x {char-level, word-level} TextCNN plus a TF-IDF+LinearSVC
reference on the FROZEN train/valid subsets and evaluates them on a
reserve-derived development evaluation set.

The formal test set is never read here (V3.0 s3: "正式测试样本不参与任何开发侧
定标、提示词调整、教师预评估或训练").  The evaluation pool is carved from
`data/processed/reserve_ids.txt`, is disjoint from train/valid/extra_real/
transfer/test, and its ids are recorded in `data/manifests/pilot_eval_ids.json`
so prepare_dataset.py keeps them out of any future formal split.

Gate (internal decision reference, not a grading line):
    char TextCNN Macro-F1 >= SVM Macro-F1 - 3.0 points
If the gate fails the char representation is not yet adequate and an
alternative (pretrained embeddings / dual-channel / light pretrained model)
must be validated before the formal matrix is frozen.

Usage
-----
    python -X utf8 scripts/pilot_student_model.py --smoke
    python -X utf8 scripts/pilot_student_model.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p                     # noqa: E402
from utils.dataio import load_subset, read_doc                      # noqa: E402
from utils.plotstyle import base_style                              # noqa: E402
from utils.runlog import logged_run, note                           # noqa: E402
from utils.textclean import build_input, parse_document             # noqa: E402
from utils.tfidf import (assert_ngrams_active, make_vectorizer,      # noqa: E402
                         tokenise)

base_style()
import matplotlib.pyplot as plt                                     # noqa: E402

SCRIPT = "scripts/pilot_student_model.py"
PL = CFG["pilot"]
LABEL_EN = CFG["categories"]["label_en"]


def view(r: dict) -> str:
    return build_input(r, PL["input_form"])


def build_pilot_eval(classes: list[str], per_class: int) -> list[dict]:
    """Reserve-derived dev eval set, cached to data/dev/pilot_eval.jsonl."""
    cache = p("data") / "dev" / "pilot_eval.jsonl"
    ids_file = p("data") / "manifests" / "pilot_eval_ids.json"
    if cache.exists():
        rows = [json.loads(l) for l in open(cache, encoding="utf-8")
                if l.strip()]
        print(f"      reusing cached pilot eval set: {len(rows)} docs", flush=True)
        return rows

    reserve = [x for x in (p("data") / "processed" / "reserve_ids.txt")
               .read_text(encoding="utf-8").splitlines() if x.strip()]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for sid in reserve:
        cat = sid.split("/")[0]
        if cat in classes:
            by_cat[cat].append(sid)
    rng = np.random.default_rng(SEED)
    picked: list[str] = []
    for c in classes:
        pool = sorted(by_cat[c])
        if len(pool) < per_class:
            raise SystemExit(f"[FATAL] reserve has only {len(pool)} for {c}")
        idx = rng.choice(len(pool), size=per_class, replace=False)
        picked += [pool[i] for i in idx]

    # need zip_read_key -> resolve from full_index.csv
    import csv as _csv
    want = set(picked)
    keys = {}
    with open(p("data") / "manifests" / "full_index.csv",
              encoding="utf-8", newline="") as fh:
        for row in _csv.DictReader(fh):
            if row["sample_id"] in want:
                keys[row["sample_id"]] = (row["zip_read_key"], row["zip_entry"],
                                          row["category"])
    zf = zipfile.ZipFile(p(CFG["paths"]["raw_zip"]))
    CLEAN = CFG["cleaning"]
    rows = []
    try:
        for sid in picked:
            read_key, entry, cat = keys[sid]
            rec = {"zip_read_key": read_key, "zip_entry": entry}
            d = parse_document(
                read_doc(zf, rec),
                strip_source=bool(CLEAN["strip_source"]),
                byline_max_len=int(CLEAN["byline_max_len"]),
                lead_max_chars=int(CLEAN["lead_max_chars"]),
                head_chars=int(CFG["calibration"]["head_chars"]))
            rows.append({"sample_id": sid, "category": cat,
                         "category_en": LABEL_EN.get(cat, ""),
                         "label_index": classes.index(cat), **d})
    finally:
        zf.close()

    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as fh:
        for r in rows:
            slim = {k: v for k, v in r.items() if k != "body_raw"}
            fh.write(json.dumps(slim, ensure_ascii=False) + "\n")
    ids_file.parent.mkdir(parents=True, exist_ok=True)
    ids_file.write_text(json.dumps({
        "description": "Reserve-derived DEV evaluation set used by the student "
                       "model pilot. Disjoint from every formal subset. Any "
                       "future formal split must exclude these ids.",
        "seed": SEED, "per_class": per_class, "input_form": PL["input_form"],
        "n": len(rows), "ids": sorted(r["sample_id"] for r in rows),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"      built pilot eval set: {len(rows)} docs -> {cache.name}",
          flush=True)
    return rows


def run_svm(classes, train, valid, ev, seed):
    # same representation contract as task_calibration.py: jieba tokens joined
    # by spaces, then utils.tfidf.make_vectorizer (word 1-2gram, lowercase=False)
    tr_t = [tokenise(view(r)) for r in train]
    ev_t = [tokenise(view(r)) for r in ev]
    vec = make_vectorizer(max_features=50000, ngram_min=1, ngram_max=2)
    assert_ngrams_active(vec, tr_t, expect_order=2)
    Xtr = vec.fit_transform(tr_t)
    Xev = vec.transform(ev_t)
    ytr = np.array([r["label_index"] for r in train])
    yev = np.array([r["label_index"] for r in ev])
    clf = LinearSVC(C=1.0, max_iter=20000, random_state=seed).fit(Xtr, ytr)
    pred = clf.predict(Xev)
    return {"representation": "svm", "seed": seed,
            "accuracy": accuracy_score(yev, pred),
            "macro_f1": f1_score(yev, pred, average="macro"),
            "per_class_f1": f1_score(yev, pred, average=None),
            "pred": pred, "y": yev, "params": 0, "train_sec": 0.0,
            "history": [], "best_epoch": -1}


def run_textcnn(kind, classes, train, valid, ev, seed, hp, log):
    import models.char_textcnn as char_mod
    import models.word_textcnn as word_mod
    from training.trainer import fit
    vocab = json.loads(
        (ROOT / "data" / "processed" / f"vocab_{kind}.json")
        .read_text(encoding="utf-8"))["index"]
    factory = char_mod if kind == "char" else word_mod
    cfg = dict(hp)
    cfg["max_len"] = int(PL["max_len"])
    # seed before the network exists, otherwise weight init is unseeded and a
    # given "seed" is not reproducible across runs
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, enc = factory.build(vocab, len(classes), cfg)
    texts_tr = [view(r) for r in train]
    texts_va = [view(r) for r in valid]
    texts_ev = [view(r) for r in ev]
    y_tr = np.array([r["label_index"] for r in train])
    y_va = np.array([r["label_index"] for r in valid])
    y_ev = np.array([r["label_index"] for r in ev])
    X_va = enc.encode_batch(texts_va)[0]
    X_ev = enc.encode_batch(texts_ev)[0]
    res = fit(model, enc, train, texts_tr, y_tr, X_va, y_va, cfg, seed, log=log)
    from training.trainer import evaluate_macro_f1
    mf1, pred = evaluate_macro_f1(model, X_ev, y_ev)
    oov = float(np.mean([enc.oov_rate(t) for t in texts_ev[:300]]))
    trunc = sum(1 for r in ev if len(enc.tokenize(view(r))) > cfg["max_len"])
    return {"representation": kind, "seed": seed,
            "accuracy": accuracy_score(y_ev, pred), "macro_f1": mf1,
            "per_class_f1": f1_score(y_ev, pred, average=None),
            "pred": pred, "y": y_ev, "params": model.n_params(),
            "train_sec": res["train_sec"], "history": res["history"],
            "best_epoch": res["best_epoch"], "oov_pct": oov * 100,
            "truncated_docs_pct": trunc / len(ev) * 100,
            "val_macro_f1": res["best_val_macro_f1"],
            "vocab_size": len(vocab)}


def main() -> int:
    import jieba
    jieba.setLogLevel(60)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 20 epochs, 100 eval docs/class")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(PL["seeds"]))
    args = ap.parse_args()
    if args.smoke:
        args.seeds = [42]
        PL["char"]["max_epochs"] = PL["word"]["max_epochs"] = 20
        PL["char"]["patience"] = PL["word"]["patience"] = 10

    classes = list(CFG["categories"]["easy5"])
    with logged_run(SCRIPT, {"seeds": args.seeds, "smoke": args.smoke,
                             "input_form": PL["input_form"],
                             "max_len": PL["max_len"]}):
        t0 = time.time()
        train = load_subset(ROOT, "train")
        valid = load_subset(ROOT, "valid")
        print(f"[1/4] frozen train={len(train)} valid={len(valid)} "
              f"classes={classes}", flush=True)
        ev = build_pilot_eval(classes, int(PL["eval_per_class"]))
        n_by_cat = defaultdict(int)
        for r in ev:
            n_by_cat[r["category"]] += 1
        print(f"      dev eval = {len(ev)} docs {dict(n_by_cat)}", flush=True)
        for name, rows in (("train", train), ("valid", valid), ("eval", ev)):
            ids = {r["sample_id"] for r in rows}
            assert not (ids & {r["sample_id"] for r in train} - ids), None
        assert not ({r["sample_id"] for r in ev} &
                    {r["sample_id"] for r in train})
        assert not ({r["sample_id"] for r in ev} &
                    {r["sample_id"] for r in valid})
        print("      assertions passed: eval ∩ train = eval ∩ valid = ∅",
              flush=True)

        print("[2/4] runs ...", flush=True)
        results = []
        for seed in args.seeds:
            results.append(run_svm(classes, train, valid, ev, seed))
            print(f"      svm   seed={seed}  acc={results[-1]['accuracy']*100:.2f}% "
                  f"macroF1={results[-1]['macro_f1']*100:.2f}%", flush=True)
            for kind in ("char", "word"):
                r = run_textcnn(kind, classes, train, valid, ev, seed,
                                PL[kind], log=lambda *a: print(*a, flush=True))
                results.append(r)
                print(f"      {kind:<5s} seed={seed}  acc={r['accuracy']*100:.2f}% "
                      f"macroF1={r['macro_f1']*100:.2f}%  params={r['params']:,}  "
                      f"OOV={r['oov_pct']:.2f}%  trunc={r['truncated_docs_pct']:.1f}%  "
                      f"best_epoch={r['best_epoch']}  {r['train_sec']}s", flush=True)

        print("[3/4] aggregation + gate ...", flush=True)
        agg = {}
        for rep in ("svm", "char", "word"):
            sub = [r for r in results if r["representation"] == rep]
            agg[rep] = {
                "n_seeds": len(sub),
                "acc_mean": float(np.mean([r["accuracy"] for r in sub])),
                "acc_std": float(np.std([r["accuracy"] for r in sub], ddof=1))
                if len(sub) > 1 else 0.0,
                "f1_mean": float(np.mean([r["macro_f1"] for r in sub])),
                "f1_std": float(np.std([r["macro_f1"] for r in sub], ddof=1))
                if len(sub) > 1 else 0.0,
                "params": sub[0]["params"],
                "oov_pct": sub[0].get("oov_pct", 0.0),
                "truncated_pct": sub[0].get("truncated_docs_pct", 0.0),
                "train_sec_mean": float(np.mean([r["train_sec"] for r in sub])),
            }
        gate_drop = (agg["svm"]["f1_mean"] - agg["char"]["f1_mean"]) * 100
        gate_limit = float(PL["gate_max_svm_drop_points"])
        gate_ok = gate_drop <= gate_limit
        print(f"      SVM  macro-F1 = {agg['svm']['f1_mean']*100:.2f}%"
              f" ± {agg['svm']['acc_std']*100:.2f}")
        print(f"      char macro-F1 = {agg['char']['f1_mean']*100:.2f}%"
              f" ± {agg['char']['f1_std']*100:.2f}")
        print(f"      word macro-F1 = {agg['word']['f1_mean']*100:.2f}%"
              f" ± {agg['word']['f1_std']*100:.2f}")
        print(f"      GATE char >= SVM - {gate_limit:.1f} : "
              f"drop = {gate_drop:.2f} pt -> {'PASS' if gate_ok else 'FAIL'}",
              flush=True)

        print("[4/4] outputs ...", flush=True)
        csv_out = out_path("results", "pilot", "pilot_student_model.csv")
        with open(csv_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["representation", "seed", "accuracy", "macro_f1",
                        "per_class_f1", "params", "vocab_size", "oov_pct",
                        "truncated_docs_pct", "val_macro_f1", "best_epoch",
                        "train_sec", "eval_n", "input_form", "max_len", "catset"])
            for r in results:
                w.writerow([r["representation"], r["seed"],
                            round(r["accuracy"], 4), round(r["macro_f1"], 4),
                            "|".join(f"{v:.3f}" for v in r["per_class_f1"]),
                            r["params"], r.get("vocab_size", ""),
                            round(r.get("oov_pct", 0.0), 3),
                            round(r.get("truncated_docs_pct", 0.0), 2),
                            round(r.get("val_macro_f1", 0.0), 4),
                            r.get("best_epoch", ""), r["train_sec"],
                            len(ev), PL["input_form"], PL["max_len"], "easy5"])
        best_char = max([r for r in results if r["representation"] == "char"],
                        key=lambda r: r["macro_f1"])
        cm_out = out_path("results", "pilot", "confusion_matrix.csv")
        with open(cm_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([""] + [LABEL_EN.get(c, c) for c in classes] + ["total"])
            cmx = confusion_matrix(best_char["y"], best_char["pred"])
            for i, c in enumerate(classes):
                w.writerow([LABEL_EN.get(c, c)] + list(cmx[i])
                           + [int(cmx[i].sum())])
            w.writerow([""] * (len(classes) + 2))
            w.writerow([f"model=char TextCNN seed={best_char['seed']} "
                        f"macro_f1={best_char['macro_f1']:.4f} "
                        f"eval_n={len(best_char['y'])} (reserve dev set)"])
        with open(out_path("results", "pilot", "pilot_summary.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"seeds": args.seeds, "smoke": args.smoke,
                       "input_form": PL["input_form"], "max_len": PL["max_len"],
                       "eval_n": len(ev), "eval_source": "reserve",
                       "classes": classes,
                       "aggregates": agg,
                       "gate": {"rule": f"char >= SVM - {gate_limit}",
                                "drop_points": round(gate_drop, 2),
                                "pass": bool(gate_ok)},
                       "hyper": {"char": PL["char"], "word": PL["word"]},
                       "total_sec": round(time.time() - t0, 1)},
                      fh, ensure_ascii=False, indent=1)
        make_fig(results, agg, gate_ok, gate_drop, gate_limit, classes)
        print(f"      {csv_out.name}, pilot_summary.json, fig08_pilot_student.png",
              flush=True)
        print(f"[done] {time.time()-t0:.1f}s", flush=True)
        note(SCRIPT, "pilot complete", gate_pass=bool(gate_ok),
             drop_points=round(gate_drop, 2), smoke=args.smoke)
        if args.smoke:
            print("\n[NOTE] smoke run - hyperparameters were cut down; "
                  "numbers are not the pilot result.", flush=True)
    return 0


def make_fig(results, agg, gate_ok, gate_drop, gate_limit, classes):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), dpi=150)
    ax = axes[0]
    labels = ["SVM", "char\nTextCNN", "word\nTextCNN"]
    means = [agg["svm"]["f1_mean"] * 100, agg["char"]["f1_mean"] * 100,
             agg["word"]["f1_mean"] * 100]
    stds = [agg["svm"]["f1_std"] * 100, agg["char"]["f1_std"] * 100,
            agg["word"]["f1_std"] * 100]
    colors = ["#7f8c8d", "#27ae60" if gate_ok else "#c0392b", "#e67e22"]
    ax.bar(labels, means, yerr=stds, color=colors, alpha=.9, capsize=4)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + .8, f"{m:.2f}", ha="center", fontsize=8.5)
    ax.axhline(agg["svm"]["f1_mean"] * 100 - gate_limit, color="black",
               ls=":", lw=1, label=f"gate: SVM - {gate_limit:.1f} pt")
    ax.set_ylabel("Macro-F1 %")
    ax.set_title(f"3-seed mean ± std  (gate {'PASS' if gate_ok else 'FAIL'}, "
                 f"drop {gate_drop:.2f})", fontsize=9.5)
    ax.legend(fontsize=7)
    ax.set_ylim(0, max(means) * 1.18)

    ax = axes[1]
    for rep, col in (("char", "#27ae60"), ("word", "#e67e22")):
        for r in [x for x in results if x["representation"] == rep]:
            h = r["history"]
            ax.plot([x["epoch"] for x in h],
                    [x["val_macro_f1"] * 100 for x in h], color=col, lw=1,
                    alpha=.75, label=f"{rep} seed{r['seed']}"
                    if r["seed"] == [x for x in results
                                     if x["representation"] == rep][0]["seed"]
                    else None)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation Macro-F1 %")
    ax.set_title("training curves (selection on valid only)", fontsize=9.5)
    ax.legend(fontsize=7)

    ax = axes[2]
    best = max([r for r in results if r["representation"] == "char"],
               key=lambda r: r["macro_f1"])
    cm = confusion_matrix(best["y"], best["pred"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([LABEL_EN.get(c, c) for c in classes], rotation=30,
                       fontsize=7.5, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([LABEL_EN.get(c, c) for c in classes], fontsize=7.5)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * .55 else "black")
    ax.set_title(f"char TextCNN confusion (best seed, n={len(best['y'])})",
                 fontsize=9.5)
    fig.colorbar(im, ax=ax, shrink=.85)
    for a in axes[:2]:
        a.grid(alpha=.25, lw=.5)
        a.set_axisbelow(True)
        a.tick_params(labelsize=8)
    fig.suptitle("Student model pilot: char vs word TextCNN vs TF-IDF+SVM",
                 fontsize=12)
    fig.text(0.01, 0.012,
             f"train=250 (50/class, frozen)  valid=500 (100/class)  "
             f"eval=reserve-derived {len(best['y'])} docs (NOT the formal test "
             f"set)  input={PL['input_form']}  max_len={PL['max_len']}  "
             f"seeds={agg['svm']['n_seeds']}  source=results/pilot/"
             f"pilot_student_model.csv", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, .05, 1, .93))
    fig.savefig(out_path("results", "pilot", "fig08_pilot_student.png"))
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())