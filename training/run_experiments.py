#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_experiments.py -- the seven-group controlled matrix (V3.0 s5.2).

  M0  TF-IDF + LinearSVC   250 real                hard           reference
  M1  char TextCNN         250 real                hard           low-resource baseline
  M2b char TextCNN         250 real + 1000 synthetic hard        era-aware augmentation
  M2c char TextCNN         250 real + 1000 real    hard           equal-volume control
  M3a char TextCNN         M2b + 1000 transfer     hard + teacher argmax
  M3b char TextCNN         M2b + 1000 transfer     hard + teacher KL (no hard label)
  M3c char TextCNN         M2b + 1000 transfer     hard + TRUE transfer labels (oracle)

Ordering guarantees, enforced in code rather than promised in prose
-------------------------------------------------------------------
1. `lambda` for M3b is chosen on the VALIDATION subset only, before any model
   in this run touches the test set.  `TEST_UNLOCKED` stays False until the
   selection phase is over; every evaluation path asserts it.
2. One shared character vocabulary, one model structure, one training budget
   for M1..M3c.  Differences are attributable to data or supervision only.
3. `transfer_labels.json` (the M3c oracle) is opened only when
   group == "M3c"; the assertion lives at the read site.
4. Per-sample predictions are stored for every (group, seed) so the paired
   significance tests are recomputable without retraining.
5. The synthetic set must be class-balanced before training starts, otherwise
   "equal volume as M2c" is false; the check is explicit and names the class
   counts it found.

Usage
-----
    python -X utf8 -W ignore training/run_experiments.py --smoke
    python -X utf8 -W ignore training/run_experiments.py
    python -X utf8 -W ignore training/run_experiments.py --groups M1 M2b M2c
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import (aggregate_seeds, classification_report_dict,
                                mcnemar_exact, paired_bootstrap_delta,
                                selection_noise)
from evaluation.svm_baseline import fit_and_eval
from models import char_textcnn
from training.trainer import evaluate_macro_f1, fit, fit_distill
from utils.config import CFG, SEED, out_path, p
from utils.dataio import (load_subset,
                           load_transfer_oracle_labels)
from utils.runlog import logged_run, note
from utils.textclean import build_input

SCRIPT = "training/run_experiments.py"
CLASSES = list(CFG["categories"]["easy5"])
FORM = CFG["pilot"]["input_form"]
FM = CFG["formal"]
HP = dict(CFG["pilot"]["char"])
HP["max_len"] = int(CFG["pilot"]["max_len"])
TEST_UNLOCKED = False            # flipped only after lambda selection is done

GROUPS = ["M0", "M1", "M2a", "M2b_eq", "M2b", "M2c", "M3a", "M3b", "M3c"]


def view(r) -> str:
    return build_input(r, FORM)


def _sha(path: Path) -> str:
    if not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_all():
    d = {"train": load_subset(ROOT, "train"),
         "valid": load_subset(ROOT, "valid"),
         "test": load_subset(ROOT, "test")}
    extra = p("data") / "processed" / "extra_real.jsonl"
    d["extra_real"] = load_subset(ROOT, "extra_real") if extra.exists() else []
    return d


def load_synthetic() -> list[dict]:
    files = sorted((p("data") / "augmented").glob("era_*.jsonl"))
    if not files:
        raise SystemExit("[FATAL] no era synthetic set - run "
                         "scripts/run_formal_augmentation.py first")
    rows = [json.loads(l) for l in
            files[-1].read_text(encoding="utf-8").splitlines() if l.strip()]
    per = Counter(r["label"] for r in rows)
    if len(per) != len(CLASSES) or len(set(per.values())) != 1:
        raise SystemExit(f"[FATAL] synthetic set is not class-balanced: "
                         f"{dict(per)}. M2b would no longer be an equal-volume "
                         f"comparison against M2c; re-run augmentation with the "
                         f"per-class quota.")
    print(f"      synthetic: {len(rows)} docs, {per[CLASSES[0]]}/class "
          f"({files[-1].name})", flush=True)
    return rows


def load_normal() -> list[dict]:
    """Uncontrolled ("normal") synthetic set used by M2a.

    Generation accepted 1000 docs but the per-class counts came out
    unbalanced (131-245).  The era-vs-normal ablation must be equal-volume,
    so M2a and M2b_eq both train on the smallest class count (131/class),
    subsampled deterministically with a fixed RNG before training.
    """
    files = sorted((p("data") / "augmented").glob("normal_*.jsonl"))
    if not files:
        raise SystemExit("[FATAL] no normal synthetic set for M2a - run "
                         "scripts/run_formal_augmentation.py first")
    rows = [json.loads(l) for l in
            files[-1].read_text(encoding="utf-8").splitlines() if l.strip()]
    per = Counter(r["label"] for r in rows)
    if len(per) != len(CLASSES):
        raise SystemExit(f"[FATAL] normal set missing classes: {dict(per)}")
    print(f"      normal synthetic: {len(rows)} docs raw, "
          f"min/class {min(per.values())} ({files[-1].name})", flush=True)
    return rows


def balance_equal(rows: list[dict], per: int, rng_seed: int = 0) -> list[dict]:
    """Deterministically subsample `rows` to exactly `per` docs per class."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    rng = np.random.RandomState(rng_seed)
    out: list[dict] = []
    for lab in CLASSES:
        items = by[lab]
        if len(items) < per:
            raise SystemExit(f"[FATAL] class {lab} has {len(items)} < {per}")
        idx = sorted(rng.choice(len(items), per, replace=False).tolist())
        out += [items[i] for i in idx]
    return out


def load_teacher():
    f = p("data") / "transfer" / "teacher_labels.jsonl"
    if not f.exists():
        raise SystemExit("[FATAL] no teacher labels - run "
                         "scripts/run_teacher_transfer_labels.py first")
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    return {r["sample_id"]: r for r in rows}


def assemble(group: str, data, syn, teacher, seed: int = 0,
             syn_norm=None, syn_eq=None):
    """Return dict(texts, y, mask, probs, sources) for one group."""
    train = data["train"]
    texts = [view(r) for r in train]
    y = [CLASSES.index(r["category"]) for r in train]
    mask = [False] * len(texts)
    probs = None
    sources = {"real_train": len(train)}

    if group == "M2b" or group.startswith("M3"):
        texts += [r["title"] + " " + r["lead"] for r in syn]
        y += [CLASSES.index(r["label"]) for r in syn]
        mask += [False] * len(syn)
        sources["synthetic"] = len(syn)
    if group == "M2c":
        ex = data["extra_real"]
        texts += [view(r) for r in ex]
        y += [CLASSES.index(r["category"]) for r in ex]
        mask += [False] * len(ex)
        sources["real_extra"] = len(ex)

    if group == "M2a":
        rows = syn_norm or []
        if not rows:
            raise SystemExit("[FATAL] M2a requested but syn_norm is empty")
        texts += [r["title"] + " " + r["lead"] for r in rows]
        y += [CLASSES.index(r["label"]) for r in rows]
        mask += [False] * len(rows)
        sources["synthetic_normal"] = len(rows)
    if group == "M2b_eq":
        rows = syn_eq or []
        if not rows:
            raise SystemExit("[FATAL] M2b_eq requested but syn_eq is empty")
        texts += [r["title"] + " " + r["lead"] for r in rows]
        y += [CLASSES.index(r["label"]) for r in rows]
        mask += [False] * len(rows)
        sources["synthetic"] = len(rows)

    if group in ("M3a", "M3b", "M3c"):
        tf = load_subset(ROOT, "transfer")
        if group == "M3c":
            # the ONLY read site for the reserved ground truth
            lab = load_transfer_oracle_labels(
                ROOT, group, run_id=f"{group}@{seed}")
            for r in tf:
                texts.append(view(r))
                y.append(CLASSES.index(lab[r["sample_id"]]))
                mask.append(False)
            sources["transfer_oracle"] = len(tf)
        else:
            for r in tf:
                t = teacher.get(r["sample_id"])
                if t is None:
                    continue
                texts.append(view(r))
                mask.append(True)
                if group == "M3a":
                    y.append(CLASSES.index(t["teacher_label"]))
                else:                       # M3b: no hard label, KL only
                    y.append(-100)
                sources["transfer_teacher"] = \
                    sources.get("transfer_teacher", 0) + 1
            if group == "M3b":
                order = [teacher[k] for k in
                         (r["sample_id"] for r in tf) if k in teacher]
                probs = np.array([[o["teacher_probs"][c] for c in CLASSES]
                                  for o in order], dtype=np.float32)
                # trim to the rows actually appended (some may be missing)
                n_t = sources["transfer_teacher"]
                probs_full = probs
                probs = np.zeros((len(texts), len(CLASSES)), np.float32)
                start = len(texts) - n_t
                probs[start:] = probs_full[:n_t]
                mask = [False] * start + [True] * n_t
    return dict(texts=np.array(texts), y=np.array(y, dtype=int),
                mask=np.array(mask, dtype=bool), probs=probs, sources=sources)


def train_one(group, spec, data, hp, seed, log):
    # Seed BEFORE constructing the network.  The loop inside trainer seeds
    # again for batch order and dropout, but weight initialisation happens
    # here; seeding only inside the loop left the initial weights drawn from
    # whatever global RNG state the process happened to be in, so the same
    # "seed" produced different models across runs (observed: 0.8644 vs
    # 0.8564 for an identical configuration).
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, enc = char_textcnn.build(spec["vocab"], len(CLASSES), hp)
    Xva = enc.encode_batch([view(r) for r in data["valid"]])[0]
    yva = np.array([CLASSES.index(r["category"]) for r in data["valid"]])
    if group == "M3b":
        res = fit_distill(net, enc, spec["texts"], spec["y"], Xva, yva,
                          spec["probs"], spec["mask"], hp, seed, log=log)
    else:
        res = fit(net, enc, None, spec["texts"], spec["y"], Xva, yva, hp, seed,
                  log=log)
    return net, enc, res


def evaluate_test(net, enc, spec_test_texts, y_test, group, seed):
    assert TEST_UNLOCKED, "the test set may only be read after selection is frozen"
    X = enc.encode_batch(list(spec_test_texts))[0]
    f1, pred = evaluate_macro_f1(net, X, y_test)
    rep = classification_report_dict(y_test, pred, CLASSES)
    rep.update({"group": group, "seed": seed, "macro_f1_check": round(f1, 4)})
    return rep, pred


def _persist_partial(mdir: Path, runs, preds_store, seeds, hp, lam_report,
                     last_group, last_seed) -> None:
    """Write whatever is finished so far; overwritten after every run."""
    mdir.mkdir(parents=True, exist_ok=True)
    pdir = mdir / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    with open(mdir / "experiments_partial.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "seed", "n_train", "accuracy", "macro_f1",
                    "params", "val_macro_f1", "best_epoch", "train_sec"])
        for r in runs:
            w.writerow([r["group"], r["seed"], r["n_train"], r["accuracy"],
                        r["macro_f1"], r["params"], r["val_macro_f1"],
                        r["best_epoch"], r["train_sec"]])
    (mdir / "progress.json").write_text(json.dumps({
        "completed_runs": len(runs), "last_group": last_group,
        "last_seed": last_seed, "groups_done": sorted({r["group"] for r in runs}),
        "lambda_selection": lam_report, "seeds": seeds,
        "note": "intermediate checkpoint; the authoritative artefacts are "
                "experiments.csv and summary.json, written at the end",
    }, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", nargs="*", default=GROUPS)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 25 epochs - plumbing only, never citable")
    ap.add_argument("--skip-lambda", action="store_true")
    args = ap.parse_args()
    global TEST_UNLOCKED

    seeds = args.seeds or (FM["smoke_seeds"] if args.smoke else FM["seeds"])
    hp = dict(HP)
    if args.smoke:
        hp["max_epochs"] = 25
        hp["patience"] = 10

    with logged_run(SCRIPT, {"groups": args.groups, "seeds": seeds,
                             "smoke": args.smoke}):
        t0 = time.time()
        data = load_all()
        syn = load_synthetic() if any(
            g in args.groups for g in
            ("M2b", "M2b_eq", "M3a", "M3b", "M3c")) else []
        syn_norm = (balance_equal(load_normal(),
                                 min(Counter(
                                     r["label"] for r in load_normal()).values())
                                 ) if "M2a" in args.groups else [])
        per_eq = Counter(r["label"] for r in syn_norm)
        per_eq = min(per_eq.values()) if syn_norm else 0
        syn_eq = (balance_equal(syn, per_eq)
                  if ("M2b_eq" in args.groups and syn) else [])
        if syn_norm:
            print(f"      equal-quota: {per_eq}/class "
                  f"(M2a normal vs M2b_eq era)", flush=True)
        teacher = load_teacher() if any(
            g in args.groups for g in ("M3a", "M3b", "M3c")) else {}
        vocab = json.loads((p("data") / "processed" / "vocab_char.json")
                           .read_text(encoding="utf-8"))["index"]
        print(f"[1/5] train={len(data['train'])} valid={len(data['valid'])} "
              f"test={len(data['test'])} syn_era={len(syn)} "
              f"syn_norm={len(syn_norm)} syn_eq={len(syn_eq)} "
              f"teacher_rows={len(teacher)} vocab={len(vocab)}", flush=True)

        # ---------- lambda selection on VALIDATION only ----------
        lam_report = {}
        if "M3b" in args.groups and not args.skip_lambda and not args.smoke:
            print("[2/5] selecting distillation lambda on the validation "
                  "subset (test still locked)", flush=True)
            spec = assemble("M3b", data, syn, teacher, seed=seeds[0])
            for lam in FM["lambda_grid"]:
                h = dict(hp, distill_lambda=lam, distill_alpha=FM["alpha"],
                         distill_temperature=FM["temperature"])
                net, enc, res = train_one("M3b", dict(spec, vocab=vocab),
                                          data, h, seeds[0],
                                          log=lambda *a: None)
                lam_report[str(lam)] = round(res["best_val_macro_f1"], 4)
                print(f"      lambda={lam}: val macro-F1 "
                      f"{res['best_val_macro_f1']:.4f} "
                      f"(best epoch {res['best_epoch']})", flush=True)
            best_lam = max(lam_report, key=lambda k: lam_report[k])
            hp["distill_lambda"] = float(best_lam)
            print(f"      frozen lambda = {best_lam}", flush=True)
        else:
            hp["distill_lambda"] = float(FM.get(
                "frozen_lambda", FM["lambda_grid"][-1]))
            print("[2/5] lambda selection skipped "
                  f"(using {hp['distill_lambda']})", flush=True)
        hp["distill_alpha"] = FM["alpha"]
        hp["distill_temperature"] = FM["temperature"]

        TEST_UNLOCKED = True          # selection is frozen from here on
        print("[3/5] training and evaluating on the frozen test set", flush=True)

        mdir = out_path("results", "metrics", "experiments.csv").parent
        mdir.mkdir(parents=True, exist_ok=True)
        y_test = np.array([CLASSES.index(r["category"]) for r in data["test"]])
        test_texts = [view(r) for r in data["test"]]
        runs, preds_store = [], {}
        for g in args.groups:
            spec = assemble(g, data, syn, teacher, seed=seeds[0],
                            syn_norm=syn_norm, syn_eq=syn_eq)
            spec["vocab"] = vocab
            for seed in seeds:
                st = time.time()
                if g == "M0":
                    r = fit_and_eval(spec["texts"], spec["y"], test_texts,
                                     y_test, CLASSES, seed=seed)
                    rep = classification_report_dict(y_test, r["pred"], CLASSES)
                    rep.update({"group": g, "seed": seed,
                                "n_train": int(len(spec["texts"])),
                                "params": None, "best_epoch": -1,
                                "val_macro_f1": None,
                                "train_sec": round(time.time() - st, 1),
                                "sources": spec["sources"]})
                    pred = r["pred"]
                    hist = []
                else:
                    net, enc, res = train_one(g, spec, data, hp, seed,
                                              log=lambda *a: None)
                    rep, pred = evaluate_test(net, enc, test_texts, y_test,
                                              g, seed)
                    rep.update({"group": g, "seed": seed,
                                "n_train": int(len(spec["texts"])),
                                "params": net.n_params(),
                                "best_epoch": res["best_epoch"],
                                "val_macro_f1": round(res["best_val_macro_f1"], 4),
                                "train_sec": res["train_sec"],
                                "sources": spec["sources"]})
                    hist = res["history"]
                    rep["history"] = hist
                runs.append(rep)
                preds_store[f"{g}@{seed}"] = [int(v) for v in pred]
                # Persist incrementally: an exception in a later group must not
                # discard hours of completed training.
                _persist_partial(mdir, runs, preds_store, seeds, hp,
                                 lam_report, g, seed)
                noise = selection_noise(hist) if hist else {}
                print(f"      {g:<4s} seed={seed} n={rep['n_train']:>5d} "
                      f"acc={rep['accuracy']:.4f} macroF1={rep['macro_f1']:.4f} "
                      f"val={rep['val_macro_f1']} "
                      f"top5spread={noise.get('spread_over_top5')} "
                      f"({rep['train_sec']}s)", flush=True)
                if args.smoke:
                    pass

        # ---------- aggregation + declared paired tests ----------
        print("[4/5] aggregating seeds and running the declared tests", flush=True)
        by_group = {}
        for g in args.groups:
            rs = [r for r in runs if r["group"] == g]
            by_group[g] = {
                "n_seeds": len(rs),
                "accuracy": aggregate_seeds(rs, "accuracy"),
                "macro_f1": aggregate_seeds(rs, "macro_f1"),
                "params": rs[0]["params"],
                "n_train": rs[0]["n_train"],
                "sources": rs[0]["sources"],
                "per_class_f1_mean": {
                    c: round(float(np.mean([r["per_class_f1"][c] for r in rs])), 4)
                    for c in CLASSES},
                "best_seed_predictions": max(rs, key=lambda r: r["macro_f1"]),
            }
        # majority vote per group across seeds for the paired tests
        def consensus(g):
            M = np.array([preds_store[f"{g}@{s}"] for s in seeds])
            return np.apply_along_axis(
                lambda v: np.bincount(v, minlength=len(CLASSES)).argmax(),
                axis=0, arr=M)

        comparisons = []
        pair_list = ([tuple(x) + ("declared",) for x in FM["declared_pairs"]]
                     + [tuple(x) + ("exploratory",)
                        for x in FM.get("exploratory_pairs", [])])
        for a, b, kind in pair_list:
            if a not in args.groups or b not in args.groups:
                continue
            pa, pb = consensus(a), consensus(b)
            mc = mcnemar_exact(y_test, pa, pb)
            bs = paired_bootstrap_delta(
                y_test, pa, pb, n_boot=FM["bootstrap_reps"],
                seed=FM["bootstrap_seed"])
            fa, fb = by_group[a]["macro_f1"]["mean"], by_group[b]["macro_f1"]["mean"]
            comparisons.append({
                "pair": f"{a} vs {b}",
                "kind": kind,
                "mcnemar": mc,
                "bootstrap_macro_f1": bs,
                "macro_f1_a": fa, "macro_f1_b": fb,
                "delta_macro_f1_reported": round(fb - fa, 4),
                "note": "predictions are the per-group seed consensus "
                        "(majority vote over the same seeds)",
            })
            print(f"      {a} vs {b}: dAcc={mc['delta_accuracy']:+.4f} "
                  f"McNemar p={mc['p_value']:.4g} | "
                  f"dF1={bs['delta_macro_f1']:+.4f} "
                  f"CI[{bs['ci95_low']:+.4f},{bs['ci95_high']:+.4f}] "
                  f"excl0={bs['excludes_zero']}", flush=True)

        print("[5/5] writing artefacts", flush=True)
        mdir = out_path("results", "metrics", "experiments.csv").parent
        mdir.mkdir(parents=True, exist_ok=True)
        with open(mdir / "experiments.csv", "w", encoding="utf-8",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "seed", "n_train", "accuracy", "macro_f1",
                        "per_class_f1", "params", "val_macro_f1", "best_epoch",
                        "train_sec", "sources", "smoke"])
            for r in runs:
                w.writerow([r["group"], r["seed"], r["n_train"], r["accuracy"],
                            r["macro_f1"],
                            "|".join(f"{r['per_class_f1'][c]:.3f}" for c in CLASSES),
                            r["params"], r["val_macro_f1"], r["best_epoch"],
                            r["train_sec"], json.dumps(r["sources"]),
                            bool(args.smoke)])
        pdir = mdir / "predictions"
        pdir.mkdir(parents=True, exist_ok=True)
        for k, v in preds_store.items():
            (pdir / f"{k.replace('@','_seed')}.json").write_text(
                json.dumps({"group_seed": k, "y_true": [int(x) for x in y_test],
                            "y_pred": v, "labels": CLASSES}), encoding="utf-8")
        summary = {
            "smoke": bool(args.smoke),
            "publishable": not args.smoke,
            "notice": ("SMOKE RUN: plumbing only, not citable."
                       if args.smoke else "Formal run on the frozen split."),
            "input_form": FORM,
            "classes": CLASSES,
            "seeds": seeds,
            "hyper": hp,
            "lambda_selection": lam_report or "skipped",
            "test_n": int(len(y_test)),
            "groups": {g: {k: v for k, v in d.items()
                           if k != "best_seed_predictions"}
                       for g, d in by_group.items()},
            "comparisons": comparisons,
            "artefact_hashes": {
                "train": _sha(p("data") / "processed" / "train.jsonl"),
                "valid": _sha(p("data") / "processed" / "valid.jsonl"),
                "test": _sha(p("data") / "processed" / "test.jsonl"),
                "synthetic": (_sha(sorted((p('data') / 'augmented')
                                          .glob('era_*.jsonl'))[-1])
                              if syn else None),
                "synthetic_normal": (_sha(sorted((p('data') / 'augmented')
                                                 .glob('normal_*.jsonl'))[-1])
                                     if syn_norm else None),
                "teacher_labels": _sha(p("data") / "transfer" /
                                       "teacher_labels.jsonl"),
                "vocab_char": _sha(p("data") / "processed" / "vocab_char.json"),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (mdir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(mdir / "runs.jsonl", "w", encoding="utf-8") as fh:
            for r in runs:
                rec = {k: v for k, v in r.items() if k != "confusion"}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"      {mdir / 'experiments.csv'}", flush=True)
        print(f"      {mdir / 'summary.json'}", flush=True)
        print(f"[done] {time.time()-t0:.1f}s"
              f"{'  (SMOKE - not citable)' if args.smoke else ''}", flush=True)
        note(SCRIPT, "experiments complete", groups=args.groups, seeds=seeds,
             smoke=args.smoke, elapsed=round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())