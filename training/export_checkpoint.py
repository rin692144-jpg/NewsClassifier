#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export_checkpoint.py -- rebuild one (group, seed) and save it for inference.

run_experiments.py deliberately does not write weights: the paper artefacts are
metrics and predictions.  The web demo needs a checkpoint, and re-deriving it
here is safe because training is now seeded before weight initialisation, so
the same (group, seed) reproduces the same model bit for bit.  The script
verifies that by comparing the validation Macro-F1 against the value recorded
in results/metrics/experiments.csv and refuses to export on a mismatch.

Usage
-----
    python -X utf8 training/export_checkpoint.py --group M2b --seed 42
    python -X utf8 training/export_checkpoint.py --all-best
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import char_textcnn
from training.trainer import evaluate_macro_f1, fit, fit_distill
from utils.config import CFG, out_path, p
from utils.dataio import load_subset
from utils.runlog import logged_run, note
from utils.textclean import build_input

SCRIPT = "training/export_checkpoint.py"
CLASSES = list(CFG["categories"]["easy5"])
FORM = CFG["pilot"]["input_form"]
HP = dict(CFG["pilot"]["char"])
HP["max_len"] = int(CFG["pilot"]["max_len"])
HP["distill_lambda"] = None      # filled from summary.json when present


def view(r):
    return build_input(r, FORM)


def best_group_seed():
    f = p("results") / "metrics" / "experiments.csv"
    if not f.exists():
        raise SystemExit("[FATAL] results/metrics/experiments.csv missing; run "
                         "training/run_experiments.py first")
    best = {}
    for r in csv.DictReader(io := open(f, encoding="utf-8", newline="")):
        g = r["group"]
        if g == "M0":
            continue
        v = float(r["macro_f1"] or 0)
        if g not in best or v > float(best[g]["macro_f1"]):
            best[g] = r
    return best


def build_spec(group, seeds_for_group):
    sys.path.insert(0, str(ROOT))
    from collections import Counter
    from training.run_experiments import (assemble, balance_equal,
                                          load_normal, load_synthetic,
                                          load_teacher)
    data = {"train": load_subset(ROOT, "train"),
            "valid": load_subset(ROOT, "valid"),
            "test": load_subset(ROOT, "test")}
    # assemble() reads extra_real for M2c; without it the export crashed on the
    # third group even though M1 and M2b exported fine
    er = p("data") / "processed" / "extra_real.jsonl"
    data["extra_real"] = load_subset(ROOT, "extra_real") if er.exists() else []
    syn, teacher = [], {}
    syn_norm = syn_eq = None
    if group in ("M2b", "M2b_eq", "M3a", "M3b", "M3c"):
        syn = load_synthetic()
    if group in ("M2a", "M2b_eq"):
        # same equal-quota rule as run_experiments.py: 131/class
        rows = load_normal()
        per = min(Counter(r["label"] for r in rows).values())
        if group == "M2a":
            syn_norm = balance_equal(rows, per)
        else:
            syn_eq = balance_equal(syn, per)
    if group.startswith("M3"):
        teacher = load_teacher()
    return (assemble(group, data, syn, teacher, seed=seeds_for_group,
                     syn_norm=syn_norm, syn_eq=syn_eq), data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all-best", action="store_true",
                    help="export the best-seed model of every TextCNN group")
    args = ap.parse_args()

    best = best_group_seed()
    targets = []
    if args.all_best:
        targets = [(g, int(r["seed"])) for g, r in best.items()]
    else:
        if not args.group or args.seed is None:
            raise SystemExit("use --group and --seed, or --all-best")
        targets = [(args.group, args.seed)]

    with logged_run(SCRIPT, {"targets": targets}):
        for group, seed in targets:
            t0 = time.time()
            spec, data = build_spec(group, seed)
            vocab = json.loads((p("data") / "processed" / "vocab_char.json")
                               .read_text(encoding="utf-8"))["index"]
            hp = dict(HP)
            summ = p("results") / "metrics" / "summary.json"
            if summ.exists():
                hp["distill_lambda"] = float(
                    json.loads(summ.read_text(encoding="utf-8"))
                    .get("hyper", {}).get("distill_lambda", 1.0))
            hp["distill_alpha"] = CFG["formal"]["alpha"]
            net, enc = char_textcnn.build(vocab, len(CLASSES), hp)
            torch.manual_seed(seed)
            np.random.seed(seed)
            net, enc = char_textcnn.build(vocab, len(CLASSES), hp)
            Xva = enc.encode_batch([view(r) for r in data["valid"]])[0]
            yva = np.array([CLASSES.index(r["category"]) for r in data["valid"]])
            if group == "M3b":
                res = fit_distill(net, enc, spec["texts"], spec["y"], Xva, yva,
                                  spec["probs"], spec["mask"], hp, seed,
                                  log=lambda *a: None)
            else:
                res = fit(net, enc, None, spec["texts"], spec["y"], Xva, yva,
                          hp, seed, log=lambda *a: None)

            recorded = best.get(group, {}).get("val_macro_f1")
            if recorded not in (None, ""):
                got = res["best_val_macro_f1"]
                if abs(float(recorded) - got) > 1e-3:
                    print(f"[FAIL] {group} seed={seed}: validation Macro-F1 "
                          f"{got:.4f} does not match the recorded "
                          f"{float(recorded):.4f}; refusing to export a model "
                          f"that is not the one that produced the metric")
                    return 1
                print(f"      {group} seed={seed}: validation Macro-F1 "
                      f"{got:.4f} matches the recorded value", flush=True)

            ck = out_path("checkpoints", f"{group}.pt")
            torch.save({
                "state_dict": net.state_dict(),
                "hyper": dict(hp, vocab_size=len(vocab)),
                "vocab": vocab,
                "labels": CLASSES,
                "input_form": FORM,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "seed": seed,
                "params": net.n_params(),
                "val_macro_f1": round(res["best_val_macro_f1"], 4),
                "n_train": int(len(spec["texts"])),
                "sources": spec["sources"],
                "data_sha256": {
                    "train": __import__("hashlib").sha256(
                        (p("data") / "processed" / "train.jsonl")
                        .read_bytes()).hexdigest()[:16],
                    "test": __import__("hashlib").sha256(
                        (p("data") / "processed" / "test.jsonl")
                        .read_bytes()).hexdigest()[:16],
                },
            }, ck)
            print(f"      wrote {ck.name} "
                  f"({ck.stat().st_size/1024/1024:.2f} MB, "
                  f"{net.n_params():,} params, {time.time()-t0:.0f}s)", flush=True)
        note(SCRIPT, "export complete", targets=targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())