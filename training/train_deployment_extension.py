#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train_deployment_extension.py -- D1: the all-non-test-data deployment model.

Why this exists
---------------
The formal matrix (run_experiments.py) deliberately caps REAL training data at
250 documents to answer the low-resource research question.  The deployed demo
does not have to stay that starved.  D1 relaxes ONLY the data-volume constraint
for deployment: it adds the 1,000 extra-real control documents (the M2c set) to
the M3b mainline recipe (250 real + 1,000 era synthetic + 1,000 teacher-soft
transfer documents) = 3,250 training rows.  Architecture, vocabulary, optimiser,
budget, early stopping and the frozen distillation lambda are IDENTICAL to the
formal groups, so D1 is "M3b + extra_real", not a newly tuned model.

Honesty / isolation
-------------------
  * D1 reads NO oracle transfer labels (the M3c guard stays intact); the
    transfer set uses the SAME cached teacher soft labels as M3b.
  * D1 reads NO test document for training or selection.  Early stopping uses
    the frozen validation subset only.
  * The test set is evaluated ONCE per seed after training, as a deployment
    extension measurement, separate from the formal matrix.  D1 is NOT written
    into experiments.csv / summary.json and changes no formal comparison.
  * Because D1 consumes the extra-real control set, it is NOT a low-resource
    research result and must not be compared to M1/M2b as one; it is a
    deployment artefact, labelled as such everywhere it appears.

Usage
-----
    python -X utf8 -W ignore training/train_deployment_extension.py
    python -X utf8 -W ignore training/train_deployment_extension.py --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import char_textcnn
from training.run_experiments import assemble, load_synthetic, load_teacher
from training.trainer import evaluate_macro_f1, fit_distill
from utils.config import CFG, out_path, p
from utils.dataio import load_subset
from utils.runlog import logged_run, note
from utils.textclean import build_input

SCRIPT = "training/train_deployment_extension.py"
CLASSES = list(CFG["categories"]["easy5"])
FORM = CFG["pilot"]["input_form"]
HP = dict(CFG["pilot"]["char"])
HP["max_len"] = int(CFG["pilot"]["max_len"])
HP["distill_lambda"] = float(CFG["formal"]["frozen_lambda"])
HP["distill_alpha"] = float(CFG["formal"]["alpha"])
HP["distill_temperature"] = float(CFG["formal"]["temperature"])


def view(r) -> str:
    return build_input(r, FORM)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _softmax(a):
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def build_spec(data, syn, teacher):
    """M3b spec (train + era synth + teacher-soft transfer) plus extra_real."""
    spec = assemble("M3b", data, syn, teacher, seed=0)
    ex = data["extra_real"]
    ex_texts = [view(r) for r in ex]
    ex_y = [CLASSES.index(r["category"]) for r in ex]
    texts = np.concatenate([spec["texts"], np.array(ex_texts)])
    y = np.concatenate([spec["y"], np.array(ex_y, dtype=int)])
    mask = np.concatenate([spec["mask"], np.zeros(len(ex), dtype=bool)])
    probs = np.concatenate([spec["probs"],
                            np.zeros((len(ex), len(CLASSES)), np.float32)])
    sources = {**spec["sources"], "real_extra": len(ex)}
    return dict(texts=texts, y=y, mask=mask, probs=probs, sources=sources)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="*", type=int,
                    default=list(CFG["formal"]["seeds"]))
    args = ap.parse_args()
    seeds = args.seeds

    with logged_run(SCRIPT, {"seeds": seeds}):
        t0 = time.time()
        data = {"train": load_subset(ROOT, "train"),
                "valid": load_subset(ROOT, "valid"),
                "test": load_subset(ROOT, "test"),
                "extra_real": load_subset(ROOT, "extra_real")}
        syn = load_synthetic()
        teacher = load_teacher()
        spec = build_spec(data, syn, teacher)

        # isolation assertion: no real training row may be a test row
        test_ids = {r["sample_id"] for r in data["test"]}
        train_ids = ({r["sample_id"] for r in data["train"]}
                     | {r["sample_id"] for r in data["extra_real"]}
                     | {r["sample_id"] for r in load_subset(ROOT, "transfer")})
        assert not (train_ids & test_ids), "D1 training ids overlap the test set"
        print(f"      D1 train rows={len(spec['texts'])} "
              f"sources={spec['sources']} | train/test id overlap=0", flush=True)

        vocab = json.loads((p("data") / "processed" / "vocab_char.json")
                           .read_text(encoding="utf-8"))["index"]
        Xva = char_textcnn.build(vocab, len(CLASSES), HP)[1].encode_batch(
            [view(r) for r in data["valid"]])[0]
        yva = np.array([CLASSES.index(r["category"]) for r in data["valid"]])
        test_texts = [view(r) for r in data["test"]]
        y_test = np.array([CLASSES.index(r["category"]) for r in data["test"]])

        per_seed, probs_store, pred_store = [], {}, {}
        best_val, best_seed, best_state, best_res = -1.0, None, None, None
        for seed in seeds:
            ts = time.time()
            torch.manual_seed(seed)
            np.random.seed(seed)
            net, enc = char_textcnn.build(vocab, len(CLASSES), HP)
            res = fit_distill(net, enc, spec["texts"], spec["y"], Xva, yva,
                              spec["probs"], spec["mask"], HP, seed,
                              log=lambda *a: None)
            Xtest = enc.encode_batch(test_texts)[0]
            f1, pred = evaluate_macro_f1(net, Xtest, y_test)
            with torch.no_grad():
                lg = np.concatenate([net(Xtest[i:i + 256]).numpy()
                                     for i in range(0, len(Xtest), 256)])
            pr = _softmax(lg)
            acc = float((pred == y_test).mean())
            per_seed.append({"seed": seed, "accuracy": round(acc, 4),
                             "macro_f1": round(f1, 4),
                             "val_macro_f1": round(res["best_val_macro_f1"], 4),
                             "best_epoch": res["best_epoch"],
                             "train_sec": round(time.time() - ts, 1)})
            probs_store[seed] = pr
            pred_store[seed] = pred.tolist()
            print(f"      D1 seed={seed}: test acc={acc:.4f} F1={f1:.4f} "
                  f"val={res['best_val_macro_f1']:.4f} "
                  f"@epoch {res['best_epoch']} ({time.time()-ts:.0f}s)", flush=True)
            if res["best_val_macro_f1"] > best_val:
                best_val = res["best_val_macro_f1"]
                best_seed = seed
                best_res = res
                best_state = {k: v.detach().clone()
                              for k, v in net.state_dict().items()}

        # deployment ensembles over the same seeds (no extra training)
        P = np.stack([probs_store[s] for s in seeds])
        vote = np.array([Counter(c).most_common(1)[0][0]
                         for c in P.argmax(2).T])
        ens = P.mean(0).argmax(1)
        vote_acc = float((vote == y_test).mean())
        ens_acc = float((ens == y_test).mean())
        accs = [r["accuracy"] for r in per_seed]
        f1s = [r["macro_f1"] for r in per_seed]

        # export the validation-selected best seed as the deployable checkpoint
        net, enc = char_textcnn.build(vocab, len(CLASSES), HP)
        net.load_state_dict(best_state)
        net.eval()
        ck = out_path("checkpoints", "D1.pt")
        torch.save({
            "state_dict": net.state_dict(),
            "hyper": dict(HP, vocab_size=len(vocab)),
            "vocab": vocab, "labels": CLASSES, "input_form": FORM,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seed": best_seed, "params": net.n_params(),
            "val_macro_f1": round(best_val, 4),
            "n_train": int(len(spec["texts"])), "sources": spec["sources"],
            "data_sha256": {"train": _sha(p("data") / "processed" / "train.jsonl"),
                            "test": _sha(p("data") / "processed" / "test.jsonl")},
        }, ck)
        print(f"      wrote {ck.name} (best seed={best_seed}, "
              f"val={best_val:.4f}, {net.n_params():,} params)", flush=True)

        report = {
            "group": "D1",
            "kind": "deployment_extension",
            "not_in_formal_matrix": True,
            "oracle_free": True,
            "uses_extra_real_control_set": True,
            "description": ("M3b mainline recipe + the 1,000 extra-real control "
                            "documents; same architecture/vocab/budget/frozen "
                            "lambda; teacher soft labels for the transfer set; "
                            "no oracle labels, no test data in training."),
            "input_form": FORM, "classes": CLASSES,
            "n_train": int(len(spec["texts"])), "sources": spec["sources"],
            "hyper": HP, "seeds": seeds, "test_n": int(len(y_test)),
            "per_seed": per_seed,
            "accuracy": {"mean": round(float(np.mean(accs)), 4),
                         "std": round(float(np.std(accs)), 4)},
            "macro_f1": {"mean": round(float(np.mean(f1s)), 4),
                         "std": round(float(np.std(f1s)), 4)},
            "vote_ensemble_accuracy": round(vote_acc, 4),
            "prob_avg_ensemble_accuracy": round(ens_acc, 4),
            "best_seed": best_seed, "best_val_macro_f1": round(best_val, 4),
            "params": int(net.n_params()),
            "artefact_hashes": {
                "train": _sha(p("data") / "processed" / "train.jsonl"),
                "extra_real": _sha(p("data") / "processed" / "extra_real.jsonl"),
                "test": _sha(p("data") / "processed" / "test.jsonl"),
                "vocab_char": _sha(p("data") / "processed" / "vocab_char.json"),
            },
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        dst = out_path("results", "deployment", "d1_extension.json")
        dst.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        (dst.parent / "d1_predictions.json").write_text(
            json.dumps({"y_true": y_test.tolist(),
                        "per_seed_pred": {str(s): pred_store[s] for s in seeds},
                        "vote_pred": vote.tolist(),
                        "prob_avg_pred": ens.tolist()}, ensure_ascii=False),
            encoding="utf-8")
        print(f"[done] {dst} ({report['elapsed_sec']}s) | "
              f"mean acc={report['accuracy']['mean']:.4f} "
              f"vote={vote_acc:.4f} ens={ens_acc:.4f}", flush=True)
        note(SCRIPT, "D1 deployment extension complete", seeds=seeds,
             best_seed=best_seed, mean_acc=report["accuracy"]["mean"],
             vote_acc=vote_acc, ens_acc=ens_acc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
