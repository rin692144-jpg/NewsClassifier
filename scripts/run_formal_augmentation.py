#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_formal_augmentation.py -- produce the formal synthetic training sets.

Phase-2 step.  Generates enough era-aware (and optionally plain) samples to end
up with `formal_per_class * n_classes` ACCEPTED documents, then performs the
check that the trial pipeline did not: **each accepted synthetic document is
tested against the frozen test set for verbatim overlap.**  A generated sample
that reproduces a real test document is a teacher pre-training memory leak;
keeping it in a training set would silently inflate every downstream number.

Order of operations
  1. generate with over-request (measured acceptance rate from the trial, plus
     margin) - the client cache makes retries free and re-runs resumable
  2. screen with llm.filter_data.QualityFilter (era, length, label, cue
     dominance, duplication against the training-side real text)
  3. leakage check against the frozen test set  -> leaked samples are moved to
     a separate file and EXCLUDED, never trained on
  4. write data/augmented/<mode>_<n>.jsonl + a provenance/quality report

Usage
-----
    LLM_ALLOW_PAID=1 python -X utf8 scripts/run_formal_augmentation.py
    python -X utf8 scripts/run_formal_augmentation.py --modes era
    python -X utf8 scripts/run_formal_augmentation.py --target 200 --dry-budget
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.augment import Augmenter                                 # noqa: E402
from llm.era_filter import get_era_filter                          # noqa: E402
from llm.filter_data import QualityFilter                          # noqa: E402
from utils.config import CFG, SEED, out_path, p                    # noqa: E402
from utils.dataio import load_subset                               # noqa: E402
from utils.overlap import OverlapIndex                             # noqa: E402
from utils.runlog import logged_run, note                          # noqa: E402

SCRIPT = "scripts/run_formal_augmentation.py"
AUG = CFG["augmentation"]
CLASSES = list(CFG["categories"]["easy5"])
TEXT = lambda r: (r.get("title", "") + " " +                  # noqa: E731
                  (r.get("body_clean") or "")).strip()
GEN_TEXT = lambda s: (s.get("title", "") + " " +              # noqa: E731
                      s.get("lead", "")).strip()


def build_live_client(model: str):
    from llm.client import LLMClient
    if os.environ.get("LLM_ALLOW_PAID") != "1":
        raise SystemExit("[FATAL] LLM_ALLOW_PAID=1 is required to generate")
    return LLMClient(model=model, cache_dir=p("data") / "llm_cache",
                     cost_log=p("results") / "llm" / "cost_log.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="*", default=list(AUG["modes"]))
    ap.add_argument("--target", type=int, default=int(AUG["formal_per_class"]),
                    help="accepted documents per class")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--leak-chars", type=int,
                    default=int(CFG["llm"]["test_isolation"]
                                ["purge_min_shared_chars"]))
    ap.add_argument("--dry-budget", action="store_true",
                    help="print the request plan and exit without calling")
    args = ap.parse_args()

    target_total = args.target * len(CLASSES)
    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        train = load_subset(ROOT, "train")
        test_rows = load_subset(ROOT, "test")
        lex = json.loads((p("configs") / "era_lexicon.json")
                         .read_text(encoding="utf-8"))
        model = os.environ.get("QWEN_MODEL_TEACHER") or "qwen3.8-flash"

        # leakage index over the FROZEN test set
        leak_idx = OverlapIndex(L=args.leak_chars,
                                step=max(args.leak_chars // 3, 1))
        for r in test_rows:
            leak_idx.add(r["sample_id"], TEXT(r))
        print(f"[1/3] inputs: train={len(train)} test={len(test_rows)} "
              f"target={target_total}/mode model={model} "
              f"leak_threshold={args.leak_chars} chars", flush=True)

        real_ref = {c: [TEXT(r) for r in train if r["category"] == c]
                    for c in CLASSES}
        plan = {}
        for mode in args.modes:
            # acceptance rate measured in the live trial; over-request to hit
            # the target without a second paid round when possible
            meas = 0.875 if mode == "normal" else 1.0
            need = math.ceil(target_total / max(meas, 0.05) * 1.10)
            plan[mode] = {"accepted_target": target_total,
                          "measured_acceptance": meas,
                          "first_round_requests": need}
            print(f"      plan {mode}: {need} calls in round 1 "
                  f"(measured acceptance {meas:.3f}, +10% margin)", flush=True)
        if args.dry_budget:
            out = out_path("results", "augmentation", "formal_plan.json")
            out.write_text(json.dumps(plan, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            print("      DRY: plan written, no calls made", flush=True)
            return 0

        print("[2/3] generating ...", flush=True)
        report = {}
        for mode in args.modes:
            client = build_live_client(model)
            aug = Augmenter(client, mode, train, CLASSES, lex, seed=SEED)
            res = None
            qf = QualityFilter(real_ref, CLASSES, era=get_era_filter())
            accepted, all_rejected, leaked = [], [], []
            by_class: dict[str, int] = {c: 0 for c in CLASSES}
            n_leaked_prev = 0
            rnd = 0
            while len(accepted) < target_total and rnd < args.max_rounds:
                rnd += 1
                # QUOTA IS PER CLASS, not global.  A global target let classes
                # drift to 131..245 because rejection rates differ by category
                # (科技 hits anachronisms far more often), which would break the
                # "equal volume as M2c" claim and confound per-class F1.
                deficit = max(args.target - by_class[c] for c in CLASSES)
                if deficit <= 0:
                    break
                rate = (qf_last_rate(accepted, all_rejected) if accepted
                        else plan[mode]["measured_acceptance"])
                per_class = int(math.ceil(deficit / max(rate, 0.05)))
                res = aug.generate(per_class, max_workers=args.workers)
                acc, rej = qf.run(res.samples)
                all_rejected.extend(rej)
                # ---- leakage check against the frozen test set ----
                clean = []
                for s in acc:
                    lab = s.get("label")
                    if lab not in by_class:
                        s["reject_reasons_offquota"] = ["offquota_label"]
                        all_rejected.append(s)
                        continue
                    q = leak_idx.query(GEN_TEXT(s))
                    if q:
                        s["leak_overlap"] = q[0]
                        leaked.append(s)
                    elif by_class[lab] >= args.target:
                        s.setdefault("reject_reasons", [])
                        all_rejected.append(dict(s, reject_reasons=["over_class_quota"]))
                    else:
                        by_class[lab] += 1
                        clean.append(s)
                accepted.extend(clean)
                n_leaked_prev = len(leaked)
                print(f"      {mode} round {rnd}: requested="
                      f"{res.provenance['requested']} accepted={len(clean)} "
                      f"screened_out={len(rej)} leaked_this_round={len(leaked) - n_leaked_prev} "
                      f"cumulative={len(accepted)}/{target_total}", flush=True)
                if res.rejected:
                    print(f"        transport errors this round: "
                          f"{len(res.rejected)}", flush=True)
            accepted = accepted[:target_total]
            final_by = {}
            for r in accepted:
                final_by[r["label"]] = final_by.get(r["label"], 0) + 1
            if len(accepted) >= target_total:
                assert sorted(final_by.values()) == [args.target] * len(CLASSES), (
                    f"{mode} is not class-balanced: {final_by}")
            outdir = p("data") / "augmented"
            outdir.mkdir(parents=True, exist_ok=True)
            fmain = outdir / f"{mode}_{len(accepted)}.jsonl"
            with open(fmain, "w", encoding="utf-8") as fh:
                for i, s in enumerate(accepted):
                    s["aug_id"] = f"{mode}-{i:05d}"
                    s["synthetic"] = True
                    s["era_boundary_year"] = lex["era_boundary_year"]
                    fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            if leaked:
                (outdir / f"{mode}_leaked_excluded.jsonl").write_text(
                    "\n".join(json.dumps(s, ensure_ascii=False)
                              for s in leaked) + "\n", encoding="utf-8")
            per_class_final = final_by
            report[mode] = {
                "n_accepted": len(accepted),
                "per_class": per_class_final,
                "n_screened_out": len(all_rejected),
                "n_leaked_excluded": len(leaked),
                "leak_threshold_chars": args.leak_chars,
                "reason_histogram": QualityFilter.reason_histogram(all_rejected),
                "flag_histogram": QualityFilter.flag_histogram(accepted),
                "leak_examples": [
                    {"gen_title": s["title"],
                     "overlap_doc": s["leak_overlap"]["overlap_doc"],
                     "min_shared_chars": s["leak_overlap"]["min_shared_chars"]}
                    for s in leaked[:10]],
                "rounds": rnd,
                "provenance": (res.provenance if res else {}),
                "client_stats": client.stats(),
            }
            bal = sorted(per_class_final.values())
            print(f"      {mode}: accepted={len(accepted)} "
                  f"screened_out={len(all_rejected)} leaked={len(leaked)} "
                  f"per_class_min={bal[0] if bal else 0} "
                  f"max={bal[-1] if bal else 0}", flush=True)
            if len(accepted) < target_total:
                print(f"      [WARN] {mode} short of target after "
                      f"{args.max_rounds} rounds", flush=True)

        print("[3/3] writing report ...", flush=True)
        out = out_path("results", "augmentation", "formal_quality_report.json")
        out.write_text(json.dumps({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model, "seed": SEED,
            "target_per_class": args.target, "classes": CLASSES,
            "era_boundary_year": lex["era_boundary_year"],
            "plan": plan, "modes": report,
            "elapsed_sec": round(time.time() - t0, 1),
            "note": "synthetic documents are labelled as synthetic and are "
                    "never presented as historical fact; leaked candidates are "
                    "excluded from training and reported, not silently dropped",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"      {out}", flush=True)
        note(SCRIPT, "formal augmentation complete",
             accepted={m: r["n_accepted"] for m, r in report.items()},
             leaked={m: r["n_leaked_excluded"] for m, r in report.items()})
    return 0


def qf_last_rate(accepted, rejected):
    tot = len(accepted) + len(rejected)
    return len(accepted) / tot if tot else 1.0


if __name__ == "__main__":
    raise SystemExit(main())