#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pilot_llm_trial.py -- V3.0 s8 indicator 3 (teacher + augmentation trial).

Runs, in one pass, everything the 12/17 report needs from the LLM side:

  1. trial generation in BOTH modes (normal / era-aware), same budget
  2. quality screening with reason histogram and acceptance rate
  3. Domain Gap: original AUC, length-matched AUC and format-ablated AUC,
     plus vocabulary overlap and era-signature coverage
  4. teacher capability / calibration / cost for every candidate model on a
     fixed subset of the VALIDATION split (never the test split)

Modes
-----
    python -X utf8 scripts/pilot_llm_trial.py --mock
        Deterministic offline transport. Verifies plumbing, produces NO
        publishable numbers (every artefact is marked mock).

    LLM_ALLOW_PAID=1 python -X utf8 scripts/pilot_llm_trial.py --live
        Real calls. Requires a key in .env AND the explicit opt-in, per V3.0.

Artefacts are only citable when the run was --live.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.augment import Augmenter                                # noqa: E402
from llm.domain_gap import auc_real_vs_generated, vocab_overlap   # noqa: E402
from llm.filter_data import QualityFilter, get_era_filter         # noqa: E402
from llm.teacher import Teacher                                   # noqa: E402
from utils.config import CFG, SEED, out_path, p                   # noqa: E402
from utils.dataio import load_subset                              # noqa: E402
from utils.runlog import logged_run, note                         # noqa: E402

SCRIPT = "scripts/pilot_llm_trial.py"


def art(dry: bool, *parts: str) -> Path:
    """Artefact path.  Mock runs land in a mock_dryrun/ namespace so a
    synthetic number can never be confused with a measured one (V3.0 s13)."""
    if dry:
        return out_path("results", *parts[:-1], "mock_dryrun", parts[-1])
    return out_path("results", *parts)



AUG = CFG["augmentation"]
TCH = CFG["teacher"]
CLASSES = list(CFG["categories"]["easy5"])


def build_mock_client():
    from llm.client import LLMClient, MockTransport

    def responder(messages):
        """Deterministic, era-plausible synthetic news."""
        blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        h = abs(hash(blob)) if False else 0
        import hashlib
        h = int(hashlib.sha256(blob.encode()).hexdigest()[:8], 16)
        cats = ["科技", "财经", "体育", "教育", "娱乐"]
        # combinatorial templates so a 30-call trial does not collapse into a
        # handful of distinct strings (which would make the dedup statistics a
        # mock artefact rather than a plumbing check)
        frag = {
            "科技": (["国产厂商发布新款", "评测机构实测", "运营商宣布扩大"],
                   ["智能手机", "笔记本电脑", "数码相框", "移动存储产品"],
                   ["将于下月在全国门店发售", "售价较上代产品下降一成",
                    "内置自主操作系统并支持3G网络"]),
            "财经": (["央行宣布", "统计部门公布", "交易所公告"],
                   ["存款准备金率", "三季度经济运行数据", "国债发行安排"],
                   ["市场流动性预期改善", "同比增幅高于市场预期",
                    "分析人士认为影响有限"]),
            "体育": (["联赛本轮", "国家队公布", "教练组表示"],
                   ["主队主场", "新一期集训名单", "下月热身赛"],
                   ["以三比一击败客队", "将重点考察年轻球员",
                    "比赛在昨晚结束"]),
            "教育": (["省招办介绍", "教育部要求", "多所高校公布"],
                   ["本科批次录取", "考研报名", "招生计划"],
                   ["录取率与去年持平", "将于下周开始征集志愿",
                    "各招生单位须严格执行复试标准"]),
            "娱乐": (["新片首映礼", "制作方称", "卫视调整"],
                   ["在京举行", "节目播出时段", "女主角一角"],
                   ["影片历时两年拍摄完成", "将根据观众反馈修改环节",
                    "主演在片中饰演一位记者"]),
        }
        pool = {
            "科技": [("国产手机厂商推出新款智能机", "该机采用自主处理器并支持3G网络，将于下月在全国门店发售。"),
                     ("笔记本电脑市场价格持续走低", "据市场监测机构统计，本月台式机与笔记本均价同比下降一成。")],
            "财经": [("央行下调存款准备金率零点五个百分点", "分析人士认为此次调整有助于改善市场流动性，债券收益率应声回落。"),
                     ("前三季度国民经济运行平稳", "国家统计局数据显示，国内生产总值同比增长百分之八点七。")],
            "体育": [("中超联赛本轮焦点战主队取胜", "凭借下半场的两粒进球，主队 in the 主场以三比一击败客队。"),
                     ("国家队公布新一期集训名单", "教练组表示将围绕下月的热身赛考察年轻球员。")],
            "教育": [("多地高校招生录取工作基本结束", "省招办介绍今年本科批次录取率与去年持平，志愿征集将于下周开始。"),
                     ("考研报名本周末截止", "教育部要求各招生单位严格执行复试标准，杜绝人情分。")],
            "娱乐": [("新片首映礼在京举行", "导演介绍影片历时两年拍摄完成，主演在片中饰演一位记者。"),
                     ("卫视综艺节目调整播出时段", "制作方称将根据观众反馈修改节目环节设置。")],
        }
        cat = None
        for c in cats:
            if f"必须属于：「{c}」" in blob or f"仅分到" in blob and c in blob:
                cat = c
                break
        cat = cat or cats[h % len(cats)]
        opts = pool[cat]
        title, lead = opts[h % len(opts)]
        if "分类器" in blob:
            body = json.dumps({"label": cat, "probs": {
                "科技": 0.62, "财经": 0.14, "体育": 0.10,
                "教育": 0.09, "娱乐": 0.05}}, ensure_ascii=False)
        else:
            a, b, c = (frag[cat][0][h % 3], frag[cat][1][(h // 3) % 3],
                       frag[cat][2][(h // 7) % 3])
            title = a + b
            lead = f"{a}{b}，{c}。"
            body = json.dumps({"label": cat, "title": title, "lead": lead},
                              ensure_ascii=False)
        return 200, {"choices": [{"message": {"content": body}}],
                    "usage": {"prompt_tokens": len(blob) // 4,
                              "completion_tokens": len(body) // 4}}

    return LLMClient(model="mock", transport=MockTransport(responder),
                     cache_dir=p("data") / "llm_cache",
                     cost_log=out_path("results", "llm", "mock_dryrun",
                                        "cost_log.jsonl"),
                     guard=False)


def build_live_client(model: str):
    from llm.client import LLMClient
    if os.environ.get("LLM_ALLOW_PAID") != "1":
        raise SystemExit("[FATAL] --live requires LLM_ALLOW_PAID=1 in the "
                         "environment (V3.0: no paid calls without explicit "
                         "opt-in)")
    return LLMClient(model=model, cache_dir=p("data") / "llm_cache",
                     cost_log=out_path("results", "llm", "cost_log.jsonl"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mock", action="store_true", help="offline transport")
    g.add_argument("--live", action="store_true", help="real API (needs opt-in)")
    ap.add_argument("--per-class", type=int, default=None,
                    help=f"trial samples per class (default {AUG['trial_per_class']})")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-teacher", action="store_true",
                    help="generation + Domain Gap only (cheap rehearsal)")
    ap.add_argument("--skip-generation", action="store_true",
                    help="teacher evaluation only")
    args = ap.parse_args()
    per_class = args.per_class or AUG["trial_per_class"]

    with logged_run(SCRIPT, {"mode": "mock" if args.mock else "live",
                             "per_class": per_class}):
        t0 = time.time()
        train = load_subset(ROOT, "train")
        valid = load_subset(ROOT, "valid")
        lex = json.loads((p("configs") / "era_lexicon.json")
                         .read_text(encoding="utf-8"))
        print(f"[1/4] train={len(train)} valid={len(valid)} "
              f"era_boundary={lex['era_boundary_year']} "
              f"mode={'MOCK' if args.mock else 'LIVE'}", flush=True)

        # dedup reference uses the FULL real text (a generated sample that
        # reproduces any part of a real document must be caught), while the
        # Domain Gap comparison must use the SAME input form as the generated
        # samples, i.e. title + lead.  Mixing the two would turn the
        # discriminator into a length detector.
        real_full = {c: [r["title"] + " " + r["body_clean"] for r in train
                         if r["category"] == c] for c in CLASSES}
        real_short = {c: [r["title"] + " " + r["lead"] for r in train
                          if r["category"] == c] for c in CLASSES}
        gen_all, quality_all, gap_all = {}, {}, {}
        modes = [] if args.skip_generation else list(AUG["modes"])
        for mode in modes:
            client = (build_mock_client() if args.mock
                      else build_live_client(os.environ.get("QWEN_MODEL_TEACHER",
                                                            "qwen3.8-flash")))
            aug = Augmenter(client, mode, train, CLASSES, lex, seed=SEED)
            print(f"\n[2/4] generating mode={mode} "
                  f"{per_class}/class = {per_class*len(CLASSES)} calls ...",
                  flush=True)
            res = aug.generate(per_class, max_workers=args.workers)
            print(f"      returned={len(res.samples)} transport_errors="
                  f"{len(res.rejected)} elapsed={res.provenance['elapsed_sec']}s",
                  flush=True)
            qf = QualityFilter(real_full, CLASSES, era=get_era_filter())
            accepted, rejected = qf.run(res.samples)
            hist = QualityFilter.reason_histogram(rejected)
            flg = QualityFilter.flag_histogram(accepted)
            print(f"      accepted={len(accepted)} rejected={len(rejected)} "
                  f"acceptance={len(accepted)/max(len(res.samples),1)*100:.1f}%",
                  flush=True)
            for k, v in list(hist.items())[:8]:
                print(f"        reject reason {k}: {v}", flush=True)
            for k, v in list(flg.items())[:8]:
                print(f"        flag on accepted {k}: {v}", flush=True)
            gen_all[mode] = accepted
            quality_all[mode] = {"provenance": res.provenance,
                                 "n_requested": per_class * len(CLASSES),
                                 "n_returned": len(res.samples),
                                 "n_accepted": len(accepted),
                                 "acceptance_rate": round(
                                     len(accepted) / max(len(res.samples), 1), 4),
                                 "reason_histogram": hist,
                                 "flag_histogram_on_accepted": flg,
                                 "per_class_accepted": {
                                     c: sum(1 for s in accepted if s["label"] == c)
                                     for c in CLASSES}}
            out = art(args.mock, "augmentation", f"{mode}_trial.jsonl")
            with open(out, "w", encoding="utf-8") as fh:
                for s in accepted:
                    fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            rej = art(args.mock, "augmentation", f"{mode}_rejected.jsonl")
            with open(rej, "w", encoding="utf-8") as fh:
                for s in rejected:
                    fh.write(json.dumps(s, ensure_ascii=False) + "\n")

            gt = [s["title"] + " " + s["lead"] for s in accepted]
            if len(gt) >= 8:
                print(f"      Domain Gap for mode={mode} ...", flush=True)
                real_cmp = [r for c in CLASSES for r in real_short[c]]
                gap = auc_real_vs_generated(real_cmp, gt, seed=SEED)
                gap["comparison_form"] = "title + lead on BOTH sides"
                gap["real_n_full_form_reference"] = sum(
                    len(v) for v in real_full.values())
                gap["vocab_overlap"] = vocab_overlap(
                    real_cmp, gt, signature_terms=lex["era_signature_terms"])
                gap_all[mode] = gap
                for key in ("auc_original", "auc_length_matched",
                            "auc_controlled"):
                    a = gap[key]
                    if a.get("status") != "ok":
                        print(f"        {key:22s} n/a "
                              f"({a.get('status')}, real={a.get('real_n')} "
                              f"gen={a.get('gen_n')})", flush=True)
                    else:
                        print(f"        {key:22s} {a['auc_mean']:.4f} "
                              f"± {a['auc_std']:.4f} (folds={a['folds']}, "
                              f"n={a['n']})", flush=True)
                print(f"        era signature coverage "
                      f"{gap['vocab_overlap']['era_signature_coverage']:.3f}",
                      flush=True)

        print("\n[3/4] teacher capability / calibration / cost ...", flush=True)
        per_cls = TCH["eval_per_class"]
        eval_rows = []
        for c in CLASSES:
            eval_rows += [r for r in valid if r["category"] == c][:per_cls]
        teacher_all = {}
        if args.skip_teacher:
            print("      SKIPPED (--skip-teacher)", flush=True)
        else:
            for model in (["mock"] if args.mock else TCH["models"]):
                client = (build_mock_client() if args.mock
                          else build_live_client(model))
                th = Teacher(client, CLASSES)
                r = th.evaluate(eval_rows, max_workers=args.workers)
                teacher_all[model] = r
                print(f"      {model}: n={r['n_effective']}/{r['n_requested']} "
                      f"acc={r.get('accuracy',0)*100:.2f}% "
                      f"macroF1={r.get('macro_f1',0)*100:.2f}% "
                      f"entropy={r.get('entropy_mean_bits',0):.3f}bit "
                      f"near-onehot={r.get('frac_near_onehot',0)*100:.0f}% "
                      f"ECE={r.get('ece',0):.3f} "
                      f"cost=${r['tokens']['cost_usd']:.6f}", flush=True)
                for w in r["warnings"]:
                    print(f"        [WARN] {w}", flush=True)

        print("[4/4] writing summary ...", flush=True)
        summary = {
            "run_mode": "mock" if args.mock else "live",
            "publishable": bool(args.live),
            "notice": ("MOCK RUN: synthetic responses produced by an offline "
                       "transport. These numbers validate plumbing only and "
                       "must never be cited as experimental results."
                       if args.mock else "LIVE run against the configured "
                       "teacher models."),
            "per_class_trial": per_class,
            "skipped": {"teacher": bool(args.skip_teacher),
                        "generation": bool(args.skip_generation)},
            "classes": CLASSES,
            "era_boundary_year": lex["era_boundary_year"],
            "generation": quality_all,
            "generation_modes_run": modes,
            "domain_gap": gap_all,
            "teacher": teacher_all,
            "eval_n": len(eval_rows),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        out = art(args.mock, "augmentation", "trial_summary.json")
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"      {out}", flush=True)
        print(f"[done] {time.time()-t0:.1f}s  "
              f"{'(MOCK - not citable)' if args.mock else '(LIVE)'}", flush=True)
        note(SCRIPT, "trial complete", mode=summary["run_mode"],
             accepted={m: q["n_accepted"] for m, q in quality_all.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())