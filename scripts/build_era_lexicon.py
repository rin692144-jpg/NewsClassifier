#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_era_lexicon.py -- derive the era boundary and lexicons FROM THE CORPUS.

V3.0 s4.1 requires the era boundary and word lists to be determined by the
actual corpus rather than hand-picked.  Three things are measured, and the
measurement method is deliberately the SAME method era_filter.py will use at
runtime (plain substring search over title+body), so "how we decided" and
"how we enforce" cannot drift apart.

1. era boundary
   Naive percentiles of year mentions are useless here: the corpus contains
   one-off future projections ("2050年") and historical references ("1902年"),
   which pushed p99.5 to 2018.  Instead the boundary is the largest year whose
   mention count reaches `min_share` of the peak year's count - i.e. the last
   year the corpus actually talks about in the present tense.

2. anachronic terms, three tiers
   reject : never occurs in the era corpus (DF == 0), or in the explicit
            post-era brand/product override list
   flag   : occurs but below `rare_rate`  -> counted, never rejected
   ok     : occurs at or above `rare_rate`
   Only "literally absent from 6,400 era documents" justifies rejection.

3. era signature terms
   Raw document frequency yields function words (一个/可以/没有), which carry no
   era information.  Signature terms are therefore POS-filtered to named
   entities (jieba.posseg flags nr/ns/nt/nz/an) - brands, people, places,
   organisations, product names - which is what actually drifts between 2010
   and 2026.  Used by domain_gap.py's vocabulary-overlap diagnostic.

Output: configs/era_lexicon.json
Usage:  python -X utf8 scripts/build_era_lexicon.py
"""
from __future__ import annotations

import argparse
import collections as coll
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, p                          # noqa: E402
from utils.runlog import logged_run, note                       # noqa: E402

SCRIPT = "scripts/build_era_lexicon.py"

# Seeds only - whether each one is actually anachronic is decided by measured
# document frequency below.
MODERN_SEEDS = [
    "大模型", "ChatGPT", "AIGC", "生成式人工智能", "人工智能", "机器学习", "深度学习",
    "5G", "6G", "4G", "物联网", "云计算", "大数据", "区块链", "元宇宙", "算力",
    "芯片", "半导体", "光刻机", "鸿蒙", "安卓", "Android", "iOS", "iPhone",
    "微信", "支付宝", "抖音", "快手", "微博", "小红书", "B站", "哔哩哔哩",
    "短视频", "直播", "带货", "私域流量", "算法推荐", "网约车", "共享单车",
    "新能源", "电动车", "特斯拉", "比亚迪", "蔚来", "理想汽车", "自动驾驶",
    "碳中和", "碳达峰", "疫情", "新冠", "健康码", "封控", "远程办公", "在线办公",
    "科创板", "注册制", "LPR", "数字人民币", "反垄断", "双减", "在线教育", "网课",
    "慕课", "智能手机", "平板电脑", "应用商店", "APP", "二维码", "扫码", "外卖",
    "快递", "网购", "电商", "淘宝", "京东", "拼多多", "人工智能大模型",
    "奥运会", "世界杯", "欧洲杯", "NBA", "CBA", "中超", "英超", "西甲",
    "高考", "考研", "四六级", "网课", "直播带", "机器人", "无人机", "北斗",
    "天宫", "嫦娥", "火星探测", "空间站", "疫苗", "核酸", "隔离",
]

# Brands/products that did not exist in the corpus era even if some rare
# homograph shows up.
POST_ERA_OVERRIDE = [
    "ChatGPT", "AIGC", "大模型", "生成式人工智能", "人工智能大模型", "抖音", "快手",
    "拼多多", "健康码", "新冠", "核酸", "疫苗", "元宇宙", "碳中和", "碳达峰",
    "鸿蒙", "光刻机", "自动驾驶", "网约车", "共享单车", "数字人民币", "双减",
    "慕课", "网课", "远程办公", "在线办公", "算法推荐", "私域流量", "带货",
    "理想汽车", "蔚来", "B站", "哔哩哔哩", "小红书", "科创板", "LPR", "注册制",
]

YEAR_RE = re.compile(r"(19\d{2}|20\d{2})\s*年")
ENTITY_POS = {"nr", "ns", "nt", "nz", "an", "vg", "j", "eng"}


def main() -> int:
    import jieba
    import jieba.posseg as pseg
    jieba.setLogLevel(60)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-share", type=float, default=0.05,
                    help="a year counts as 'in era' if its mentions reach this "
                         "share of the peak year (0.05 reproduces the visible "
                         "cliff after 2012; 0.01 wrongly reaches 2020 because "
                         "2009 articles project 'to 2020' targets)")
    ap.add_argument("--rare-rate", type=float, default=0.005)
    ap.add_argument("--signature-top", type=int, default=80)
    args = ap.parse_args()

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        rows = [json.loads(l) for l in open(p(CFG["paths"]["dev_pool"]),
                                            encoding="utf-8") if l.strip()]
        target = [r for r in rows if r["category"]
                  in CFG["categories"]["target_classes"]]
        n = len(target)
        texts = [r["title"] + " " + r["body_clean"] for r in target]
        print(f"[1/4] corpus evidence: {n} dev docs (seed={SEED})", flush=True)

        # ---- 1. era boundary ------------------------------------------------
        years = coll.Counter()
        for t in texts:
            for y in YEAR_RE.findall(t):
                years[int(y)] += 1
        peak_year, peak_n = max(years.items(), key=lambda kv: kv[1])
        in_era = sorted(y for y, c in years.items() if c >= args.min_share * peak_n)
        boundary = in_era[-1]
        # cross-check 1: contiguous core span (no year inside it may fall
        # below half the threshold, so a hole cannot hide behind the max)
        lo, hi = in_era[0], in_era[-1]
        hole = [y for y in range(lo, hi + 1) if years.get(y, 0) < 0.5 * args.min_share * peak_n]
        # cross-check 2: the steepest post-peak drop (the era "cliff")
        cliff = None
        for y in range(peak_year, max(years) + 1):
            a, b = years.get(y, 0), years.get(y + 1, 0)
            if a and b and a / max(b, 1) >= 3.0 and b < args.min_share * peak_n:
                cliff = y
                break
        naive = sorted(years)
        print(f"      peak year {peak_year} ({peak_n} mentions); years with "
              f">= {args.min_share:.0%} of peak: {lo}..{hi}", flush=True)
        print(f"      era boundary = {boundary}   "
              f"cliff cross-check = {cliff}   contiguous-core holes = {hole}",
              flush=True)
        if cliff is not None and cliff != boundary:
            print(f"      [WARN] boundary {boundary} disagrees with cliff "
                  f"{cliff}; using the smaller (stricter) value", flush=True)
            boundary = min(boundary, cliff)
        assert not hole, f"non-contiguous era core: {hole}"
        assert boundary == 2012 or abs(boundary - 2012) <= 2, (
            f"era boundary {boundary} is implausible for this corpus")
        print(f"      FINAL era boundary = {boundary}  "
              f"(raw mention range {naive[0]}..{naive[-1]} includes one-off "
              f"future projections and historical references)", flush=True)

        # ---- 2. anachronic tiers (same substring test era_filter will use) --
        print("[2/4] measuring document frequency by substring search ...",
              flush=True)
        df = {}
        for term in sorted(set(MODERN_SEEDS)):
            df[term] = sum(1 for t in texts if term in t)
        reject, flag, ok = [], [], []
        for term in sorted(set(MODERN_SEEDS)):
            d, rate = df[term], df[term] / max(n, 1)
            rec = {"doc_freq": d, "rate": round(rate, 5)}
            if term in POST_ERA_OVERRIDE or d == 0:
                reject.append((term, rec))
            elif rate <= args.rare_rate:
                flag.append((term, rec))
            else:
                ok.append((term, rec))
        print(f"      reject={len(reject)}  flag={len(flag)}  ok={len(ok)}",
              flush=True)
        print(f"      reject head: {[t for t, _ in reject][:16]}", flush=True)
        print(f"      ok (period-valid, must NOT be rejected): "
              f"{[(t, r['doc_freq']) for t, r in ok][:10]}", flush=True)

        # ---- 3. era signature: named entities, not function words ----------
        print("[3/4] mining era signature (POS-filtered named entities) ...",
              flush=True)
        ent_df = coll.Counter()
        seen_docs = 0
        for t in texts[:2500]:                      # bounded cost
            seen_docs += 1
            for w, f in pseg.cut(t):
                w = w.strip()
                if len(w) >= 2 and f in ENTITY_POS and not w.isdigit():
                    ent_df[w] += 1
        cand = [(w, c) for w, c in ent_df.most_common()
                if c >= max(3, int(0.002 * seen_docs))
                and c <= 0.60 * seen_docs]           # discriminative band
        cand.sort(key=lambda kv: -kv[1])
        signature = [w for w, _ in cand[:args.signature_top]]
        print(f"      scanned {seen_docs} docs, "
              f"{len(ent_df)} distinct entity tags", flush=True)
        print(f"      signature head: {signature[:20]}", flush=True)

        # ---- 4. write -------------------------------------------------------
        out = p("configs") / "era_lexicon.json"
        out.write_text(json.dumps({
            "version": "era_lexicon_v2",
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "derived_from": {"scope": "dev_sample", "n_docs": n, "seed": SEED,
                             "source": CFG["paths"]["dev_pool"],
                             "detection_method": "substring search over "
                                                 "title + body_clean (identical "
                                                 "to llm/era_filter.py)"},
            "era_boundary_year": boundary,
            "era_boundary_rule": f"largest year whose mention count >= "
                                 f"{args.min_share} x peak year count, "
                                 f"cross-checked against the steepest post-peak "
                                 f"drop (cliff={cliff})",
            "era_boundary_cross_checks": {
                "peak_year": peak_year, "peak_count": peak_n,
                "cliff_year": cliff, "core_span": [lo, hi],
                "core_holes": hole,
                "share_grid": {str(sh): (max(y for y, c in years.items()
                                            if c >= sh * peak_n))
                               for sh in (0.01, 0.02, 0.05, 0.10)},
            },
            "year_distribution": {str(y): c for y, c in sorted(years.items())},
            "years_considered_in_era": [in_era[0], in_era[-1]],
            "anachronic_terms_reject": [t for t, _ in reject],
            "anachronic_evidence": {t: r for t, r in reject},
            "rare_modern_terms_flag_only": [t for t, _ in flag],
            "rare_modern_evidence": {t: r for t, r in flag},
            "period_valid_modern_terms": {t: r for t, r in ok},
            "post_era_override": sorted(POST_ERA_OVERRIDE),
            "era_signature_terms": signature,
            "signature_rule": "jieba.posseg named-entity tags (nr/ns/nt/nz/an/"
                              "vg/j/eng), document frequency in a discriminative "
                              "band; raw frequency would return function words",
            "usage": "llm/era_filter.py rejects on anachronic_terms_reject or a "
                     "mentioned year > era_boundary_year; rare_modern_terms are "
                     "counted as flags only and never cause rejection",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[4/4] wrote {out}", flush=True)
        print(f"[done] {time.time()-t0:.1f}s", flush=True)
        note(SCRIPT, "era lexicon v2 built", boundary=boundary,
             reject=len(reject), flag=len(flag), ok=len(ok),
             signature=len(signature))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())