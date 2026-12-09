#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""explore_dataset.py -- corpus statistics + EDA figures.

V3.0 s10.2.  Two measurement scopes are kept strictly separate and always
labelled in the outputs:

  * ``full_corpus``  -- every valid document, derived from the ZIP central
                        directory (file_size only, no decompression).
  * ``dev_sample``   -- the dev pool written by extract_dataset.py; all text
                        level statistics (lengths, duplicates, era words,
                        source fingerprints) come from here.

Figure labels are English (V3.0 s10.2); the Chinese -> English category
mapping is written to results/eda/category_mapping.csv.

Usage
-----
    python scripts/explore_dataset.py
    python scripts/explore_dataset.py --word-sample 2000 --dup-sample 2000
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p                 # noqa: E402
from utils.plotstyle import base_style                          # noqa: E402
from utils.runlog import logged_run, note                       # noqa: E402
from utils.textclean import SOURCE_MARKERS, normalize_text      # noqa: E402

base_style()
import matplotlib.pyplot as plt                                 # noqa: E402

SCRIPT = "scripts/explore_dataset.py"
LABEL_EN = CFG["categories"]["label_en"]
ALL14 = list(CFG["categories"]["all14"])
TARGET = list(CFG["categories"]["target_classes"])

# Era marker lexicons.  OLD = vocabulary typical of the 2005-2012 corpus,
# NEW = vocabulary a 2026 LLM would reach for.  Used to quantify the
# temporal mismatch that the era-aware augmentation prompt has to fight.
ERA_OLD = ["基金", "金融危机", "奥运会", "3G", "姚明", "刘翔", "诺基亚", "摩托罗拉",
           "黑莓", "塞班", "彩铃", "开心网", "校内网", "开心农场", "MP4", "U盘",
           "淘宝", "次贷", "甲流", "世博", "炒股", "GDP", "Windows 7", "iPhone 4",
           "股票", "楼市", "央行", "房价"]
ERA_NEW = ["大模型", "ChatGPT", "AIGC", "人工智能", "5G", "6G", "新能源", "电动车",
           "特斯拉", "比亚迪", "短视频", "直播", "抖音", "快手", "微信", "支付宝",
           "芯片", "算力", "自动驾驶", "元宇宙", "碳中和", "疫情", "云计算",
           "机器人", "算法推荐", "网红", "带货", "私域流量"]

SUMMARY_ROWS: list[tuple] = []


def add(scope, metric, value, unit, n, seed, note_txt=""):
    SUMMARY_ROWS.append({
        "scope": scope, "metric": metric, "value": value, "unit": unit,
        "n": n, "seed": seed, "note": note_txt,
    })


def fmt(x, nd=2):
    if isinstance(x, float):
        return round(x, nd)
    return x


def footer(fig, text):
    fig.text(0.01, 0.012, text, fontsize=6.5, color="#555555", ha="left")


def load_dev_pool():
    path = p(CFG["paths"]["dev_pool"])
    if not path.exists():
        raise SystemExit(f"[FATAL] dev pool missing: {path}\n"
                         f"        run scripts/extract_dataset.py first")
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pct_stats(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size), "mean": round(float(a.mean()), 2),
        "std": round(float(a.std(ddof=1)), 2) if a.size > 1 else 0.0,
        "min": int(a.min()), "p25": int(np.percentile(a, 25)),
        "median": int(np.median(a)), "p75": int(np.percentile(a, 75)),
        "p90": int(np.percentile(a, 90)), "p95": int(np.percentile(a, 95)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
    }


# --------------------------------------------------------------------------
def corpus_scope():
    idx = p("data") / "manifests" / "full_index.csv"
    if not idx.exists():
        note(SCRIPT, "full_index.csv missing, skipping corpus scope", path=str(idx))
        return None
    counts = Counter()
    sizes = defaultdict(list)
    n = 0
    with open(idx, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            counts[row["category"]] += 1
            sizes[row["category"]].append(int(row["file_size"]))
            n += 1
    all_sizes = [s for v in sizes.values() for s in v]
    st = pct_stats(all_sizes)
    add("full_corpus", "valid_documents", n, "count", n, "-",
        "ZIP central directory; __MACOSX/._* filtered")
    add("full_corpus", "categories", len(counts), "count", n, "-", "")
    add("full_corpus", "file_size_mean", st["mean"], "bytes", n, "-",
        "UTF-8 Chinese ~= 3 bytes/char")
    add("full_corpus", "file_size_median", st["median"], "bytes", n, "-", "")
    add("full_corpus", "approx_chars_mean", round(st["mean"] / 3), "chars", n, "-",
        "file_size/3, rough")
    for c in ALL14:
        if c in counts:
            s = pct_stats(sizes[c])
            add("full_corpus", f"count[{LABEL_EN.get(c,c)}:{c}]", counts[c],
                "docs", counts[c], "-", f"median_file_size={s['median']}B")
    return counts, sizes, n


def fig01_category(counts, n_total):
    order = [c for c in ALL14 if c in counts]
    en = [LABEL_EN.get(c, c) for c in order]
    vals = [counts[c] for c in order]
    colors = ["#c0392b" if c in TARGET else "#95a5a6" for c in order]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    bars = ax.bar(range(len(order)), vals, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(en, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("documents")
    ax.set_title("THUCNews corpus: document count per category", fontsize=11)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center",
                va="bottom", fontsize=6.5)
    ax.grid(axis="y", alpha=.25, lw=.5)
    ax.set_axisbelow(True)
    footer(fig, f"scope=full_corpus  n={n_total:,} docs  source=data/manifests/"
                f"full_index.csv (ZIP central directory)  red = selected target "
                f"classes  zh->en map: results/eda/category_mapping.csv")
    fig.tight_layout(rect=(0, .05, 1, 1))
    out = out_path("results", "eda", "fig01_category_distribution.png")
    fig.savefig(out); plt.close(fig)
    return out


def fig02_length(rows):
    tgt = [r for r in rows if r["category"] in TARGET]
    tl = [r["n_title_chars"] for r in tgt]
    br = [r["n_body_chars_raw"] for r in tgt]
    bc = [r["n_body_chars_clean"] for r in tgt]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=150)
    specs = [("title length (chars)", tl, "#2980b9", 60),
             ("body length BEFORE cleaning (chars)", br, "#7f8c8d", 3000),
             ("body length AFTER cleaning (chars)", bc, "#27ae60", 3000)]
    for ax, (name, vals, col, xmax) in zip(axes, specs):
        v = np.clip(np.asarray(vals), 0, xmax)
        ax.hist(v, bins=60, color=col, alpha=.85)
        med = int(np.median(vals))
        ax.axvline(med, color="#c0392b", lw=1.2, ls="--")
        ax.set_title(f"{name}\nmedian={med}  mean={np.mean(vals):.0f}", fontsize=9)
        ax.set_xlabel(f"chars (clipped at {xmax})" if xmax < max(vals) else "chars",
                      fontsize=8)
        ax.set_ylabel("documents", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.suptitle("THUCNews length distribution (target classes, dev sample)",
                 fontsize=11)
    footer(fig, f"scope=dev_sample  n={len(tgt):,} docs (8 target classes)  "
                f"seed={SEED}  source=data/dev/dev_pool.jsonl  "
                f"cleaning=NFKC + byline/source-line stripping (utils/textclean.py)")
    fig.tight_layout(rect=(0, .06, 1, .93))
    out = out_path("results", "eda", "fig02_length_distribution.png")
    fig.savefig(out); plt.close(fig)
    return out, (tl, br, bc)


def fig03_era(rows, per_cat_out):
    tgt = [r for r in rows if r["category"] in TARGET]
    n = len(tgt)

    def hits(words):
        c = Counter()
        for w in words:
            k = sum(1 for r in tgt if w in r["raw_text"])
            c[w] = k
        return c

    old, new = hits(ERA_OLD), hits(ERA_NEW)
    for w, v in old.items():
        add("dev_sample", f"era_old_hits[{w}]", v, "docs", n, SEED,
            f"{v/n*100:.1f}% of target-class docs")
    for w, v in new.items():
        add("dev_sample", f"era_new_hits[{w}]", v, "docs", n, SEED,
            f"{v/n*100:.1f}% of target-class docs")
    t_old, t_new = sum(old.values()), sum(new.values())
    add("dev_sample", "era_old_total_hits", t_old, "hits", n, SEED, "")
    add("dev_sample", "era_new_total_hits", t_new, "hits", n, SEED, "")
    add("dev_sample", "era_old_to_new_ratio",
        round(t_old / max(t_new, 1), 2), "ratio", n, SEED,
        "temporal mismatch indicator: corpus is 2005-2012 news")

    per_cat_out["era_old"] = old
    per_cat_out["era_new"] = new

    shown = [cnt for cnt in (old, new) if cnt]
    n_rows = max((sum(1 for v in cnt.values() if v > 0) for cnt in shown),
                 default=8)
    fig_h = max(4.6, 0.30 * n_rows + 1.6)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, fig_h), dpi=150,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, (name, cnt, col) in zip(axes, [
            ("corpus-era vocabulary (2005-2012)", old, "#8e44ad"),
            ("modern-LLM vocabulary (2020+)", new, "#e67e22")]):
        items = [(w, v) for w, v in sorted(cnt.items(), key=lambda kv: -kv[1])
                 if v > 0]
        words = [w for w, _ in items]
        vals = [v / n * 100 for _, v in items]
        ax.barh(range(len(words))[::-1], vals, color=col, alpha=.85)
        ax.set_yticks(range(len(words))[::-1])
        ax.set_yticklabels(words, fontsize=8)
        ax.set_ylim(-0.8, len(words) - 0.2)
        ax.set_xlabel("% of documents containing the term", fontsize=8)
        ax.set_title(f"{name}\ntotal hits={sum(cnt.values()):,}", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=.25, lw=.5); ax.set_axisbelow(True)
    fig.suptitle("Temporal mismatch: what the corpus talks about vs what a "
                 "2026 LLM would generate", fontsize=11)
    footer(fig, f"scope=dev_sample  n={n:,} docs (8 target classes)  seed={SEED}  "
                f"metric=document hit rate (a doc counts once per term)  "
                f"lexicons: ERA_OLD({len(ERA_OLD)} terms) / ERA_NEW({len(ERA_NEW)} terms) "
                f"in scripts/explore_dataset.py")
    fig.tight_layout(rect=(0, .07, 1, .92))
    out = out_path("results", "eda", "fig03_era_word_frequency.png")
    fig.savefig(out); plt.close(fig)
    return out


def fig04_source(rows, per_cat_out):
    tgt = [r for r in rows if r["category"] in TARGET]
    per_cat_docs = Counter(r["category"] for r in tgt)
    mat = defaultdict(Counter)
    for r in tgt:
        for m in r.get("source_markers_head600", []):
            mat[m][r["category"]] += 1
    totals = {m: sum(c.values()) for m, c in mat.items()}
    top = [m for m, _ in sorted(totals.items(), key=lambda kv: -kv[1])[:14]]
    cats = [c for c in TARGET if c in per_cat_docs]
    # normalise to hits per 1000 docs so the 800/class sampling is comparable
    Z = np.zeros((len(top), len(cats)))
    for i, m in enumerate(top):
        for j, c in enumerate(cats):
            Z[i, j] = mat[m][c] / per_cat_docs[c] * 1000
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=150)
    im = ax.imshow(Z, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{LABEL_EN.get(c,c)}\n({c})" for c in cats], fontsize=7.5)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top, fontsize=7.5)
    for i in range(len(top)):
        for j in range(len(cats)):
            v = Z[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                    color="black" if v < Z.max() * .6 else "white")
    ax.set_title("Source-line fingerprint vs category (hits per 1000 docs)",
                 fontsize=11)
    fig.colorbar(im, ax=ax, shrink=.8, label="hits / 1000 docs")
    footer(fig, f"scope=dev_sample  n={len(tgt):,} docs  seed={SEED}  "
                f"counted over the first 600 chars of each raw document  "
                f"marker lexicon: utils/textclean.SOURCE_MARKERS "
                f"({len(SOURCE_MARKERS)} entries); top {len(top)} shown  "
                f"a strong category-specific diagonal = shortcut-feature risk")
    fig.tight_layout(rect=(0, .07, 1, 1))
    out = out_path("results", "eda", "fig04_source_marker_heatmap.png")
    fig.savefig(out); plt.close(fig)

    csv_out = out_path("results", "eda", "source_marker_by_category.csv")
    with open(csv_out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["marker"] + [f"{LABEL_EN.get(c,c)}_per1000" for c in cats]
                   + ["total_docs"])
        for m, _ in sorted(totals.items(), key=lambda kv: -kv[1]):
            w.writerow([m] + [round(mat[m][c] / per_cat_docs[c] * 1000, 2)
                              for c in cats] + [totals[m]])
    per_cat_out["source_top"] = top
    return out, csv_out


def duplicates(rows, sample_n, seed):
    tgt = [r for r in rows if r["category"] in TARGET]
    n = len(tgt)
    title_c = Counter(r["title"] for r in tgt if r["title"])
    body_c = Counter(r["body_clean"][:2000] for r in tgt if r["body_clean"])
    dup_title_groups = sum(1 for v in title_c.values() if v > 1)
    dup_title_docs = sum(v for v in title_c.values() if v > 1)
    dup_body_groups = sum(1 for v in body_c.values() if v > 1)
    dup_body_docs = sum(v for v in body_c.values() if v > 1)

    def shingles(s, k=8):
        s = "".join(s.split())[:1500]
        return {s[i:i + k] for i in range(max(len(s) - k + 1, 1))}

    rng = random.Random(seed)
    idx = rng.sample(range(n), min(sample_n, n))
    sh = [shingles(tgt[i]["body_clean"]) for i in idx]
    window = 40
    examined = hits = cross_hits = 0
    examples = []
    for a in range(len(sh)):
        for b in range(a + 1, min(a + window, len(sh))):
            union = len(sh[a] | sh[b])
            if not union:
                continue
            examined += 1
            j = len(sh[a] & sh[b]) / union
            if j > 0.7:
                hits += 1
                if tgt[idx[a]]["category"] != tgt[idx[b]]["category"]:
                    cross_hits += 1
                    if len(examples) < 10:
                        examples.append({
                            "a": tgt[idx[a]]["sample_id"],
                            "b": tgt[idx[b]]["sample_id"],
                            "jaccard": round(j, 3)})
    rate = hits / examined if examined else 0.0
    add("dev_sample", "exact_dup_title_groups", dup_title_groups, "groups", n, seed,
        "identical title strings")
    add("dev_sample", "exact_dup_title_docs", dup_title_docs, "docs", n, seed,
        f"{dup_title_docs/n*100:.2f}% of target-class docs")
    add("dev_sample", "exact_dup_body_groups", dup_body_groups, "groups", n, seed,
        "identical first 2000 chars of cleaned body")
    add("dev_sample", "exact_dup_body_docs", dup_body_docs, "docs", n, seed,
        f"{dup_body_docs/n*100:.2f}%")
    add("dev_sample", "near_dup_pairs_examined", examined, "pairs", len(idx), seed,
        f"8-char shingle Jaccard, sliding window={window}")
    add("dev_sample", "near_dup_pairs_over_0.7", hits, "pairs", len(idx), seed, "")
    add("dev_sample", "near_dup_pair_rate", round(rate, 6), "rate", examined, seed,
        "0 means THUCNews has no internal near-duplicates in this sample, so any "
        "generated text close to a test doc is memory leakage, not corpus dup")
    add("dev_sample", "near_dup_cross_category_pairs", cross_hits, "pairs",
        examined, seed, "cross-category near-dups = label-noise evidence")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), dpi=150)
    axes[0].bar(["title", "body[:2000]"], [dup_title_docs, dup_body_docs],
                color=["#2980b9", "#16a085"])
    axes[0].set_title(f"exact duplicates\n({dup_title_docs} / {dup_body_docs} docs)",
                      fontsize=9)
    axes[0].set_ylabel("documents in a duplicate group", fontsize=8)
    axes[1].bar(["examined", "Jaccard>0.7"], [examined, hits],
                color=["#95a5a6", "#c0392b"])
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_title(f"near-duplicate shingle pairs\nrate={rate*100:.3f}%",
                      fontsize=9)
    axes[1].set_ylabel("pairs (symlog)", fontsize=8)
    axes[2].bar(["same-cat", "cross-cat"], [hits - cross_hits, cross_hits],
                color=["#8e44ad", "#e67e22"])
    axes[2].set_title("near-dup pairs by label agreement", fontsize=9)
    axes[2].set_ylabel("pairs", fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=7.5); ax.grid(axis="y", alpha=.25, lw=.5)
        ax.set_axisbelow(True)
    fig.suptitle("Duplicate / near-duplicate diagnosis (target classes)", fontsize=11)
    footer(fig, f"scope=dev_sample  n={n:,} docs; near-dup subsample n={len(idx):,} "
                f"(seed={seed}), {examined:,} pairs examined, 8-char shingles over "
                f"the first 1500 chars of the cleaned body, threshold Jaccard>0.7")
    fig.tight_layout(rect=(0, .07, 1, .9))
    out = out_path("results", "eda", "fig05_duplicate_diagnosis.png")
    fig.savefig(out); plt.close(fig)
    return out, examples


def cleaning_stats(rows):
    tgt = [r for r in rows if r["category"] in TARGET]
    n = len(tgt)
    fired = Counter()
    for r in tgt:
        for f in r.get("clean_fired", []):
            fired[f.split(":")[0]] += 1
    stripped = [r["chars_stripped"] for r in tgt]
    with_marker = sum(1 for r in tgt if r.get("source_markers_head600"))
    empty_body = sum(1 for r in tgt if not r["body_clean"])
    empty_all = sum(1 for r in tgt if r.get("is_empty"))
    title_has_marker = sum(
        1 for r in tgt
        if any(m in r["title"] for m in SOURCE_MARKERS))
    add("dev_sample", "docs_any_clean_rule_fired",
        sum(1 for r in tgt if r.get("clean_fired")), "docs", n, SEED,
        f"{sum(1 for r in tgt if r.get('clean_fired'))/n*100:.1f}%")
    for k, v in fired.most_common():
        add("dev_sample", f"clean_rule[{k}]", v, "docs", n, SEED,
            f"{v/n*100:.1f}% of target-class docs")
    add("dev_sample", "chars_stripped_mean", round(statistics.fmean(stripped), 2),
        "chars", n, SEED, "body_raw -> body_clean")
    add("dev_sample", "chars_stripped_median", int(statistics.median(stripped)),
        "chars", n, SEED, "")
    add("dev_sample", "docs_with_source_marker_head600", with_marker, "docs", n,
        SEED, f"{with_marker/n*100:.1f}%  (marker lexicon n={len(SOURCE_MARKERS)})")
    add("dev_sample", "docs_with_source_marker_in_TITLE", title_has_marker,
        "docs", n, SEED,
        f"{title_has_marker/n*100:.1f}%  titles are NOT cleaned by design")
    add("dev_sample", "docs_empty_body_after_clean", empty_body, "docs", n, SEED,
        f"{empty_body/n*100:.1f}%  single-line documents (title only)")
    add("dev_sample", "docs_fully_empty", empty_all, "docs", n, SEED, "")
    return fired


def word_lengths(rows, sample_n, seed):
    import jieba
    jieba.setLogLevel(60)
    tgt = [r for r in rows if r["category"] in TARGET and r["body_clean"]]
    rng = random.Random(seed)
    sub = rng.sample(tgt, min(sample_n, len(tgt)))
    wc_body = [len(list(jieba.cut(r["body_clean"]))) for r in sub]
    wc_lead = [len(list(jieba.cut(r["lead"]))) for r in sub]
    wc_tl = [len(list(jieba.cut(r["title"] + " " + r["lead"]))) for r in sub]
    chars = Counter()
    for r in sub:
        chars.update(normalize_text(r["title"] + r["body_clean"])[:3000])
    han = {k: v for k, v in chars.items() if "\u4e00" <= k <= "\u9fff"}
    for name, vals in [("body_clean_words", wc_body), ("lead_words", wc_lead),
                       ("title_plus_lead_words", wc_tl)]:
        st = pct_stats(vals)
        for k, v in st.items():
            add("dev_sample", f"{name}_{k}", v, "jieba tokens", len(sub), seed,
                "jieba default dictionary")
    add("dev_sample", "distinct_han_chars", len(han), "chars", len(sub), seed,
        "over title+body_clean[:3000]")
    add("dev_sample", "docs_over_128_words",
        sum(1 for v in wc_body if v > 128), "docs", len(sub), seed,
        f"{sum(1 for v in wc_body if v > 128)/len(sub)*100:.1f}%  "
        f"relevant for max_len=128 truncation")
    return pct_stats(wc_body), pct_stats(wc_tl), len(han)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--word-sample", type=int, default=2000,
                    help="docs used for jieba word-count statistics")
    ap.add_argument("--dup-sample", type=int, default=2000,
                    help="docs used for the near-duplicate shingle scan")
    args = ap.parse_args()

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        print("[1/7] full-corpus scope (full_index.csv) ...", flush=True)
        corpus = corpus_scope()
        n_total = corpus[2] if corpus else 0

        print("[2/7] loading dev pool ...", flush=True)
        rows = load_dev_pool()
        print(f"      {len(rows)} records", flush=True)
        add("dev_sample", "records", len(rows), "docs", len(rows), SEED,
            "data/dev/dev_pool.jsonl")
        for split, k in sorted(Counter(r["dev_split"] for r in rows).items()):
            add("dev_sample", f"split[{split}]", k, "docs", len(rows), SEED, "")

        print("[3/7] fig01 category distribution ...", flush=True)
        f1 = fig01_category(corpus[0], n_total) if corpus else None

        print("[4/7] fig02 lengths + cleaning stats ...", flush=True)
        f2, (tl, br, bc) = fig02_length(rows)
        for name, vals in [("title_chars", tl), ("body_chars_raw", br),
                           ("body_chars_clean", bc)]:
            for k, v in pct_stats(vals).items():
                add("dev_sample", f"{name}_{k}", v, "chars", len(vals), SEED, "")
        cleaning_stats(rows)

        print("[5/7] fig03 era vocabulary ...", flush=True)
        per_cat = {}
        f3 = fig03_era(rows, per_cat)

        print("[6/7] fig04 source fingerprint + fig05 duplicates ...", flush=True)
        f4, f4csv = fig04_source(rows, per_cat)
        f5, dup_examples = duplicates(rows, args.dup_sample, SEED)
        wc_body, wc_tl, n_han = word_lengths(rows, args.word_sample, SEED)
        print(f"      body words median={wc_body['median']}  "
              f"title+lead words median={wc_tl['median']}  "
              f"distinct han chars={n_han}", flush=True)

        print("[7/7] writing outputs ...", flush=True)
        out = out_path("results", "eda", "dataset_summary.csv")
        with open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["scope", "metric", "value",
                                               "unit", "n", "seed", "note"])
            w.writeheader()
            w.writerows(SUMMARY_ROWS)
        map_out = out_path("results", "eda", "category_mapping.csv")
        with open(map_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["category_zh", "category_en", "in_target_classes",
                        "corpus_docs"])
            counts = corpus[0] if corpus else {}
            for c in ALL14:
                w.writerow([c, LABEL_EN.get(c, ""), int(c in TARGET),
                            counts.get(c, "")])
        era_out = out_path("results", "eda", "era_words.csv")
        with open(era_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["lexicon", "term", "docs_hit", "pct_of_target_docs"])
            n_t = sum(1 for r in rows if r["category"] in TARGET)
            for lex, cnt in [("old", per_cat.get("era_old", {})),
                             ("new", per_cat.get("era_new", {}))]:
                for term, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
                    w.writerow([lex, term, v, round(v / n_t * 100, 3)])
        with open(out_path("results", "eda", "near_dup_examples.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(dup_examples, fh, ensure_ascii=False, indent=1)

        for f in [f1, f2, f3, f4, f5]:
            if f:
                print(f"      {Path(f).name}", flush=True)
        print(f"      dataset_summary.csv rows={len(SUMMARY_ROWS)}", flush=True)
        print(f"[done] {time.time()-t0:.1f}s", flush=True)
        note(SCRIPT, "eda complete", summary_rows=len(SUMMARY_ROWS),
             elapsed_sec=round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())