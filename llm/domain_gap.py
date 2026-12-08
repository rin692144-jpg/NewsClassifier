"""Domain Gap between real era text and LLM-generated text.

Two AUCs are reported on purpose.

  auc_original   : TF-IDF(word 1-2gram) + Logistic Regression, 5-fold
                   stratified CV, discriminating real from generated text.
                   This number is INFLATED by surface artefacts that have
                   nothing to do with semantics: generated text has no byline,
                   no source line, fewer digits, more regular punctuation.

  auc_controlled : the same classifier after (a) length matching - sampling
                   generated documents into the same character-length buckets
                   as the real ones, and (b) format ablation - removing digits,
                   Latin letters and punctuation from BOTH sides.  What is left
                   is closer to a genuine lexical/semantic distribution gap.

Both are reported with a cross-validation standard deviation, and the small-n
caveat is attached: with 50-100 trial samples per class the AUC interval is
wide, so this is a warning signal, not a distributional proof (V3.0 s4.1).

Also reported: vocabulary overlap (token Jaccard) and the coverage of the
corpus's own era signature terms by the generated text.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.tfidf import make_vectorizer, tokenise               # noqa: E402

_DIGITS = re.compile(r"[0-9０-９]+")
_LATIN = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]+")
_PUNCT = re.compile(r"[，。、；：！？,.;:!?\"'“”‘’（）()《》<>【】\[\]{}\-—_/\\|~～*#%&+=@$^`\s０-９]+")


def _ablate(text: str, digits=True, latin=True, punct=True) -> str:
    t = text
    if punct:
        t = _PUNCT.sub(" ", t)
    if digits:
        t = _DIGITS.sub(" ", t)
    if latin:
        t = _LATIN.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def _length_bucket(texts, edges):
    b = [[] for _ in range(len(edges) - 1)]
    for t in texts:
        L = len(t)
        for i in range(len(edges) - 1):
            if edges[i] <= L < edges[i + 1]:
                b[i].append(t)
                break
        else:
            b[-1].append(t)
    return b


def match_lengths(real: list[str], gen: list[str], edges=(0, 60, 100, 140, 200,
                                                        300, 10 ** 9)):
    """Down-sample both sides to a common per-bucket count."""
    rb, gb = _length_bucket(real, edges), _length_bucket(gen, edges)
    keep_r, keep_g = [], []
    per_bucket = []
    for i in range(len(edges) - 1):
        k = min(len(rb[i]), len(gb[i]))
        if k:
            per_bucket.append((f"{edges[i]}-{edges[i+1] if edges[i+1] < 10**8 else 'inf'}",
                               len(rb[i]), len(gb[i]), k))
            keep_r += rb[i][:k]
            keep_g += gb[i][:k]
    return keep_r, keep_g, per_bucket


MIN_SAMPLES_PER_CLASS = 12


def _cv_auc(texts, labels, seed=42, folds=5):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    if counts.min() < MIN_SAMPLES_PER_CLASS:
        # refuse to print a meaningless number: an AUC estimated on a handful
        # of documents has an interval wider than its own scale
        return {"auc_mean": None, "auc_std": None, "folds": 0,
                "n": int(len(labels)), "real_n": int(counts[0]),
                "gen_n": int(counts[1]),
                "status": "insufficient_data",
                "requires": MIN_SAMPLES_PER_CLASS}
    X = make_vectorizer(max_features=50000, ngram_min=1,
                        ngram_max=2).fit_transform(texts)
    n_splits = min(folds, int(np.min(np.bincount(labels))) or folds)
    n_splits = max(2, n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=seed)
    clf = make_pipeline(StandardScaler(with_mean=False),
                        LogisticRegression(max_iter=3000, C=1.0))
    scores = cross_val_score(clf, X, labels, scoring="roc_auc", cv=skf)
    return {"auc_mean": round(float(scores.mean()), 4),
            "auc_std": round(float(scores.std(ddof=1)), 4) if scores.size > 1 else 0.0,
            "folds": int(n_splits), "n": int(len(labels)),
            "real_n": int(counts[0]), "gen_n": int(counts[1]),
            "status": "ok"}


def auc_real_vs_generated(real_texts, gen_texts, seed=42):
    """real_texts and gen_texts MUST be the same input form.

    The generated samples are title + lead, so the real side has to be
    title + lead as well.  Feeding real full documents against generated short
    text makes the classifier a length/section detector and the AUC measures
    nothing about the era (this was caught by the mock dry run).
    """
    real_t = [tokenise(t) for t in real_texts]
    gen_t = [tokenise(t) for t in gen_texts]
    raw = _cv_auc(real_t + gen_t,
                  np.array([0] * len(real_t) + [1] * len(gen_t)), seed)

    # length-matched, no format ablation yet
    r_keep, g_keep, buckets = match_lengths(real_texts, gen_texts)
    r_m = [_ablate(t, digits=False, latin=False, punct=False)
           for t in r_keep]
    g_m = [_ablate(t, digits=False, latin=False, punct=False)
           for t in g_keep]
    r_m, g_m = [tokenise(t) for t in r_m], [tokenise(t) for t in g_m]
    matched = _cv_auc(r_m + g_m, np.array([0] * len(r_m) + [1] * len(g_m)), seed)
    if matched.get("status") != "ok":
        print(f"      [note] length-matched AUC skipped: only "
              f"{matched['real_n']} real / {matched['gen_n']} generated samples "
              f"survive bucketing (need >= {MIN_SAMPLES_PER_CLASS})", flush=True)

    abl = {}
    if matched.get("status") != "ok":
        return {"auc_original": raw,
                "auc_length_matched": matched,
                "auc_controlled": {**matched, "auc_mean": None},
                "ablations": {}, "length_buckets": buckets,
                "n_matched_real": len(r_m), "n_matched_gen": len(g_m),
                "interpretation": "auc_original only; the controlled variants "
                                  "need more generated samples"}
    for name, kwargs in (("no_digits", {"digits": True, "latin": False,
                                        "punct": False}),
                         ("no_latin", {"digits": False, "latin": True,
                                       "punct": False}),
                         ("no_punct", {"digits": False, "latin": False,
                                       "punct": True}),
                         ("all_three", {"digits": True, "latin": True,
                                        "punct": True})):
        ra = [tokenise(_ablate(t, **kwargs)) for t in r_m]
        ga = [tokenise(_ablate(t, **kwargs)) for t in g_m]
        abl[name] = _cv_auc(ra + ga, np.array([0] * len(ra) + [1] * len(ga)),
                            seed)
    return {"auc_original": raw,
            "auc_length_matched": matched,
            "auc_controlled": abl["all_three"],
            "ablations": abl,
            "length_buckets": buckets,
            "n_matched_real": len(r_m), "n_matched_gen": len(g_m),
            "interpretation": "auc_original is inflated by surface artefacts "
                              "(no byline, fewer digits, regular punctuation); "
                              "read auc_controlled as the lexical/semantic gap. "
                              "AUC near 0.5 only means THIS classifier cannot "
                              "distinguish the two, not that the distributions "
                              "are equal."}


def vocab_overlap(real_texts, gen_texts, signature_terms=()):
    import jieba
    jieba.setLogLevel(60)
    R = set()
    for t in real_texts:
        R.update(w for w in jieba.cut(t) if len(w) >= 2)
    G = set()
    for t in gen_texts:
        G.update(w for w in jieba.cut(t) if len(w) >= 2)
    inter, union = len(R & G), len(R | G)
    sig_in_gen = [w for w in signature_terms if any(w in t for t in gen_texts)]
    return {"real_types": len(R), "gen_types": len(G),
            "jaccard": round(inter / union, 4) if union else 0.0,
            "gen_coverage_of_real": round(inter / len(R), 4) if R else 0.0,
            "gen_only_types": len(G - R),
            "era_signature_terms": len(signature_terms),
            "era_signature_present_in_gen": len(sig_in_gen),
            "era_signature_coverage": round(
                len(sig_in_gen) / max(len(signature_terms), 1), 4)}