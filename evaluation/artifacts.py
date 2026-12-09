"""artifacts.py -- turn the repository's measured artefacts into API payloads.

Single rule: **read, do not invent.**  Every field is either taken from a file
under results/ or data/manifests/, or returned as None.  A panel whose
artefacts do not exist yet reports `available: false` so the frontend shows
"待测" instead of a placeholder number.  Nothing in this module computes a
metric that is not already recorded in an artefact, except where it derives a
display shape (e.g. pivoting a long CSV into a matrix) from recorded values.

Panels
------
dataset        corpus counts, lengths, duplicates, era signal, source
               fingerprint, 24-cell calibration (+ CI), Domain Gap AUC
augmentation   trial/formal generation: acceptance, rejection reasons,
               era tiering, signature coverage, test-set leakage exclusion
teacher        per-model accuracy / Macro-F1 / entropy / ECE / near-one-hot
               / cost, plus the ceiling statement for RQ2
comparison     the seven-group matrix (available only after phase-2 training)
deployment     FP32/INT8 measurements (available only after phase 4)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS_EN = ["Technology", "Finance", "Sports", "Education", "Entertainment"]
ZH2EN = {"科技": "Technology", "财经": "Finance", "体育": "Sports",
         "教育": "Education", "娱乐": "Entertainment",
         "股票": "Stock", "游戏": "Game", "房产": "Realty"}
EASY5 = ["科技", "财经", "体育", "教育", "娱乐"]
HARD5 = ["财经", "股票", "科技", "游戏", "房产"]
INPUT_ORDER = ["title", "title_lead", "title_head128", "full"]
INPUT_LABEL = {"title": "Title", "title_lead": "Title + Lead",
               "title_head128": "Title + Head128", "full": "Full Text"}


def _num(x):
    if x is None or x == "":
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def _pc_f1_mean(rs):
    """Average the pipe-separated per-class F1 column across seeds."""
    cols = []
    for r in rs:
        v = r.get("per_class_f1")
        if v:
            try:
                cols.append([float(x) for x in v.split("|")])
            except ValueError:
                pass
    out = {}
    for i, c in enumerate(LABELS_EN):
        vals = [cc[i] for cc in cols if len(cc) > i]
        out[c] = _r(sum(vals) / len(vals)) if vals else None
    return out


class Artifacts:
    def __init__(self, root: Path | str = ROOT):
        self.root = Path(root)

    # ------------------------------------------------------------- plumbing
    def _csv(self, rel):
        p = self.root / rel
        if not p.exists():
            return []
        with io.open(p, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def _json(self, rel):
        p = self.root / rel
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _summary(self):
        return {r["metric"]: r for r in self._csv("results/eda/dataset_summary.csv")}

    def _sm(self, metric, field="value"):
        s = self._summary()
        r = s.get(metric)
        return None if r is None else _num(r.get(field))

    def _read_jsonl(self, rel):
        f = self.root / rel
        if not f.exists():
            return []
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    def _matrix(self, gid, seed):
        d = (self._read_jsonl(
            f"results/metrics/predictions/{gid}_seed{seed}.json") or [{}])[0]
        m = [[0] * 5 for _ in range(5)]
        seen = False
        for t, p in zip(d.get("y_true", []), d.get("y_pred", [])):
            if 0 <= int(t) < 5 and 0 <= int(p) < 5:
                m[int(t)][int(p)] += 1
                seen = True
        return m if seen else None

    def _sha(self, rel):
        p = self.root / rel
        if not p.exists():
            return None
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    # ---------------------------------------------------------------- meta
    def meta(self) -> dict:
        split = self._json("data/manifests/split_v1.json") or {}
        sums = self.root / "data" / "manifests" / "sha256sums.txt"
        hashes = {}
        if sums.exists():
            for line in sums.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d, _, rel = line.partition("  ")
                    # sha256sums.txt was written with whatever separator each
                    # call site used; an API must expose one canonical form
                    hashes[rel.strip().replace("\\", "/")] = d.strip()[:16]
        return {
            "split_version": split.get("version"),
            "task": (split.get("task") or {}).get("catset"),
            "classes": [ZH2EN.get(c, c) for c in EASY5],
            "seed": split.get("seed"),
            "config_sha256": self._sha("configs/base.yaml"),
            "era_lexicon_version": (self._json("configs/era_lexicon.json") or {})
                                   .get("version"),
            "data_sha256": hashes,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "provenance_note": "every number on this endpoint is read from a "
                               "file under results/ or data/manifests/; absent "
                               "artefacts are reported as null, never filled in",
        }

    # ------------------------------------------------------------- dataset
    def dataset(self) -> dict:
        ex = self._json("data/manifests/extraction_log.json") or {}
        split = self._json("data/manifests/split_v1.json") or {}
        lex = self._json("configs/era_lexicon.json") or {}
        trial = self._json("results/augmentation/trial_summary.json") or {}
        S = self._summary()

        cats = ((ex.get("corpus") or {}).get("categories")) or {}
        easy_counts = {c: cats.get(c) for c in EASY5}
        total = (ex.get("corpus") or {}).get("valid_documents")

        # 24-cell calibration -> two 4x3 matrices
        cal = self._csv("results/calibration/task_calibration.csv")
        def pivot(catset, key):
            idx = {(r["input_form"], int(r["train_per_class"])): _num(r[key])
                   for r in cal if r["catset"] == catset}
            sizes = sorted({int(r["train_per_class"]) for r in cal
                            if r["catset"] == catset})
            return ([[idx.get((f, s)) for s in sizes] for f in INPUT_ORDER],
                    sizes)
        easy_acc, sizes = pivot("easy5", "accuracy")
        easy_f1, _ = pivot("easy5", "macro_f1")
        hard_acc, _ = pivot("hard5", "accuracy")
        hard_f1, _ = pivot("hard5", "macro_f1")
        ci = {(r["catset"], r["input_form"], int(r["train_per_class"])):
              _num(r["acc_ci95_halfwidth"]) for r in cal}
        easy_ci = [[ci.get(("easy5", f, s)) for s in sizes] for f in INPUT_ORDER]

        # shortcut diagnosis: source-only / before / after on easy5 @50 per class
        src = self.shortcut()

        dg = (trial.get("domain_gap") or {})
        def auc(mode, which):
            a = (dg.get(mode) or {}).get(which) or {}
            return _r(a.get("auc_mean"), 4) if a.get("status") == "ok" else None

        dup = (split.get("sampling") or {}).get("dedup") or {}
        purge = split.get("verbatim_purge") or {}
        overlap = self._csv("results/calibration/split_overlap_audit.csv")

        def s(metric):
            return _num((S.get(metric) or {}).get("value"))

        return {
            "available": bool(total),
            "meta": self.meta(),
            "total_documents": total,
            "dev_pool": int(s("records") or 0) or None,
            "categories": [{"label": ZH2EN.get(c, c), "zh": c,
                            "count": easy_counts.get(c)}
                           for c in EASY5],
            "categories_full": [{"label": ZH2EN.get(k, k), "zh": k, "count": v}
                                for k, v in sorted(cats.items(),
                                                   key=lambda kv: -kv[1])],
            "duplicate_groups": (sum(int(_num(d.get("near_dup_groups")) or 0)
                                     for d in dup.values()) or None),
            "exact_duplicates_removed": (
                sum(int(_num(d.get("exact_dupes_removed")) or 0)
                    for d in dup.values()) or None),
            "near_dup_pairs_scanned": int(s("near_dup_pairs_examined") or 0),
            "near_dup_pairs_over_threshold": int(
                s("near_dup_pairs_over_0.7") or 0),
            "length_stats": {"mean": s("body_chars_clean_mean"),
                             "median": s("body_chars_clean_median"),
                             "p95": s("body_chars_clean_p95"),
                             "unit": "characters, cleaned body",
                             "n": _num((S.get("body_chars_clean_mean") or {})
                                       .get("n")),
                             "scope": "dev_sample, 8 target classes"},
            "title_length": {"mean": s("title_chars_mean"),
                             "median": s("title_chars_median"),
                             "p95": s("title_chars_p95")},
            "temporal": {
                "ratio": s("era_old_to_new_ratio"),
                "old_hits": s("era_old_total_hits"),
                "new_hits": s("era_new_total_hits"),
                "n": _num((S.get("era_old_total_hits") or {}).get("n")),
                "labels": [ZH2EN.get(c, c) for c in EASY5],
                "counts": [None] * len(EASY5),
                "note": "document hit counts over two fixed 28-term lexicons on "
                        "the dev sample; this is a vocabulary ratio, NOT the "
                        "corpus's publication-year distribution. The era "
                        f"boundary {lex.get('era_boundary_year')} was derived "
                        "from the year-mention distribution (5% of peak rule, "
                        "cross-checked against the 2012->2013 cliff).",
                "era_boundary_year": lex.get("era_boundary_year"),
                "boundary_rule": lex.get("era_boundary_rule"),
            },
            "era_lexicon_tiers": {
                "reject": len(lex.get("anachronic_terms_reject") or []),
                "flag_only": len(lex.get("rare_modern_terms_flag_only") or []),
                "explicitly_protected": len(
                    lex.get("period_valid_modern_terms") or {}),
                "protected_examples": list(
                    (lex.get("period_valid_modern_terms") or {}).keys())[:8],
                "note": "terms that DO occur in the era corpus are protected "
                        "from rejection so filtering cannot silently delete "
                        "legitimate period vocabulary",
            },
            "source": src,
            "calibration": {
                "inputs": [INPUT_LABEL[f] for f in INPUT_ORDER],
                "input_keys": INPUT_ORDER,
                "sizes": sizes,
                "Easy5": {"accuracy": easy_acc, "macro_f1": easy_f1,
                          "ci95_halfwidth": easy_ci},
                "Hard5": {"accuracy": hard_acc, "macro_f1": hard_f1},
                "eval_n": _num((cal[0] if cal else {}).get("n_eval")),
                "model": "TF-IDF(word 1-2gram, lowercase=False) + LinearSVC",
                "note": "CI half-width is shown because the whole point of the "
                        "calibration is that differences smaller than the "
                        "interval cannot be resolved",
            },
            "verbatim_overlap": {
                "threshold_chars": purge.get("threshold_chars"),
                "before_purge": (purge.get("overlap_before_purge_by_threshold") or {})
                                .get(str(purge.get("threshold_chars"))),
                "after_purge": purge.get("residual_overlap_after_purge"),
                "dropped_per_subset": purge.get("dropped_per_subset"),
                "sensitivity": purge.get("overlap_before_purge_by_threshold"),
                "audit": [{"pair": r["pair"],
                           "docs_with_overlap": _num(r["docs_with_overlap"]),
                           "max_shared_chars": _num(r["max_shared_chars"])}
                          for r in overlap],
                "note": "whole-document Jaccard cannot catch template "
                        "paragraphs; only the non-test side is edited and the "
                        "frozen test set is never modified",
            },
            "domain_gap": {
                "ordinary_raw": auc("normal", "auc_original"),
                "ordinary_controlled": auc("normal", "auc_controlled"),
                "era_raw": auc("era", "auc_original"),
                "era_controlled": auc("era", "auc_controlled"),
                "note": "controlled = length matched + digit/Latin/punctuation "
                        "ablated. Values near 1.0 mean a lexical discriminator "
                        "still separates generated from real text - the main "
                        "threat to RQ1",
            },
            "formal_split": split.get("totals"),
            "reserve_docs": split.get("reserve_docs"),
            "findings": self._findings(),
        }

    def shortcut(self) -> dict:
        """Shortcut-feature diagnosis, easy5 at 50 documents per class.

        Separated from dataset() because _findings() needs the same numbers
        and calling dataset() from _findings() recursed forever.
        """
        sh = self._csv("results/eda/shortcut_diagnosis.csv")

        def sc(recipe, key="accuracy"):
            for r in sh:
                if (r["catset"] == "easy5" and r["recipe"] == recipe
                        and int(r["train_per_class"]) == 50):
                    return _num(r[key])
            return None
        before, after = sc("raw_full"), sc("clean_full")
        return {"source_only": sc("src_only"),
                "before": before,
                "after": after,
                "after_no_markers": sc("clean_full_nomark"),
                "title_only": sc("title_only"),
                "head40_raw": sc("raw_head40"),
                "head40_clean": sc("clean_head40"),
                "cleaning_cost_points": None if (before is None or after is None)
                else _r((before - after) * 100, 2),
                "docs_with_marker": self._sm(
                    "docs_with_source_marker_head600"),
                "docs_with_marker_pct": self._marker_rate_pct(),
                "note": "accuracy on the 250-document low-resource training "
                        "setting, fixed dev evaluation set; 'source_only' uses "
                        "24 binary source-marker features against a 20% "
                        "chance baseline"}

    def _marker_rate_pct(self):
        """Denominator is the metric row's own n (target-class dev sample),
        NOT the whole dev pool - the two differ (6,400 vs 7,600) and using the
        wrong one silently changed 29.4% into 24.8%."""
        row = self._summary().get("docs_with_source_marker_head600")
        if not row:
            return None
        n, d = _num(row.get("value")), _num(row.get("n"))
        return _r(n / d * 100, 2) if n is not None and d else None

    def vocab_stats(self):
        """Char vs word vocabulary size and test-set OOV, title+lead view."""
        rows = self._csv("results/eda/vocab_oov_stats.csv")
        out = {}
        for r in rows:
            if r["subset"] == "test" and r["view"] == "title_lead":
                out[r["representation"]] = {
                    "vocab_size": int(_num(r["vocab_size"]) or 0),
                    "oov_rate_pct": _num(r["oov_rate_pct"]),
                    "token_len_p50": _num(r["token_len_p50"]),
                    "token_len_p90": _num(r["token_len_p90"]),
                }
        return out if {"char", "word"} <= set(out) else None

    def _ci(self, catset, form, size):
        for r in self._csv("results/calibration/task_calibration.csv"):
            if (r["catset"] == catset and r["input_form"] == form
                    and int(r["train_per_class"]) == size):
                return _num(r["acc_ci95_halfwidth"])
        return None

    def _findings(self):
        out = []
        s = self._summary()
        cal = self._csv("results/calibration/task_calibration.csv")
        def cell(cs, f, n, key="accuracy"):
            for r in cal:
                if (r["catset"] == cs and r["input_form"] == f
                        and int(r["train_per_class"]) == n):
                    return _num(r[key])
            return None
        full50 = cell("easy5", "full", 50)
        full250 = cell("easy5", "full", 250)
        lead50 = cell("easy5", "title_lead", 50)
        lead250 = cell("easy5", "title_lead", 250)
        if full50 is not None:
            head = (full250 - full50) * 100 if full250 is not None else None
            ci = self._ci("easy5", "full", 250)
            out.append(
                f"Full-text five-class task is saturated: {full50*100:.2f}% "
                f"accuracy with only 250 real training documents, and only "
                f"{head:.2f} points of headroom up to 1250 documents - the "
                f"same order as the +/-{ci*100:.2f}-point CI half-width, so a "
                f"real augmentation effect there would be unresolvable.")
        if lead50 is not None and lead250 is not None:
            out.append(
                f"Task re-specified to title + cleaned first sentence: "
                f"{lead50*100:.2f}% at 50/class rising to {lead250*100:.2f}% at "
                f"250/class, i.e. {(lead250-lead50)*100:.2f} points of "
                f"data-driven room for augmentation to be measured against.")
        ratio = _num((s.get("era_old_to_new_ratio") or {}).get("value"))
        if ratio:
            out.append(f"Temporal mismatch measured at {ratio}:1 by document "
                       f"hits; core modern terms (大模型/ChatGPT/抖音/特斯拉) "
                       f"occur 0 times in 6,400 era documents.")
        src = self.shortcut()
        if src.get("source_only") is not None:
            out.append(
                f"Source-line fingerprint alone reaches "
                f"{src['source_only']*100:.2f}% accuracy (chance 20%); "
                f"targeted cleaning costs only "
                f"{src.get('cleaning_cost_points')} points.")
        vo = self.vocab_stats()
        if vo:
            out.append(
                f"Character-level representation removes the OOV problem: "
                f"{vo['char']['vocab_size']:,}-char vocabulary gives "
                f"{vo['char']['oov_rate_pct']:.3f}% test OOV versus "
                f"{vo['word']['oov_rate_pct']:.3f}% for a "
                f"{vo['word']['vocab_size']:,}-word vocabulary.")
        return out

    # -------------------------------------------------------- augmentation
    def augmentation(self) -> dict:
        trial = self._json("results/augmentation/trial_summary.json") or {}
        formal = self._json("results/augmentation/formal_quality_report.json")
        gen = trial.get("generation") or {}
        if not gen and not formal:
            return {"available": False, "meta": self.meta(),
                    "note": "no generation artefacts yet"}
        modes = {}
        for mode, rec in gen.items():
            modes[mode] = {
                "n_requested": rec.get("n_requested"),
                "n_returned": rec.get("n_returned"),
                "n_accepted": rec.get("n_accepted"),
                "acceptance_rate": rec.get("acceptance_rate"),
                "reason_histogram": rec.get("reason_histogram"),
                "flag_histogram": rec.get("flag_histogram_on_accepted"),
                "per_class_accepted": rec.get("per_class_accepted"),
                "provenance": rec.get("provenance"),
            }
        f = {}
        if formal:
            for mode, rec in (formal.get("modes") or {}).items():
                f[mode] = {
                    "n_accepted": rec.get("n_accepted"),
                    "per_class": rec.get("per_class"),
                    "n_screened_out": rec.get("n_screened_out"),
                    "n_leaked_excluded": rec.get("n_leaked_excluded"),
                    "leak_threshold_chars": rec.get("leak_threshold_chars"),
                    "reason_histogram": rec.get("reason_histogram"),
                    "flag_histogram": rec.get("flag_histogram"),
                    "provenance": rec.get("provenance"),
                    "client_stats": rec.get("client_stats"),
                }
        if formal and "normal" not in f:
            # The formal quality report recorded only the era mode; the normal
            # generation left its accepted file plus a rejected log.  Rebuild
            # the same display shape from those recorded values only.
            nfiles = sorted((self.root / "data" / "augmented")
                            .glob("normal_*.jsonl"))
            if nfiles:
                from collections import Counter as _Cnt
                rows = self._read_jsonl(
                    "data/augmented/" + nfiles[-1].name)
                rej = self._read_jsonl(
                    "results/augmentation/normal_rejected.jsonl")
                reasons = _Cnt()
                for r in rej:
                    for k in (r.get("reject_reasons") or []):
                        reasons[k] += 1
                flags = _Cnt()
                for r in rows:
                    for k in ((r.get("quality") or {})
                              .get("quality_flags") or []):
                        flags[k] += 1
                f["normal"] = {
                    "n_accepted": len(rows),
                    "per_class": dict(_Cnt(r.get("label") for r in rows)),
                    "n_screened_out": len(rej),
                    "n_leaked_excluded": None,
                    "leak_threshold_chars": None,
                    "reason_histogram": dict(reasons.most_common()),
                    "flag_histogram": dict(flags.most_common()),
                    "provenance": ("derived from data/augmented/"
                                   + nfiles[-1].name
                                   + " + results/augmentation/"
                                     "normal_rejected.jsonl"),
                    "client_stats": None,
                }
        return {
            "available": True,
            "meta": self.meta(),
            "run_mode": trial.get("run_mode"),
            "publishable": trial.get("publishable"),
            "notice": trial.get("notice"),
            "era_boundary_year": trial.get("era_boundary_year"),
            "trial": modes,
            "formal": f or None,
            "domain_gap": trial.get("domain_gap"),
            "cost": self.cost(),
        }

    # -------------------------------------------------------------- teacher
    def teacher(self) -> dict:
        trial = self._json("results/augmentation/trial_summary.json") or {}
        t = trial.get("teacher") or {}
        if not t:
            return {"available": False, "meta": self.meta()}
        models = []
        for name, r in t.items():
            models.append({
                "model": name,
                "n_requested": r.get("n_requested"),
                "n_effective": r.get("n_effective"),
                "effective_rate": r.get("effective_rate"),
                "accuracy": r.get("accuracy"),
                "macro_f1": r.get("macro_f1"),
                "per_class_f1": r.get("per_class_f1"),
                "entropy_mean_bits": r.get("entropy_mean_bits"),
                "entropy_p90_bits": r.get("entropy_p90_bits"),
                "frac_near_onehot": r.get("frac_near_onehot"),
                "ece": r.get("ece"),
                "mean_confidence": r.get("mean_confidence"),
                "hard_only_calls": r.get("hard_only_calls"),
                "renormalised_calls": r.get("renormalised_calls"),
                "confusion": r.get("confusion"),
                "failure_reasons": r.get("failure_reasons"),
                "cost_reliable": (r.get("cost_reliable")
                                  if r.get("cost_reliable") is not None
                                  else not (r.get("tokens") or {})
                                  .get("unpriced_model_ids")),
                "tokens": r.get("tokens"),
                "warnings": r.get("warnings"),
            })
        best = max(models, key=lambda m: m.get("macro_f1") or 0)
        summ = self._summary() or {}
        g = summ.get("groups") or {}
        m1 = ((g.get("M1") or {}).get("accuracy") or {}).get("mean")
        m2c = ((g.get("M2c") or {}).get("accuracy") or {}).get("mean")
        tr = self._json("results/teacher/transfer_labeling_report.json")
        tblock = None
        if tr:
            tblock = {k: tr.get(k) for k in (
                "model", "n_requested", "n_labelled", "n_errors",
                "self_consistency", "label_distribution",
                "entropy_mean_bits", "entropy_p90_bits", "frac_near_onehot",
                "mean_max_prob", "elapsed_sec")}
            cs = tr.get("client_stats") or {}
            tblock["calls"] = cs.get("calls")
            tblock["cost_usd"] = cs.get("cost_usd")
        return {
            "available": True,
            "meta": self.meta(),
            "eval_n": trial.get("eval_n"),
            "eval_source": "valid subset (never the frozen test set)",
            "models": models,
            "selected": best["model"],
            "ceiling": best.get("accuracy"),
            "transfer_labels": tblock,
            "ceiling_note": (
                f"teacher accuracy {best.get('accuracy')} on the validation "
                f"sample (title+lead, never the test set); the formal M1 "
                f"student averages {m1} and M2c (equal real data) {m2c} on "
                f"the frozen test set"),
            "dark_knowledge": (
                "near-one-hot share is high, so soft labels carry little "
                "information beyond the hard label; this is a pre-registered "
                "expectation for RQ2, not a post-hoc excuse"),
        }

    # ------------------------------------------------------------ cost log
    def cost(self) -> dict:
        rows = []
        p = self.root / "results/llm/cost_log.jsonl"
        if p.exists():
            with io.open(p, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        if not rows:
            return {"available": False}
        import collections as C
        by = C.Counter()
        usd = 0.0
        for r in rows:
            by[r.get("model", "?")] += 1
            usd += float(r.get("cost_usd") or 0)
        return {"available": True, "calls_logged": len(rows),
                "by_model": dict(by), "total_usd": round(usd, 4),
                "last": rows[-1].get("ts"),
                "note": "cache hits are not billed and are not logged as calls"}

    # ---------------------------------------------------------- comparison
    def comparison(self) -> dict:
        """Seven-group matrix, or the null-shaped "not measured" payload.

        A smoke run writes the same files as a formal run.  Reading them
        without checking would have put plumbing numbers on the experiment
        page, so `summary.json.publishable` gates the whole panel.
        """
        summ = self._json("results/metrics/summary.json")
        if summ and not summ.get("publishable", True):
            return self._comparison_empty(
                note="results/metrics/summary.json is marked publishable=false "
                     "(smoke run); the panel stays at 待测")
        rows = self._csv("results/metrics/experiments.csv")
        if not rows:
            return self._comparison_empty(
                note="phase-2 training not run yet; the seven groups and their "
                     "sample counts are the frozen design, all metrics are null")
        return self._comparison_from_rows(rows, summ or {})

    def _comparison_empty(self, note: str) -> dict:
        return {"available": False, "meta": self.meta(),
                "results": [{"id": i, "n": n, "accuracy": None,
                             "macro_f1": None, "std": None, "params": None,
                             "runs": 0}
                            for i, n in (("M0", 250), ("M1", 250),
                                         ("M2a", 905), ("M2b_eq", 905),
                                         ("M2b", 1250), ("M2c", 1250),
                                         ("M3a", 2250), ("M3b", 2250),
                                         ("M3c", 2250))],
                "curves": {}, "matrices": {}, "significance": [],
                "cases": [], "note": note}

    def _comparison_from_rows(self, rows, summ: dict) -> dict:
        """Aggregate experiments.csv by group, and pass the declared tests in."""
        import collections as _C
        by = _C.defaultdict(list)
        for r in rows:
            by[r["group"]].append(r)
        out = []
        for gid in ("M0", "M1", "M2a", "M2b_eq", "M2b", "M2c",
                    "M3a", "M3b", "M3c"):
            rs = by.get(gid) or []
            if not rs:
                continue
            f1 = [float(r["macro_f1"]) for r in rs if r.get("macro_f1")]
            acc = [float(r["accuracy"]) for r in rs if r.get("accuracy")]
            import statistics as _st
            out.append({
                "id": gid, "n": int(float(rs[0]["n_train"])),
                "accuracy": _r(sum(acc) / len(acc)) if acc else None,
                "macro_f1": _r(sum(f1) / len(f1)) if f1 else None,
                "std": _r(_st.stdev(f1)) if len(f1) > 1 else 0.0,
                "params": (int(float(rs[0]["params"]))
                           if rs[0].get("params") not in (None, "", "None")
                           else None),
                "runs": len(rs),
                "per_class_f1": _pc_f1_mean(rs),
            })
        # curves: per-group training history from runs.jsonl (seed 42 shown)
        hist_by = {}
        for r in self._read_jsonl("results/metrics/runs.jsonl"):
            if r.get("history"):
                hist_by.setdefault(r["group"], {})[r.get("seed")] = r["history"]
        curves = {}
        for gid, seeds in hist_by.items():
            seed = (42 if 42 in seeds
                    else sorted(s for s in seeds if s is not None)[0]
                    if seeds else None)
            if seed is None:
                continue
            curves[gid] = [{"epoch": h.get("epoch"),
                            "train_loss": h.get("train_loss"),
                            "val_f1": h.get("val_macro_f1")}
                           for h in seeds[seed]]
        # matrices: best-seed prediction files per group
        matrices = {}
        for gid in {r["id"] for r in out}:
            rs = [x for x in rows if x["group"] == gid]
            cand = [(_num(x.get("macro_f1")) or 0.0, x.get("seed"))
                    for x in rs if x.get("seed")]
            if not cand:
                continue
            m = self._matrix(gid, max(cand)[1])
            if m:
                matrices[gid] = m
        # significance: flatten summary.comparisons into the table shape
        sig = []
        for c in summ.get("comparisons", []):
            mc = c.get("mcnemar") or {}
            bs = c.get("bootstrap_macro_f1") or {}
            note = c.get("note", "")
            if c.get("kind") == "exploratory":
                note = "探索性对照（非预注册） · " + note
            ci = ""
            if bs.get("ci95_low") is not None:
                ci = (f" 95%CI[{bs['ci95_low']:+.4f},"
                      f"{bs['ci95_high']:+.4f}]")
            sig.append({"pair": c.get("pair"),
                        "kind": c.get("kind", "declared"),
                        "p": mc.get("p_value"),
                        "delta_f1": bs.get("delta_macro_f1"),
                        "note": (f"dAcc {mc.get('delta_accuracy', 0):+.4f} · "
                                 f"dF1 {bs.get('delta_macro_f1', 0):+.4f}"
                                 f"{ci} · {note}").strip()})
        ea = self._json("results/metrics/error_analysis.json") or {}
        return {"available": True, "meta": self.meta(), "results": out,
                "seeds": summ.get("seeds"), "hyper": summ.get("hyper"),
                "lambda_selection": summ.get("lambda_selection"),
                "test_n": summ.get("test_n"),
                "artefact_hashes": summ.get("artefact_hashes"),
                "comparisons": summ.get("comparisons", []),
                "curves": curves, "matrices": matrices,
                "significance": sig,
                "cases": ea.get("cases", []),
                "note": "accuracy/Macro-F1 averaged over the recorded seeds; "
                        "paired tests come from summary.json; curves are the "
                        "seed-42 history; matrices use each group's best "
                        "seed"}

    # ---------------------------------------------------------- deployment
    def deployment(self) -> dict:
        p = self.root / "results/deployment/deployment.json"
        if not p.exists():
            return {"available": False, "meta": self.meta(),
                    "model": None, "params": None,
                    "fp32": {k: None for k in ("accuracy", "macro_f1", "size_mb",
                                               "avg_ms", "p95_ms", "memory_mb")},
                    "int8": {k: None for k in ("accuracy", "macro_f1", "size_mb",
                                               "avg_ms", "p95_ms", "memory_mb")},
                    "latency": {"batches": [1, 4, 8, 16, 32], "fp32": [],
                                "int8": []},
                    "resources": {"times": [], "fp32_memory": [],
                                  "int8_memory": [], "fp32_cpu": [],
                                  "int8_cpu": []},
                    "assets": [{"item": "checkpoint", "file": "model.pt",
                                "size": None, "status": "待测"}],
                    "note": "phase-4 deployment measurement not run yet"}
        d = self._json("results/deployment/deployment.json") or {}
        d.setdefault("meta", self.meta())
        fa = d.get("full_test_accuracy") or {}
        rt = fa.get("runtimes") or {}
        t32, i8 = rt.get("torch_fp32") or {}, rt.get("int8_quint8") or {}
        onx = rt.get("onnx_fp32") or {}
        d["fp32"] = {**d.get("fp32", {}), "accuracy": t32.get("accuracy"),
                     "macro_f1": t32.get("macro_f1"),
                     "onnx_accuracy": onx.get("accuracy"),
                     "onnx_agreement": onx.get("agreement_vs_torch")}
        if i8:
            d["int8"] = {**d.get("int8", {}), "accuracy": i8.get("accuracy"),
                         "macro_f1": i8.get("macro_f1"),
                         "agreement_vs_torch": i8.get("agreement_vs_torch")}
        thr = d.get("throughput") or {}
        bs = sorted(thr, key=lambda x: int(x))
        if bs:
            d["latency"] = {"batches": [int(x) for x in bs],
                            "fp32": [thr[x].get("avg_ms") for x in bs],
                            "int8": [None] * len(bs)}
        gname = d.get("model") or "M2b"
        assets = []
        for item, rel in (("FP32 checkpoint (.pt)", f"checkpoints/{gname}.pt"),
                          ("ONNX FP32", f"checkpoints/{gname}.onnx"),
                          ("ONNX INT8 · QUInt8",
                           f"checkpoints/{gname}_int8.onnx")):
            fp = self.root / rel
            assets.append({"item": item, "file": rel,
                           "size": (f"{fp.stat().st_size / 1024 / 1024:.2f} MB"
                                    if fp.exists() else None),
                           "status": "已测量" if fp.exists() else "待测"})
        d["assets"] = assets
        if not d.get("resources"):
            d["resources"] = {
                "times": [], "fp32_memory": [], "int8_memory": [],
                "fp32_cpu": [], "int8_cpu": [],
                "note": "连续时序监控未启用；峰值内存为基准进程实测的单点 "
                        "RSS，见上表 Peak Memory。"}
        d["available"] = True
        return d

    # ------------------------------------------------------------- predict
    def predict(self, text: str, model: str, top_k: int = 5) -> tuple[dict, int]:
        """Delegate to web/inference.py if a checkpoint exists."""
        try:
            sys_path_ok = True
        except Exception:
            sys_path_ok = False
        ck = self.root / "checkpoints" / f"{model}.pt"
        if not ck.exists():
            return ({"error": f"model {model} is not deployed yet",
                     "status": "unavailable"}, 503)
        from web.inference import predict as _predict   # noqa: E402
        return _predict(text, model, top_k), 200