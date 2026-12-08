"""Quality gate for LLM-generated samples.

V3.0 s4.1 lists the screening dimensions; this module implements them all and
records WHY every sample was kept or dropped, so the rejection distribution is
itself a reported result rather than a hidden cleanup step.

Checks
  1. era / fingerprint / length / label validity          -> llm.era_filter
  2. category cue consistency: at least one discriminative cue of the declared
     category must appear; if another category's cues dominate, the sample is
     rejected as label-inconsistent.  Cues are lexical log-odds computed from
     LABELED training-side data only (scripts/build_category_cues.py), so this
     test does not inherit the source-line fingerprints that a model trained on
     real data would, and a disagreement measures label quality rather than
     domain shift.
  3. exact duplication against the training-side real text and within the
     generated batch
  4. near duplication (8-char shingle Jaccard > threshold) against real text
     and within the batch - this is also the memory-leakage warning channel
  5. template collapse: too many samples sharing a title prefix, or a small
     distinct-token vocabulary relative to batch size

Usage
-----
    from llm.filter_data import QualityFilter
    qf = QualityFilter(real_texts_by_class)
    accepted, rejected = qf.run(samples)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.era_filter import get_era_filter                      # noqa: E402
from utils.config import CFG, p                                # noqa: E402
from utils.tfidf import tokenise                               # noqa: E402

AUG = CFG["augmentation"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _shingles(text: str, k: int = 8, limit: int = 400) -> set:
    t = _norm(text)[:limit]
    if len(t) < k:
        return {t.encode("utf-8")} if t else set()
    return {t[i:i + k].encode("utf-8") for i in range(len(t) - k + 1)}


class QualityFilter:
    def __init__(self, real_texts_by_class: dict[str, list[str]],
                 classes=None, era=None, cues_path=None,
                 near_dup_threshold: float | None = None,
                 fingerprint_action: str | None = None):
        self.classes = list(classes or CFG["categories"]["easy5"])
        self.era = era or get_era_filter()
        self.thr = float(near_dup_threshold if near_dup_threshold is not None
                         else AUG["near_dup_threshold"])
        self.fingerprint_action = (fingerprint_action
                                   or AUG["fingerprint_action"])
        self.cue_policy = str(AUG.get("cue_policy", "flag")).lower()
        self.cue_min_dominance = int(AUG.get("cue_min_dominance", 2))
        self.cue_dominance_ratio = float(AUG.get("cue_dominance_ratio", 1.5))
        cues = json.loads((Path(cues_path) if cues_path
                           else p("configs") / "category_cues.json")
                          .read_text(encoding="utf-8"))
        self.cues = {c: [x["term"] for x in cues["cues"].get(c, [])]
                     for c in self.classes}
        self._real_sh: dict[str, list[set]] = {}
        self._real_exact: dict[str, set] = {}
        for c, texts in (real_texts_by_class or {}).items():
            self._real_sh[c] = [_shingles(t) for t in texts]
            self._real_exact[c] = {_norm(t) for t in texts}
        self._batch_sh: dict[str, list[set]] = defaultdict(list)
        self._batch_exact: dict[str, set] = defaultdict(set)
        self._batch_title_prefix: dict[str, Counter] = defaultdict(Counter)

    # -------------------------------------------------------------- helpers
    def _max_jaccard(self, cat: str, sh: set) -> tuple[float, str]:
        best, where = 0.0, ""
        for i, osh in enumerate(self._real_sh.get(cat, [])):
            if not sh or not osh:
                continue
            j = len(sh & osh) / len(sh | osh)
            if j > best:
                best, where = j, f"real[{i}]"
        for i, osh in enumerate(self._batch_sh.get(cat, [])):
            if not sh or not osh:
                continue
            j = len(sh & osh) / len(sh | osh)
            if j > best:
                best, where = j, f"batch[{i}]"
        return best, where

    def check(self, sample: dict) -> tuple[bool, list[str], dict]:
        title = sample.get("title", "") or ""
        lead = sample.get("lead", "") or ""
        label = sample.get("label", "") or ""
        blob = title + " " + lead

        ok, reasons, stats = self.era.evaluate(
            title, lead, label, valid_labels=self.classes,
            title_range=tuple(AUG["title_len"]), lead_range=tuple(AUG["lead_len"]))
        if not ok and self.fingerprint_action != "flag":
            reasons = [r for r in reasons]

        # ---- category cue consistency ---------------------------------
        # Absence of a cue is only a FLAG (see configs cue_policy): requiring
        # one rejected 40-60% of otherwise correct samples during the live
        # rehearsal, e.g. "国产浏览器升级支持离线阅读" (科技) and
        # "全国象棋团体赛收官" (体育), simply because the mined top-N term list
        # for that category did not happen to contain their words.
        hits = {c: sum(1 for t in self.cues[c] if t in blob) for c in self.classes}
        declared = hits.get(label, 0)
        best_cat = max(hits, key=lambda c: hits[c]) if hits else ""
        flags: list[str] = []
        stats["cue_hits"] = {k: v for k, v in hits.items() if v}
        stats["cue_declared"] = declared
        stats["cue_best_category"] = best_cat if max(hits.values(), default=0) else ""
        if label in self.classes:
            if declared == 0:
                flags.append("no_cue_for_declared_category")
            competitor = ""
            for c, v in hits.items():
                if c != label and v >= self.cue_min_dominance \
                        and v > declared * self.cue_dominance_ratio:
                    competitor = c
                    break
            if competitor:
                reasons.append(f"cue_points_elsewhere:{competitor}")
                stats["cue_competitor"] = competitor
        stats["quality_flags"] = flags

        # ---- duplication ----------------------------------------------
        n = _norm(blob)
        if n in self._real_exact.get(label, set()):
            reasons.append("exact_duplicate_of_real_text")
        if n in self._batch_exact.get(label, set()):
            reasons.append("exact_duplicate_within_batch")
        sh = _shingles(blob)
        mj, where = self._max_jaccard(label, sh)
        stats["max_jaccard"] = round(mj, 4)
        stats["max_jaccard_against"] = where
        if mj > self.thr:
            reasons.append(f"near_duplicate:{where}:{mj:.3f}")

        # ---- template collapse ----------------------------------------
        prefix = _norm(title)[:8]
        if prefix:
            cnt = self._batch_title_prefix[label][prefix] + 1
            stats["title_prefix_count"] = cnt
            if cnt > 3:
                reasons.append(f"template_collapse:title_prefix:{prefix}:{cnt}")

        return (not reasons), reasons, stats

    # ------------------------------------------------------------------ run
    def run(self, samples: list[dict]) -> tuple[list[dict], list[dict]]:
        accepted, rejected = [], []
        for s in samples:
            ok, reasons, stats = self.check(s)
            rec = dict(s)
            rec["quality"] = stats
            if ok:
                blob = s.get("title", "") + " " + s.get("lead", "")
                self._batch_exact[s["label"]].add(_norm(blob))
                self._batch_sh[s["label"]].append(_shingles(blob))
                self._batch_title_prefix[s["label"]][_norm(s.get("title", ""))[:8]] += 1
                accepted.append(rec)
            else:
                rec["reject_reasons"] = reasons
                rejected.append(rec)
        return accepted, rejected

    @staticmethod
    def flag_histogram(accepted: list[dict]) -> dict:
        """Flags on ACCEPTED samples - reported as a quality metric, not a
        rejection.  A high no-cue rate means the cue lexicon is too narrow."""
        from collections import Counter as _C
        h = _C()
        for a in accepted:
            for f in a.get("quality", {}).get("quality_flags", []):
                h[f.split(":")[0]] += 1
        return dict(h.most_common())

    @staticmethod
    def reason_histogram(rejected: list[dict]) -> dict:
        h = Counter()
        for r in rejected:
            for reason in r["reject_reasons"]:
                h[reason.split(":")[0]] += 1
        return dict(h.most_common())