"""Teacher model probing: capability, calibration, cost, and labelling.

Phase-1 use (V3.0 s8 indicator 3): evaluate candidate teachers on a fixed
subset of the VALIDATION split and report Accuracy / Macro-F1 / per-class
F1 / mean predictive entropy / effective-response rate / tokens / cost, so the
teacher is chosen on evidence and its ceiling is known before any distillation
is attempted.  If the teacher only reaches ~88% on this task, the maximum
achievable distillation gain is bounded by that number and the experiment must
be read accordingly.

Phase-2 use (NOT run in phase 1): label the independent transfer set once and
cache the result so that M3a (hard pseudo-labels) and M3b (soft labels) consume
the identical teacher output.

Probability handling, in strict order:
  1. structured probabilities returned by the prompt are validated
     (keys complete, values in [0, 1], sum within tolerance) and used as-is
  2. if the sum is off but the shape is right, they are renormalised and the
     event is counted (never silently)
  3. if the model gives only a label, a one-hot distribution is used and
     marked `hard_only=True`, which means "this is not a soft label"
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from llm.augment import render                                  # noqa: E402
from utils.config import CFG                                    # noqa: E402

T = CFG["teacher"]
CLASSIFICATION_PROMPT = (ROOT / "llm" / "prompts" / "classification.txt")
SUM_TOL = 0.02


def load_classification_prompt() -> tuple[str, str]:
    text = CLASSIFICATION_PROMPT.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


class Teacher:
    def __init__(self, client, classes: list[str]):
        self.client = client
        self.classes = list(classes)
        self.template, self.template_sha = load_classification_prompt()

    # ---------------------------------------------------------------- prompt
    def messages(self, title: str, lead: str) -> list[dict]:
        return [{"role": "user", "content": render(
            self.template,
            all_categories="、".join(self.classes),
            title=title or "", lead=lead or "")}]

    # ------------------------------------------------------------ validation
    def _clean_probs(self, data: dict) -> tuple[dict, list[str]]:
        notes: list[str] = []
        probs = data.get("probs")
        if not isinstance(probs, dict):
            return {c: (1.0 if c == data.get("label") else 0.0)
                    for c in self.classes}, ["hard_only"]
        missing = [c for c in self.classes if c not in probs]
        extra = [c for c in probs if c not in self.classes]
        if missing or extra:
            notes.append(f"shape_mismatch:missing={missing},extra={extra}")
        vals = {}
        bad = []
        for c in self.classes:
            try:
                v = float(probs.get(c, 0.0))
            except (TypeError, ValueError):
                bad.append(c)
                v = 0.0
            if not (0.0 <= v <= 1.0):
                bad.append(c)
                v = min(max(v, 0.0), 1.0)
            vals[c] = v
        if bad:
            notes.append(f"invalid_values:{bad}")
        s = sum(vals.values())
        if s <= 0:
            return {c: 1.0 / len(self.classes) for c in self.classes}, \
                notes + ["sum_zero_uniform"]
        if abs(s - 1.0) > SUM_TOL:
            notes.append(f"renormalised_from:{round(s, 3)}")
            vals = {k: v / s for k, v in vals.items()}
        return vals, notes

    # ------------------------------------------------------------- one call
    def classify(self, title: str, lead: str) -> dict:
        try:
            data, comp = self.client.chat_json(
                self.messages(title, lead),
                required_keys=["label"],
                temperature=float(T["temperature"]),
                max_tokens=int(T["max_tokens"]))
        except Exception as exc:                                # noqa: BLE001
            return {"ok": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
        probs, notes = self._clean_probs(data)
        argmax = max(probs, key=lambda c: probs[c])
        return {"ok": True, "label": data.get("label"), "argmax": argmax,
                "probs": probs, "notes": notes,
                "entropy_bits": round(-sum(
                    (p * math.log2(p) if p > 0 else 0.0)
                    for p in probs.values()), 4),
                "usage": comp.usage.as_dict(), "cost_usd": comp.cost_usd,
                "from_cache": comp.from_cache, "model": comp.model}

    # ------------------------------------------------------------- evaluation
    def evaluate(self, rows: list[dict], max_workers: int = 1) -> dict:
        import numpy as np
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        t0 = time.time()
        out = []
        if max_workers > 1:
            import concurrent.futures as cf
            with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
                out = list(pool.map(
                    lambda r: self.classify(r["title"], r["lead"]), rows))
        else:
            out = [self.classify(r["title"], r["lead"]) for r in rows]

        ok_rows = [(r, o) for r, o in zip(rows, out) if o.get("ok")]
        pairs = [(o["argmax"], r["category"]) for r, o in ok_rows]
        yhat = [p[0] for p in pairs]
        ytru = [p[1] for p in pairs]
        res = {
            "model": self.client.model,
            "prompt_sha256": self.template_sha[:16],
            "n_requested": len(rows),
            "n_effective": len(pairs),
            "effective_rate": round(len(pairs) / max(len(rows), 1), 4),
            "temperature": float(T["temperature"]),
            # failures are a result, not noise: without this a 1/3 effective
            # rate looks like a good accuracy number on a tiny sample
            "failure_reasons": {},
        }
        from collections import Counter as _C
        fails = _C()
        for o in out:
            if not o.get("ok"):
                fails[o.get("error", "unknown")[:120]] += 1
        res["failure_reasons"] = dict(fails.most_common(10))
        if pairs:
            res["accuracy"] = round(accuracy_score(ytru, yhat), 4)
            res["macro_f1"] = round(f1_score(ytru, yhat, average="macro"), 4)
            per = f1_score(ytru, yhat, average=None, labels=self.classes)
            res["per_class_f1"] = {c: round(float(v), 4)
                                   for c, v in zip(self.classes, per)}
            ent = np.array([o["entropy_bits"] for _, o in ok_rows])
            thr = float(T["entropy_warn_bits"])
            res["entropy_mean_bits"] = round(float(ent.mean()), 4)
            res["entropy_p90_bits"] = round(float(np.percentile(ent, 90)), 4)
            # "near one-hot" is defined by the configured threshold, not a
            # magic constant: an entropy below entropy_warn_bits means the
            # distribution carries almost no dark knowledge for KL distillation
            res["entropy_near_onehot_threshold_bits"] = thr
            res["frac_near_onehot"] = round(float((ent < thr).mean()), 4)
            res["confusion"] = {c: [int(v) for v in row] for c, row in zip(
                self.classes,
                confusion_matrix(ytru, yhat, labels=self.classes))}
            # expected calibration error, 15 equal-width bins
            conf, acc = [], []
            for r, o in ok_rows:
                probs = o["probs"]
                top = max(probs, key=lambda c: probs[c])
                conf.append(probs[top])
                acc.append(float(top == r["category"]))
            conf = np.array(conf)
            acc = np.array(acc)
            ece = 0.0
            edges = np.linspace(0, 1, 16)
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.any():
                    ece += (m.mean() * abs(acc[m].mean() - conf[m].mean()))
            res["ece"] = round(float(ece), 4)
            res["mean_confidence"] = round(float(conf.mean()), 4)
            res["hard_only_calls"] = sum(
                1 for _, o in ok_rows if "hard_only" in o["notes"])
            res["renormalised_calls"] = sum(
                1 for _, o in ok_rows
                if any(x.startswith("renormalised") for x in o["notes"]))
        res["tokens"] = self.client.stats()
        if "WARNING" in res["tokens"]:
            res["warnings"].append(res["tokens"]["WARNING"])
        if res["tokens"].get("unpriced_model_ids"):
            res["cost_reliable"] = False
        else:
            res["cost_reliable"] = True
        res["elapsed_sec"] = round(time.time() - t0, 1)
        res["warnings"] = []
        if res["effective_rate"] < 0.95:
            res["warnings"].append(
                f"only {res['n_effective']}/{res['n_requested']} teacher calls "
                f"produced a parseable label; capability numbers are computed "
                f"on the effective subset and are not comparable across models "
                f"until the failure cause is resolved")
        if res.get("frac_near_onehot", 0) > 0.5:
            res["warnings"].append(
                "over half of the teacher distributions are near one-hot: "
                "soft labels carry little dark knowledge, so KL distillation "
                "is unlikely to beat hard pseudo-labelling")
        if res.get("ece", 0) > float(T["ece_warn"]):
            res["warnings"].append(
                f"ECE {res['ece']} exceeds {T['ece_warn']}: verbalised "
                f"probabilities are poorly calibrated")
        return res