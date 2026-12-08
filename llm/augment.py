"""Era-aware and plain LLM data augmentation for the five-class task.

Two generation modes are produced from the SAME budget, the SAME categories and
the SAME number of examples, differing only in the prompt, so that M2a vs M2b
isolates the effect of the era constraint:

  normal : llm/prompts/augmentation_normal.txt  (no era instruction)
  era    : llm/prompts/augmentation_era.txt     (era boundary, anachronism
             ban, no byline, style mimicry)

Hard rules enforced in code, not in prose:
  * few-shot examples come from the TRAIN split only.  The example ids are
    checked against the valid and test manifests and the pilot id sets; any
    overlap raises before a request is made.
  * the prompt never contains a full real document - only title + first
    sentence of training examples, which is also the model's input form.
  * every generated sample carries provenance (model, prompt sha256,
    temperature, call index) so the generation is auditable and reproducible
    in the sense V3.0 s7 requires.
  * nothing here calls a paid endpoint unless llm.client.LLMClient was built
    with both a key and LLM_ALLOW_PAID=1.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from utils.config import CFG, p                                # noqa: E402

AUG = CFG["augmentation"]
PROMPT_DIR = ROOT / "llm" / "prompts"
REQUIRED_KEYS = ["label", "title", "lead"]
_VAR_RE = re.compile(r"<<([a-z0-9_]+)>>")


# --------------------------------------------------------------------- prompts
def load_prompt(mode: str) -> tuple[str, str]:
    """Return (template_text, sha256_of_template)."""
    name = {"normal": "augmentation_normal.txt",
            "era": "augmentation_era.txt"}[mode]
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(template: str, **vars) -> str:
    """Substitute <<VAR>> tokens.  JSON braces are therefore never escaped."""
    missing = set(_VAR_RE.findall(template)) - set(vars)
    if missing:
        raise KeyError(f"prompt placeholders not provided: {sorted(missing)}")
    out = template
    for k, v in vars.items():
        out = out.replace(f"<<{k}>>", str(v))
    leftover = _VAR_RE.findall(out)
    if leftover:
        raise ValueError(f"unresolved placeholders: {leftover}")
    return out


def format_examples(rows: list[dict]) -> str:
    """Real training examples as title + lead, numbered, era-neutral framing."""
    lines = []
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. 标题：{r['title']}\n   导语：{r['lead']}")
    return "\n".join(lines)


# ------------------------------------------------------------------- augmenter
@dataclass
class AugmentResult:
    samples: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)


class Augmenter:
    def __init__(self, client, mode: str, train_rows: list[dict],
                 classes: list[str], era_lexicon: dict | None = None,
                 seed: int = 42, n_examples: int | None = None):
        if mode not in ("normal", "era"):
            raise ValueError(f"unknown mode {mode!r}")
        self.client = client
        self.mode = mode
        self.template, self.template_sha = load_prompt(mode)
        self.classes = list(classes)
        self.by_cat: dict[str, list[dict]] = {}
        for r in train_rows:
            self.by_cat.setdefault(r["category"], []).append(r)
        missing = [c for c in self.classes if not self.by_cat.get(c)]
        if missing:
            raise ValueError(f"no train examples for {missing}")
        self.n_examples = int(n_examples or AUG["n_examples"])
        self.rng = random.Random(seed)
        self.lex = era_lexicon or json.loads(
            (p("configs") / "era_lexicon.json").read_text(encoding="utf-8"))
        self._assert_examples_are_train_only(train_rows)

    # ------------------------------------------------------------- isolation
    def _forbidden_ids(self) -> set[str]:
        ids: set[str] = set()
        for rel in ("data/processed/valid.jsonl", "data/processed/test.jsonl",
                    "data/processed/extra_real.jsonl"):
            f = ROOT / rel
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        ids.add(json.loads(line)["sample_id"])
        for mf in (ROOT / "data" / "manifests").glob("pilot_*_ids.json"):
            ids |= set(json.loads(mf.read_text(encoding="utf-8"))["ids"])
        return ids

    def _assert_examples_are_train_only(self, train_rows: list[dict]) -> None:
        forbidden = self._forbidden_ids()
        used = {r["sample_id"] for r in train_rows}
        bad = used & forbidden
        if bad:
            raise AssertionError(
                f"few-shot pool contains non-train ids: {sorted(bad)[:5]}")
        print(f"      few-shot pool: {len(used)} train ids, "
              f"disjoint from valid/test/extra_real/pilot ({len(forbidden)} "
              f"forbidden ids) - verified", flush=True)

    # ---------------------------------------------------------------- prompt
    def build_messages(self, category: str) -> list[dict]:
        pool = self.by_cat[category]
        ex = self.rng.sample(pool, min(self.n_examples, len(pool)))
        others = ", ".join(c for c in self.classes if c != category)
        span = (f"{self.lex.get('years_considered_in_era', [2005, 2012])[0]}"
                f"–{self.lex.get('years_considered_in_era', [2005, 2012])[1]}")
        vars_ = {
            "category_zh": category,
            "category_en": category,
            "all_categories": "、".join(self.classes),
            "other_categories": others,
            "examples": format_examples(ex),
            "example_ids": "|".join(r["sample_id"] for r in ex),
            "era_span": span,
            "era_boundary": self.lex["era_boundary_year"],
            "title_range": "～".join(str(x) for x in AUG["title_len"]),
            "lead_range": "～".join(str(x) for x in AUG["lead_len"]),
        }
        prompt = render(self.template, **vars_)
        return [{"role": "system",
                 "content": "你是严谨的中文新闻语料构造助手，只输出 JSON。"},
                {"role": "user", "content": prompt}]

    # ------------------------------------------------------------- generation
    def _one(self, category: str, call_index: int) -> dict:
        msgs = self.build_messages(category)
        example_ids = None
        m = re.search(r"example_ids", "")
        try:
            data, comp = self.client.chat_json(
                msgs, required_keys=REQUIRED_KEYS,
                temperature=float(AUG["temperature"]),
                max_tokens=int(AUG["max_tokens"]))
        except Exception as exc:                                # noqa: BLE001
            return {"ok": False, "category": category,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "call_index": call_index}
        return {"ok": True, "category": category,
                "label": data.get("label"), "title": data.get("title"),
                "lead": data.get("lead"),
                "usage": comp.usage.as_dict(), "cost_usd": comp.cost_usd,
                "from_cache": comp.from_cache, "attempts": comp.attempts,
                "call_index": call_index,
                "prompt_sha256": self.template_sha[:16],
                "model": comp.model}

    def generate(self, per_class: int, max_workers: int | None = None) -> AugmentResult:
        jobs = [(cat, i) for cat in self.classes for i in range(per_class)]
        res = AugmentResult()
        t0 = time.time()
        workers = int(max_workers or 1)
        if workers > 1:
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                out = list(pool.map(lambda j: self._one(j[0], j[1]), jobs))
        else:
            out = [self._one(c, i) for c, i in jobs]
        for r in out:
            (res.samples if r.get("ok") else res.rejected).append(r)
        res.provenance = {
            "mode": self.mode, "model": self.client.model,
            "prompt_file": f"llm/prompts/augmentation_{self.mode}.txt",
            "prompt_sha256": self.template_sha,
            "temperature": float(AUG["temperature"]),
            "max_tokens": int(AUG["max_tokens"]),
            "n_examples_per_prompt": self.n_examples,
            "requested": len(jobs), "returned": len(res.samples),
            "transport_errors": len(res.rejected),
            "era_boundary_year": self.lex["era_boundary_year"],
            "elapsed_sec": round(time.time() - t0, 1),
            "client_stats": self.client.stats(),
        }
        return res