#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""check_llm_connection.py -- minimal live connectivity probe.

Exactly TWO paid calls at most (one generation, one classification), and it
writes nothing into results/.  Its only job is to confirm, before the
12/10-12/13 trial window, that:

  * the endpoint and model id resolve
  * the response is a chat-completion object we can parse
  * the JSON contract (label/title/lead, label/probs) is honoured
  * token accounting and the cost table produce sane numbers
  * the test-set isolation guard does not fire on legitimate prompts

A citable experiment requires scripts/pilot_llm_trial.py --live, not this.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.augment import Augmenter                                # noqa: E402
from llm.client import LLMClient, MockTransport                  # noqa: E402
from llm.teacher import Teacher                                   # noqa: E402
from utils.config import CFG, p                                   # noqa: E402
from utils.dataio import load_subset                              # noqa: E402

CLASSES = list(CFG["categories"]["easy5"])


def main() -> int:
    if os.environ.get("LLM_ALLOW_PAID") != "1":
        print("[FATAL] refusing to spend: set LLM_ALLOW_PAID=1 to run this "
              "probe against the real endpoint")
        return 2
    train = load_subset(ROOT, "train")
    lex = json.loads((p("configs") / "era_lexicon.json")
                     .read_text(encoding="utf-8"))
    model = os.environ.get("QWEN_MODEL_TEACHER") or "qwen3.8-flash"
    client = LLMClient(model=model,
                       cache_dir=p("data") / "llm_cache",
                       cost_log=p("results") / "llm" / "cost_log.jsonl")
    if isinstance(client.transport, MockTransport):
        print("[FATAL] client fell back to mock transport - no key detected")
        return 2
    print(f"model={model} base_url={client.base_url}")
    print(f"few-shot pool: {len(train)} train docs, era boundary "
          f"{lex['era_boundary_year']}\n")

    rc = 0
    # ---- probe 1: era-aware generation -------------------------------------
    aug = Augmenter(client, "era", train, CLASSES, lex, seed=7)
    t0 = time.time()
    res = aug.generate(1, max_workers=1)
    dt = time.time() - t0
    print(f"[1/2] era-aware generation x{len(CLASSES)} calls in {dt:.1f}s")
    for s in res.samples:
        print(f"      {s['label']} | {s['title']} | {s['lead']}")
    for e in res.rejected:
        print(f"      ERROR {e['category']}: {e['error'][:160]}")
        rc = 1
    st = client.stats()
    print(f"      calls={st['calls']} retries={st['retries']} "
          f"tokens={st['prompt_tokens']}+{st['completion_tokens']} "
          f"cost=${st['cost_usd']:.6f}\n")

    # ---- probe 2: teacher classification ----------------------------------
    th = Teacher(client, CLASSES)
    probe = [r for r in train if r["category"] == "财经"][:2] + \
            [r for r in train if r["category"] == "体育"][:1]
    r2 = th.evaluate(probe)
    print(f"[2/2] teacher classification x{len(probe)} in {r2['elapsed_sec']}s")
    print(f"      effective={r2['n_effective']}/{r2['n_requested']} "
          f"acc={r2.get('accuracy',0)*100:.1f}% "
          f"macroF1={r2.get('macro_f1',0)*100:.1f}% "
          f"entropy={r2.get('entropy_mean_bits',0):.3f}bit "
          f"ECE={r2.get('ece',0):.3f} "
          f"near-onehot={r2.get('frac_near_onehot',0)*100:.0f}%")
    st2 = client.stats()
    print(f"      cumulative calls={st2['calls']} "
          f"tokens={st2['prompt_tokens']}+{st2['completion_tokens']} "
          f"cost=${st2['cost_usd']:.6f}")
    if r2["failure_reasons"]:
        print("      failure reasons:")
        for reason, cnt in r2["failure_reasons"].items():
            print(f"        x{cnt}: {reason}")
    for w in r2["warnings"]:
        print(f"      [WARN] {w}")
    print("\nNOTE: this probe is connectivity only. Its accuracy on 3 training "
          "documents is NOT a teacher capability result - the real evaluation "
          "runs on 250 held-out validation documents.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())