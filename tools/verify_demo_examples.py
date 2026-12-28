#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_demo_examples.py -- pre-stage check that the demo chips classify correctly.

Run this BEFORE a live demo to guarantee the on-stage examples still return the
right class through the REAL /api/predict route (the same code path the browser
hits), for the default student M3b and the all-data extension D1.

    python -X utf8 tools/verify_demo_examples.py

It reads the example chips straight from web/static/js/demo-data.js, enables
inference in-process (no network server needed), posts each chip to the Flask
test client, and asserts top-1 == the chip's declared label with confidence
>= 0.90.  Exits non-zero on any mismatch so it can gate a rehearsal.
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MIN_CONF = 0.90
MODELS = ["M3b", "D1"]          # default demo student + all-data extension


def load_chips() -> list[tuple[str, str]]:
    raw = io.open(ROOT / "web/static/js/demo-data.js", encoding="utf-8").read()
    block = re.search(r"const examples\s*=\s*\[(.*?)\n  \];", raw, re.S)
    if not block:
        raise SystemExit("[FATAL] examples block not found in demo-data.js")
    chips = []
    for m in re.finditer(r'\{label:"([^"]+)",\s*text:"((?:[^"\\]|\\.)*)"\}',
                         block.group(1)):
        label, text = m.group(1), m.group(2)
        # only unescape JS string escapes; keep the UTF-8 Chinese intact
        text = text.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
        chips.append((label, text))
    return chips


def main() -> int:
    os.environ["NC_ENABLE_INFERENCE"] = "1"
    from web.app import app
    app.config["TESTING"] = True
    client = app.test_client()
    chips = load_chips()
    if not chips:
        raise SystemExit("[FATAL] no example chips parsed")
    print(f"checking {len(chips)} chips x {MODELS} via /api/predict "
          f"(min confidence {MIN_CONF})\n")
    bad = 0
    for label, text in chips:
        cells = []
        for model in MODELS:
            r = client.post("/api/predict",
                            json={"text": text, "model": model, "top_k": 3})
            if r.status_code != 200:
                cells.append(f"{model}: HTTP {r.status_code} FAIL")
                bad += 1
                continue
            b = r.get_json()
            ok = b["predicted"] == label and b["confidence"] >= MIN_CONF
            cells.append(f"{model}: {b['predicted']} {b['confidence']:.3f} "
                         f"{'OK' if ok else 'FAIL'}")
            bad += 0 if ok else 1
        print(f"  {label:14s} | " + " | ".join(cells))
    print(f"\n{'ALL CHIPS CORRECT' if bad == 0 else str(bad) + ' FAILURE(S)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
