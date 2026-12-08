#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_models.py -- list model ids available on the configured account.

Free metadata call (no completion tokens, no cost).  Use it to confirm that
QWEN_MODEL_TEACHER / QWEN_MODEL_STRONG actually exist before spending money.

    python -X utf8 scripts/probe_models.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filter", default="", help="substring filter")
    ap.add_argument("--check", nargs="*", default=[],
                    help="model ids to verify (exit 1 if any missing)")
    args = ap.parse_args()
    try:
        from dotenv import dotenv_values
    except ImportError:
        dotenv_values = lambda p: {}          # noqa: E731
    cfg = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v}
    base = (os.environ.get("QWEN_BASE_URL") or cfg.get("QWEN_BASE_URL", "")).rstrip("/")
    key = os.environ.get("QWEN_API_KEY") or cfg.get("QWEN_API_KEY", "")
    if not base or not key:
        print("[FATAL] QWEN_BASE_URL / QWEN_API_KEY not configured in .env")
        return 2
    req = urllib.request.Request(base + "/models", headers={
        "Authorization": f"Bearer {key}", "Accept": "application/json",
        "User-Agent": "NewsClassifier-probe"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        print(f"[HTTP {e.code}] {e.read().decode()[:300]}")
        return 1
    ids = sorted({m.get("id", "") for m in data.get("data", []) if m.get("id")})
    if args.filter:
        ids = [i for i in ids if args.filter.lower() in i.lower()]
    if args.check:
        missing = [m for m in args.check if m not in ids]
        for m in args.check:
            print(f"  {'OK     ' if m not in missing else 'MISSING'} {m}")
        if missing:
            print(f"\n{len(missing)} model id(s) unavailable; "
                  f"candidates: {[i for i in ids if '3.8' in i][:12]}")
            return 1
        print("\nall requested model ids are available")
        return 0
    print(f"{len(ids)} models available")
    for i in ids:
        print("   ", i)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())