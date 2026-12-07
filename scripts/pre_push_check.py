#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pre_push_check.py -- refuse to publish secrets or oversized files.

Run before every `git push` on a PUBLIC repository:

    python -X utf8 scripts/pre_push_check.py

Checks
  1. every path git would track is matched by .gitignore where required
     (.env, docs/report/, *学号*, *姓名*, probe_archive, data/raw, ...)
  2. no tracked file exceeds 95 MB (GitHub hard-rejects >100 MB)
  3. no tracked file contains a secret-shaped literal
  4. the run log contains no machine-specific absolute paths

Exit code 0 = safe to push, 1 = do not push.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MUST_BE_IGNORED = [
    re.compile(r"^\.env$"),
    # .env.example / .sample / .template ARE meant to be published
    re.compile(r"^\.env\.(?!example$|sample$|template$).+"),
    re.compile(r"^docs/"),
    re.compile(r"学号|姓名|班级"),
    re.compile(r"^data/raw/"),
    re.compile(r"^data/dev/probe_archive/"),
    re.compile(r"^data/dev/dev_pool\.jsonl$"),
    re.compile(r"^data/manifests/full_index\.csv$"),
    re.compile(r"^data/(augmented|transfer|processed)/"),
    re.compile(r"^checkpoints/"),
    re.compile(r"__pycache__"),
]

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_.\-]{20,}"),
    re.compile(r"sk-ws-[A-Za-z0-9_.\-]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|access_token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]{25,}"),
]
# lines that merely *talk about* keys (prose, tokenizer code, comments).
# NOTE: an assignment with a NON-EMPTY value is never benign - see check 5.
BENIGN = re.compile(
    r"(?i)(api key|密钥|tokenize|tokenizer|tokens|token 与|TOKEN_BUDGET|"
    r"secrets ---|# ---|placeholder|Bearer 说明)")

# Env-var STYLE credential assignment: an UPPER_SNAKE name ENDING in a
# secret-ish suffix, set to a value that is long enough to be real and is not
# purely numeric (so QWEN_DAILY_TOKEN_BUDGET=2000000 and `key = d["zip_read_key"]`
# are not flagged, while QWEN_API_KEY=sk-... is).
ASSIGN_SECRET = re.compile(
    # The assignment may appear anywhere on the line, including inside a call
    # such as  f.write_text("QWEN_API_KEY=...").  Anchoring at line start let
    # those rows slip past check 3 and then get reported by check 4 as
    # unexplained secrets.  The value stops at quotes/whitespace so the
    # placeholder test sees the value itself rather than surrounding code.
    r"(?:^|[\s'\"(,;=])"
    r"([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*"
    r"_(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|ACCESS_ID|ACCESS_KEY"
    r"|API_KEY|KEY_ID))\s*[:=]\s*([^\s'\"(),;\\]+)")

PLACEHOLDER_VALUES = {"", "YOUR_KEY_HERE", "CHANGEME", "N/A", "NONE",
                      "REPLACE_ME", "xxx", "XXX"}


PLACEHOLDER_PREFIX = re.compile(
    r"^(?:replace|your|dummy|test|example|fake|changeme|todo|not.?a.?real|"
    r"xxx+|sample|placeholder)[-_a-z0-9]*$", re.I)


def is_real_secret_value(val: str) -> bool:
    # drop source-code noise: quotes, and any trailing escape/separator that
    # got captured because it sits right after the value (e.g. `\n` inside a
    # write_text("KEY=placeholder\n") literal)
    val = val.strip().strip("'\"")
    val = re.sub(r"[^0-9A-Za-z._\-]+$", "", val)
    if len(val) < 12 or val in PLACEHOLDER_VALUES:
        return False
    if val.upper() in PLACEHOLDER_VALUES:
        return False
    if val.isdigit():
        return False
    if PLACEHOLDER_PREFIX.match(val):
        return False
    if val.startswith("<"):
        return False
    return True


MACHINE_PATHS = re.compile(r"(?i)([A-Z]:\\\\|/home/|/Users/|C:\\\\Users)")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                         capture_output=True)
    return [p.decode("utf-8") for p in out.stdout.split(b"\x00") if p]


def main() -> int:
    if not (ROOT / ".git").exists():
        print("[FATAL] not a git repository yet; run `git init` first")
        return 1
    files = tracked_files()
    problems: list[str] = []

    print(f"[1/5] ignore rules on {len(files)} tracked files ...")
    for f in files:
        for pat in MUST_BE_IGNORED:
            if pat.search(f):
                problems.append(f"tracked but must stay private/large: {f}")
                break

    print("[2/5] file sizes (GitHub limit 100 MB) ...")
    for f in files:
        path = ROOT / f
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > 95 * 1024 * 1024:
            problems.append(f"oversized: {f} ({size/1024/1024:.1f} MB)")
        elif size > 5 * 1024 * 1024 and not f.endswith((".png", ".csv")):
            problems.append(f"suspiciously large non-asset: {f} "
                            f"({size/1024/1024:.1f} MB)")

    print("[3/5] credential assignments with a non-empty value ...")
    for f in files:
        path = ROOT / f
        if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            continue
        if path.suffix.lower() in (".png", ".jpg", ".zip", ".pt", ".onnx"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for ln, line in enumerate(text.splitlines(), 1):
            for m in ASSIGN_SECRET.finditer(line):
                if not is_real_secret_value(m.group(2)):
                    continue
                problems.append(
                    f"{f}:{ln}: {m.group(1)} is assigned a real-looking "
                    f"value ({len(m.group(2).strip())} chars) -> move it "
                    f"to .env (git-ignored); this repo is PUBLIC")

    print("[4/5] secret-shaped literals ...")
    for f in files:
        path = ROOT / f
        if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            continue
        if path.suffix.lower() in (".png", ".jpg", ".zip", ".pt", ".onnx"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for ln, line in enumerate(text.splitlines(), 1):
            if not any(p.search(line) for p in SECRET_PATTERNS):
                continue
            if BENIGN.search(line):
                continue
            # a value already vetted as a placeholder by check 3 is not
            # a secret; finditer (not match) because the assignment may
            # sit inside a function call
            if any(not is_real_secret_value(m.group(2))
                   for m in ASSIGN_SECRET.finditer(line)):
                continue
            problems.append(f"possible secret: {f}:{ln}: {line.strip()[:70]}")

    print("[5/5] machine-specific paths in logs ...")
    for f in files:
        if not (f.endswith(".jsonl") or f.endswith(".json")
                or f.endswith(".log")):
            continue
        text = (ROOT / f).read_text(encoding="utf-8", errors="replace")
        for m in set(MACHINE_PATHS.findall(text)):
            problems.append(f"machine path in {f}: {m!r}")

    if problems:
        print("\n[FAIL] do NOT push. Issues:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"\n[OK] {len(files)} tracked files: no credential assignments, "
          f"no secrets, no oversized files, no machine paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())