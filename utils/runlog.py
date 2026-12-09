"""Append-only JSONL run log.

V3.0 s10.4 requires every step to record its command, elapsed time and any
exception.  Scripts wrap their body in `logged_run(...)` so the record is
written even when the step crashes.

Everything is scrubbed before it is written.  This log is committed to a PUBLIC
repository, and a dependency traceback once carried the operator's Windows
account name out of `C:/Users/<name>/AppData/...`, so scrubbing covers the
project root, the home directory, and any residual drive prefix.
"""
from __future__ import annotations

import json
import platform
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .config import CFG, ROOT, p

LOG_PATH = p(CFG["paths"]["logs"]) / "run_log.jsonl"

_ROOT_STR = str(ROOT)
_ROOT_ALT = _ROOT_STR.replace("\\", "/")
_HOME = str(Path.home())
_HOME_ALT = _HOME.replace("\\", "/")
_HOME_ESC = _HOME.replace("\\", "\\\\")          # as it appears inside JSON
_ROOT_ESC = _ROOT_STR.replace("\\", "\\\\")
# one drive letter followed by one or two separators, which also catches the
# doubled form produced when a path is embedded in an already-escaped string
_DRIVE = re.compile(r"[A-Za-z]:[\\/]{1,2}")
# Any account home, not just this machine's: a dependency traceback carried
# C:/Users/<name>/AppData, and replacing only Path.home() left a colleague's or
# a generic example's account name exposed as <local>/Users/<name>.
_USER_HOME = re.compile(
    r"(?:[A-Za-z]:[\\/]{1,2})?[\\/]{1,2}(?:Users|home)[\\/]{1,2}[^\\/:*?\"<>|]+")


def _scrub(value):
    """Replace machine-specific paths with portable placeholders."""
    if isinstance(value, str):
        v = value
        for a, b in ((_ROOT_ESC, "./"), (_ROOT_STR, "."), (_ROOT_ALT, "."),
                     (_HOME_ESC, "~"), (_HOME, "~"), (_HOME_ALT, "~")):
            if a:
                v = v.replace(a, b)
        v = _USER_HOME.sub("~", v)
        return _DRIVE.sub("<local>/", v)
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    return value


def _record(entry: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_scrub(entry), ensure_ascii=False) + "\n")


def scrub_file(path=None) -> int:
    """Rewrite an existing log in place; returns the number of records."""
    target = Path(path) if path else LOG_PATH
    if not target.exists():
        return 0
    rows = [json.loads(line) for line in
            target.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [_scrub(r) for r in rows]
    with open(target, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def logged_run(script: str, extra: dict | None = None):
    """Context manager: log start/end, elapsed seconds, status and error."""
    state = {"start": time.time(), "error": None}

    class _Ctx:
        def __enter__(self_inner):
            _record({
                "event": "start",
                "ts": datetime.now().isoformat(timespec="seconds"),
                "script": script,
                "argv": sys.argv,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            })
            return state

        def __exit__(self_inner, exc_type, exc, tb):
            elapsed = round(time.time() - state["start"], 2)
            entry = {
                "event": "end",
                "ts": datetime.now().isoformat(timespec="seconds"),
                "script": script,
                "elapsed_sec": elapsed,
                "status": "error" if exc_type else "ok",
                "extra": extra or {},
            }
            if exc_type is not None:
                entry["error"] = f"{type(exc_type).__name__}: {exc}"
                entry["traceback"] = "".join(
                    traceback.format_exception(exc_type, exc, tb))[-4000:]
            _record(entry)
            return False

    return _Ctx()


def note(script: str, message: str, **fields) -> None:
    """Free-form log line (progress, warnings, decisions)."""
    _record({
        "event": "note",
        "ts": datetime.now().isoformat(timespec="seconds"),
        "script": script,
        "message": message,
        **fields,
    })