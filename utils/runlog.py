"""Append-only JSONL run log.

V3.0 s10.4 requires every step to record its command, elapsed time and any
exception.  Scripts wrap their body in `logged_run(...)` so the record is
written even when the step crashes.
"""
from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from datetime import datetime

from .config import CFG, ROOT, p

LOG_PATH = p(CFG["paths"]["logs"]) / "run_log.jsonl"


_ROOT_STR = str(ROOT)
_ROOT_ALT = _ROOT_STR.replace("\\", "/")


def _scrub(value):
    """Rewrite machine-specific absolute paths as project-relative ones.

    The run log ends up in the public repository, so it must not leak the
    operator's local directory layout (drive letter, personal folders).
    """
    if isinstance(value, str):
        return value.replace(_ROOT_STR, ".").replace(_ROOT_ALT, ".")
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    return value


def _record(entry: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_scrub(entry), ensure_ascii=False) + "\n")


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
                entry["error"] = f"{exc_type.__name__}: {exc}"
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