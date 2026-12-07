"""Load configs/base.yaml and resolve project paths.

Every script imports ROOT / CFG from here so that paths and seeds are
defined in exactly one place.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "base.yaml"


def _load() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CFG = _load()
SEED = int(CFG.get("seed", 42))


def p(rel: str | os.PathLike) -> Path:
    """Resolve a config-relative path against the project root."""
    path = Path(rel)
    return path if path.is_absolute() else ROOT / path


def out_path(*parts: str) -> Path:
    """Build an output path under the project root and make parent dirs."""
    path = ROOT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path