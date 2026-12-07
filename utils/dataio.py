"""Shared data loading helpers (JSONL subsets, hashing, zip reading)."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Iterable, Iterator

SUBSET_FILES = {
    "train": "data/processed/train.jsonl",
    "valid": "data/processed/valid.jsonl",
    "extra_real": "data/processed/extra_real.jsonl",
    "test": "data/processed/test.jsonl",
    "transfer": "data/transfer/transfer_texts.jsonl",
}


def load_subset(root: Path, name: str) -> list[dict]:
    rel = SUBSET_FILES[name]
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(
            f"{rel} missing - run scripts/prepare_dataset.py first")
    return [json.loads(l) for l in
            open(path, encoding="utf-8") if l.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def open_zip(source: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(source)


def read_doc(zf: zipfile.ZipFile, rec: dict) -> str:
    key = rec.get("zip_read_key") or rec.get("zip_entry")
    raw = zf.read(key)
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def iter_index(root: Path) -> Iterator[dict]:
    """Stream data/manifests/full_index.csv (836k rows, no full load)."""
    import csv
    path = root / "data" / "manifests" / "full_index.csv"
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            yield row