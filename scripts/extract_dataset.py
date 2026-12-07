#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""extract_dataset.py -- build the corpus index and the dev-side sample pool.

V3.0 s10.1.  Reads THUCNews either from the original ZIP (default, no
extraction -- entries are read on demand) or from an already extracted
directory.  Original data is never modified.

Outputs
-------
data/manifests/full_index.csv     every valid document in the corpus
                                  (sample_id, category, zip_entry, file_size)
data/dev/dev_pool.jsonl           parsed dev-side sample + its dev_split
data/manifests/pilot_ids.json     every sample_id already touched by a pilot
                                  experiment; the formal test set must be
                                  drawn from the complement of this set
data/manifests/extraction_log.json counts, seeds, timings, anomalies

Usage
-----
    python scripts/extract_dataset.py --smoke      # ~30 docs/class, fast
    python scripts/extract_dataset.py              # full dev pool
    python scripts/extract_dataset.py --source data/raw/THUCNews   # directory
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p          # noqa: E402
from utils.runlog import logged_run, note                # noqa: E402
from utils.textclean import parse_document               # noqa: E402

SCRIPT = "scripts/extract_dataset.py"
INVALID_DIR = "__MACOSX"
INVALID_FILE_RE = re.compile(r"(^|/)\._")
CLEAN = CFG["cleaning"]
LABEL_EN = CFG["categories"]["label_en"]
TARGET = list(CFG["categories"]["target_classes"])


def fix_name(name: str) -> str:
    """Repair cp437-mojibake produced by ZIP entries without the UTF-8 flag."""
    if name.isascii():
        return name
    try:
        return name.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def is_valid(name: str) -> bool:
    if name.endswith("/"):
        return False
    if name.startswith(INVALID_DIR) or f"/{INVALID_DIR}/" in name:
        return False
    if INVALID_FILE_RE.search(name):
        return False
    return name.lower().endswith(".txt")


def iter_zip(zf: zipfile.ZipFile):
    """Yield (zf, read_key, pretty_name, category, file_size) for an open ZIP.

    ``read_key`` is ``ZipInfo.filename`` exactly as Python decoded it (cp437
    mojibake when the ZIP UTF-8 flag is unset).  It is the only string that
    ``zf.read()`` accepts, so it is persisted verbatim; ``pretty_name`` is the
    human-readable UTF-8 path.
    """
    for info in zf.infolist():
        raw = info.filename
        if not is_valid(raw):
            continue
        pretty = fix_name(raw)
        parts = pretty.split("/")
        # .../THUCNews/<category>/<file>.txt
        if len(parts) < 3:
            continue
        yield zf, raw, pretty, parts[-2], info.file_size


def iter_dir(source: Path):
    """Yield (None, abs_path, pretty_name, category, file_size) from a dir."""
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames[:] = [d for d in dirnames if d != INVALID_DIR]
        for fn in filenames:
            if fn.startswith("._") or not fn.lower().endswith(".txt"):
                continue
            abs_path = Path(dirpath) / fn
            pretty = str(abs_path.relative_to(source)).replace("\\", "/")
            parts = pretty.split("/")
            if len(parts) < 2:
                continue
            yield None, str(abs_path), pretty, parts[-2], abs_path.stat().st_size


def build_index(source: Path, zf: zipfile.ZipFile | None):
    """Scan the source once; return {category: [(sample_id, ref, pretty, size)]}."""
    buckets = defaultdict(list)
    skipped = Counter()
    if source.is_dir():
        it = iter_dir(source)
        is_zip = False
    else:
        it = iter_zip(zf)
        is_zip = True
    n = 0
    for _zf, ref, pretty, category, size in it:
        stem = Path(pretty).stem
        if not stem or not category:
            skipped["bad_name"] += 1
            continue
        buckets[category].append((f"{category}/{stem}", ref, pretty, size))
        n += 1
    return buckets, n, skipped, is_zip


def read_text(ref, is_zip: bool, source: Path, zf=None) -> str:
    if is_zip:
        raw = zf.read(ref)
    else:
        with open(ref, "rb") as fh:
            raw = fh.read()
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def _rel(x) -> str:
    """Project-relative path string: artefacts must not leak local layouts."""
    try:
        return str(Path(x).resolve().relative_to(ROOT)).replace("\\", "/")
    except (ValueError, OSError):
        return str(x)


def load_probe_ids() -> list[str]:
    """Recover sample_ids used by the archived V1 probe (2026-12-03)."""
    probe = ROOT / "data" / "dev" / "probe_archive" / "_probe" / "sample.jsonl"
    ids = []
    if not probe.exists():
        note(SCRIPT, "probe archive not found; no probe ids excluded", path=str(probe))
        return ids
    with open(probe, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            f = rec.get("file", "")
            parts = f.split("/")
            if len(parts) >= 3:
                ids.append(f"{parts[-2]}/{Path(parts[-1]).stem}")
    note(SCRIPT, "recovered probe ids", n=len(ids), source=str(probe))
    return sorted(set(ids))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(p(CFG["paths"]["raw_zip"])),
                    help="THUCNews zip file or extracted directory")
    ap.add_argument("--per-target", type=int,
                    default=int(CFG["sampling"]["dev_per_target_class"]))
    ap.add_argument("--per-other", type=int,
                    default=int(CFG["sampling"]["dev_per_other_class"]))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny sample (30/target, 10/other) for a fast dry run")
    ap.add_argument("--no-index", action="store_true",
                    help="skip writing data/manifests/full_index.csv")
    args = ap.parse_args()

    if args.smoke:
        args.per_target, args.per_other = 30, 10

    source = Path(args.source)
    if not source.exists():
        print(f"[FATAL] source not found: {source}", file=sys.stderr)
        return 2

    n_train = int(CFG["sampling"]["dev_train_per_class"])
    n_eval = int(CFG["sampling"]["dev_eval_per_class"])

    with logged_run(SCRIPT, {"source": _rel(source), "seed": args.seed,
                              "per_target": args.per_target,
                              "per_other": args.per_other,
                              "smoke": args.smoke}):
        t0 = time.time()
        print(f"[1/5] scanning {source} ...", flush=True)
        zf = zipfile.ZipFile(source) if source.is_file() else None
        buckets, n_docs, skipped, is_zip = build_index(source, zf)
        cat_counts = {c: len(v) for c, v in sorted(buckets.items(),
                                                   key=lambda kv: -len(kv[1]))}
        print(f"      valid documents: {n_docs}   categories: {len(cat_counts)}"
              f"   skipped: {dict(skipped)}   ({time.time()-t0:.1f}s)", flush=True)
        for c, k in cat_counts.items():
            print(f"        {c:<6s} {LABEL_EN.get(c,'?'):<12s} {k:>7d}", flush=True)

        if not args.no_index:
            print("[2/5] writing full_index.csv ...", flush=True)
            t1 = time.time()
            idx_path = out_path("data", "manifests", "full_index.csv")
            with open(idx_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["sample_id", "category", "category_en",
                            "zip_entry", "zip_read_key", "file_size"])
                for cat in sorted(buckets):
                    for sid, ref, pretty, size in buckets[cat]:
                        w.writerow([sid, cat, LABEL_EN.get(cat, ""),
                                    pretty, ref, size])
            print(f"      {idx_path}  ({time.time()-t1:.1f}s)", flush=True)
        else:
            idx_path = None
            print("[2/5] full_index.csv skipped (--no-index)", flush=True)

        print("[3/5] sampling dev pool ...", flush=True)
        rng = random.Random(args.seed)
        chosen = {}
        for cat, want in [(c, args.per_target) for c in TARGET] + \
                         [(c, args.per_other)
                          for c in cat_counts if c not in TARGET]:
            pool = sorted(buckets.get(cat, []), key=lambda r: r[0])
            if not pool:
                print(f"      [WARN] category missing from corpus: {cat}", flush=True)
                continue
            k = min(want, len(pool))
            if k < want:
                print(f"      [WARN] {cat}: only {k} of {want} available", flush=True)
            sel = rng.sample(pool, k)
            # IMPORTANT: randomise the ORDER as well.  THUCNews file numbers
            # follow crawl (temporal) order, so any lexicographic ordering of
            # sample_ids silently turns the dev splits into a temporal
            # train/test split and understates every downstream number.
            rng.shuffle(sel)
            chosen[cat] = sel

        probe_ids = set(load_probe_ids())

        print("[4/5] reading + parsing sampled documents ...", flush=True)
        t2 = time.time()
        dev_path = out_path("data", "dev", "dev_pool.jsonl")
        pilot = []
        n_written = n_decode_fail = 0
        split_counts = Counter()
        if True:
            with open(dev_path, "w", encoding="utf-8") as fh:
                for cat in TARGET + [c for c in chosen if c not in TARGET]:
                    for i, (sid, ref, pretty, size) in enumerate(chosen[cat]):
                        try:
                            text = read_text(ref, is_zip, source, zf)
                        except Exception as exc:            # noqa: BLE001
                            n_decode_fail += 1
                            note(SCRIPT, "read failed", sample_id=sid,
                                 error=f"{type(exc).__name__}: {exc}")
                            continue
                        doc = parse_document(
                            text,
                            strip_source=bool(CLEAN["strip_source"]),
                            byline_max_len=int(CLEAN["byline_max_len"]),
                            lead_max_chars=int(CLEAN["lead_max_chars"]),
                            head_chars=int(CFG["calibration"]["head_chars"]),
                        )
                        if cat in TARGET:
                            if i < n_train:
                                split = "dev_train"
                            elif i < n_train + n_eval:
                                split = "dev_eval"
                            else:
                                split = "dev_diag"
                        else:
                            split = "dev_eda"
                        rec = {
                            "sample_id": sid,
                            "category": cat,
                            "category_en": LABEL_EN.get(cat, ""),
                            "zip_entry": pretty,
                            "zip_read_key": ref,
                            "file_size": size,
                            "dev_split": split,
                            "dev_index": i,
                            "origin": "thucnews",
                            "in_v1_probe": sid in probe_ids,
                            "seed": args.seed,
                            "raw_text": text,
                            **{k: v for k, v in doc.items()},
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        pilot.append(sid)
                        split_counts[split] += 1
                        n_written += 1
        print(f"      wrote {n_written} docs -> {dev_path}"
              f"   ({time.time()-t2:.1f}s)   read failures: {n_decode_fail}",
              flush=True)
        print(f"      splits: {dict(split_counts)}", flush=True)

        print("[5/5] writing manifests ...", flush=True)
        all_pilot = sorted(set(pilot) | probe_ids)
        man = out_path("data", "manifests", "pilot_ids.json")
        with open(man, "w", encoding="utf-8") as fh:
            json.dump({
                "description": "Sample ids already used by pilot/probe work. "
                               "The formal test set MUST be disjoint from this "
                               "set (V3.0 s3: test_ids & pilot_ids == set()).",
                "seed": args.seed,
                "n_dev_pool": len(set(pilot)),
                "n_v1_probe_archive": len(probe_ids),
                "n_overlap_with_v1_probe": len(set(pilot) & probe_ids),
                "n_total": len(all_pilot),
                "ids": all_pilot,
            }, fh, ensure_ascii=False, indent=1)
        log = out_path("data", "manifests", "extraction_log.json")
        with open(log, "w", encoding="utf-8") as fh:
            json.dump({
                "source": _rel(source),
                "source_kind": "zip" if is_zip else "directory",
                "seed": args.seed,
                "smoke": args.smoke,
                "per_target_class": args.per_target,
                "per_other_class": args.per_other,
                "corpus": {
                    "valid_documents": n_docs,
                    "categories": cat_counts,
                    "skipped": dict(skipped),
                    "invalid_filters": [INVALID_DIR, "._* (AppleDouble)",
                                        "non-.txt", "directories"],
                    "filename_repair": "cp437 -> utf-8 when ZIP UTF-8 flag unset",
                },
                "dev_pool": {
                    "path": str(dev_path.relative_to(ROOT)),
                    "written": n_written,
                    "read_failures": n_decode_fail,
                    "splits": dict(split_counts),
                    "split_rule": f"dev_train=[0,{n_train}) "
                                  f"dev_eval=[{n_train},{n_train+n_eval}) "
                                  f"dev_diag=rest (target classes only); "
                                  f"dev_eda = non-target classes. "
                                  f"Order within a class is a seeded random "
                                  f"permutation (NOT sample_id order: file "
                                  f"numbers follow crawl/temporal order).",
                },
                "pilot_ids": {
                    "path": str(man.relative_to(ROOT)),
                    "n_total": len(all_pilot),
                    "n_v1_probe_archive": len(probe_ids),
                    "n_overlap": len(set(pilot) & probe_ids),
                },
                "parsing": {
                    "strip_source": bool(CLEAN["strip_source"]),
                    "unicode_normalization": "NFKC (fullwidth -> halfwidth "
                                             "punctuation/latin)",
                    "title_cleaned": False,
                    "title_clean_note": "titles are kept verbatim; source "
                                        "markers in titles are only counted, "
                                        "never removed",
                },
                "full_index": (str(idx_path.relative_to(ROOT))
                               if idx_path else None),
            }, fh, ensure_ascii=False, indent=1)
        print(f"      {man}\n      {log}", flush=True)
        if zf is not None:
            zf.close()
        print(f"[done] total {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())