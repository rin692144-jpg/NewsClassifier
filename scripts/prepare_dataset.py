#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""prepare_dataset.py -- freeze the formal splits with auditable isolation.

V3.0 s3 / s10.  Builds the five real-data subsets for the frozen task from
documents that were NEVER touched by any pilot experiment, then proves it.

Isolation contract (enforced by assertions, results printed and hashed):
  1. candidate pool = corpus docs of the chosen classes minus pilot_ids
     (pilot_ids = dev pool ids + archived V1 probe ids)
  2. exact de-duplication on the cleaned body, plus MinHash-LSH near-duplicate
     grouping (Jaccard > threshold); one representative per group, so no
     duplicate pair can straddle two subsets
  3. per class, the surviving candidates are cut in a seeded random order into
     train / valid / extra_real / transfer / test / reserve  -- nested-free and
     pairwise disjoint
  4. the transfer set's true labels are written to a SEPARATE file that only
     experiment M3c is allowed to read; transfer_texts.jsonl carries no label
  5. every subset is SHA-256 hashed into data/manifests/sha256sums.txt so any
     later tampering with the test set is detectable

Order warning: THUCNews file numbers follow crawl (temporal) order.  Splits are
therefore taken from a seeded random permutation, never from id order.

Usage
-----
    python -X utf8 scripts/prepare_dataset.py --dry-run
    python -X utf8 scripts/prepare_dataset.py --catset easy5
    python -X utf8 scripts/prepare_dataset.py --catset hard5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import numpy as np
import random
import re
import sys
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, SEED, out_path, p                   # noqa: E402
from utils.dataio import read_doc, sha256_file, sha256_text       # noqa: E402
from utils.overlap import OverlapIndex                             # noqa: E402
from utils.runlog import logged_run, note                         # noqa: E402
from utils.textclean import parse_document                        # noqa: E402

SCRIPT = "scripts/prepare_dataset.py"
LABEL_EN = CFG["categories"]["label_en"]
CATSETS = {"easy5": list(CFG["categories"]["easy5"]),
           "hard5": list(CFG["categories"]["hard5"])}
SPLIT = CFG["formal_split"] if "formal_split" in CFG else {
    "train": 50, "valid": 100, "extra_real": 200,
    "transfer": 200, "test": 500}
SHARD_ORDER = ["train", "valid", "extra_real", "transfer", "test"]
CLEAN = CFG["cleaning"]


# --------------------------------------------------------------- dedup / LSH
# Near-duplicate grouping must be cheap enough to run on 10k+ documents, so
# shingles are hashed with crc32 (stable across runs, unlike Python hash())
# and the minhash permutations are evaluated vectorised in int64 under the
# Mersenne prime 2**31-1, which keeps every product below 2**62.
_MERSENNE = 2147483647            # 2**31 - 1
N_PERM = 16
BANDS = 8
ROWS = N_PERM // BANDS
_PERM_A = None
_PERM_B = None


def _init_perms(seed: int) -> None:
    global _PERM_A, _PERM_B
    rng = np.random.default_rng(seed)
    _PERM_A = rng.integers(1, _MERSENNE, size=N_PERM, dtype=np.int64)
    _PERM_B = rng.integers(0, _MERSENNE, size=N_PERM, dtype=np.int64)


def shingle_codes(text: str, k: int = 8, limit: int = 1200,
                  cap: int = 3000) -> tuple[np.ndarray, set]:
    """Return (unique 8-gram crc32 codes, raw shingle set for verification)."""
    t = re.sub(r"\s+", "", text)[:limit]
    if len(t) < k:
        raw = {t.encode("utf-8")} if t else set()
    else:
        step = max(1, (len(t) - k + 1) // cap)
        raw = {t[i:i + k].encode("utf-8")
               for i in range(0, len(t) - k + 1, step)}
    codes = np.fromiter((zlib.crc32(x) & 0x7FFFFFFF for x in raw),
                        dtype=np.int64)
    if codes.size == 0:
        codes = np.array([0], dtype=np.int64)
    return np.unique(codes), raw


def minhash(codes: np.ndarray) -> np.ndarray:
    x = (codes[None, :] * _PERM_A[:, None] + _PERM_B[:, None]) % _MERSENNE
    return x.min(axis=1)


def near_dup_groups(docs: list[dict], thr: float,
                    seed: int) -> tuple[list[list[int]], list[dict]]:
    """MinHash-LSH banding + exact Jaccard verification, union-find groups."""
    _init_perms(seed)
    codes, shsets, sigs = [], [], []
    for d in docs:
        c, sh = shingle_codes(d["body_clean"])
        codes.append(c)
        shsets.append(sh)
        sigs.append(minhash(c))

    parent = list(range(len(docs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    candidates = 0
    for band in range(BANDS):
        buckets = defaultdict(list)
        lo, hi = band * ROWS, (band + 1) * ROWS
        for i, sig in enumerate(sigs):
            buckets[sig[lo:hi].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 200:
                continue                      # skip degenerate mega-buckets
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    i, j = members[a], members[b]
                    candidates += 1
                    A, B = shsets[i], shsets[j]
                    if A and B and len(A & B) / len(A | B) > thr:
                        union(i, j)

    groups = defaultdict(list)
    for i in range(len(docs)):
        groups[find(i)].append(i)
    stats = {"lsh_candidate_pairs": candidates,
             "bands": BANDS, "rows": ROWS, "permutations": N_PERM,
             "threshold": thr}
    return list(groups.values()), stats


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catset", default="easy5", choices=sorted(CATSETS))
    ap.add_argument("--candidates-per-class", type=int, default=2000,
                    help="parsed candidates per class before splitting")
    ap.add_argument("--near-dup-threshold", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--purge-overlap-chars",
                    type=int,
                    default=int(CFG["llm"]["test_isolation"]
                                ["purge_min_shared_chars"]),
                    help="drop any non-test document sharing at least this many "
                         "consecutive characters with a test document, then "
                         "refill from the reserve pool. Whole-document Jaccard "
                         "cannot catch template passages, and a train document "
                         "that quotes the test set inflates every accuracy.")
    ap.add_argument("--overlap-sweep", nargs="*", type=int,
                    default=[60, 100, 150, 200],
                    help="thresholds for the reported sensitivity table")
    ap.add_argument("--dry-run", action="store_true",
                    help="200 candidates/class, no files written")
    args = ap.parse_args()


    split = dict(SPLIT)   # module-level default; adjusted below
    if args.dry_run:
        args.candidates_per_class = 200
        split = {k: max(1, v // 10) for k, v in split.items()}

    classes = CATSETS[args.catset]
    need = sum(split.values())
    if args.candidates_per_class < need:
        print(f"[FATAL] candidates/class {args.candidates_per_class} < "
              f"needed {need}", file=sys.stderr)
        return 2

    with logged_run(SCRIPT, {"catset": args.catset, "seed": args.seed,
                             "split": split, "dry_run": args.dry_run}):
        t0 = time.time()
        print(f"[1/6] task = {args.catset} {classes}  "
              f"need {need}/class ({', '.join(f'{k}={v}' for k, v in split.items())})",
              flush=True)

        pilot = set(json.loads(
            (p("data") / "manifests" / "pilot_ids.json")
            .read_text(encoding="utf-8"))["ids"])
        # ids consumed by later dev-side experiments (student pilot eval set,
        # teacher pre-evaluation, prompt tuning ...) must also stay out of any
        # formal split, so every recorded dev id file is unioned in here.
        for extra in sorted((p("data") / "manifests").glob("pilot_*_ids.json")):
            payload = json.loads(extra.read_text(encoding="utf-8"))
            ids = payload.get("ids", [])
            pilot |= set(ids)
            print(f"      exclusion source {extra.name}: +{len(ids)} ids",
                  flush=True)
        print(f"      total dev-touched ids excluded from formal split: "
              f"{len(pilot)}", flush=True)
        corpus_counts = Counter()
        buckets = defaultdict(list)
        import csv
        with open(p("data") / "manifests" / "full_index.csv",
                  encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                corpus_counts[row["category"]] += 1
                if row["category"] in classes:
                    buckets[row["category"]].append(row)
        print(f"      pilot_ids excluded: {len(pilot)}   "
              f"corpus per class: "
              f"{ {c: corpus_counts[c] for c in classes} }", flush=True)

        print("[2/6] seeded random candidate sampling (excluding pilot ids) ...",
              flush=True)
        rng = random.Random(args.seed)
        cand = {}
        for c in classes:
            pool = [r for r in buckets[c] if r["sample_id"] not in pilot]
            k = min(args.candidates_per_class, len(pool))
            cand[c] = rng.sample(pool, k)
            print(f"      {c} ({LABEL_EN.get(c)}): pool={len(buckets[c]):,} "
                  f"after_pilot_exclusion={len(pool):,} sampled={k}", flush=True)

        print("[3/6] reading + parsing + cleaning candidates ...", flush=True)
        zf = zipfile.ZipFile(p(CFG["paths"]["raw_zip"]))
        docs: dict[str, list[dict]] = {}
        try:
            for c in classes:
                out = []
                for row in cand[c]:
                    text = read_doc(zf, row)
                    d = parse_document(
                        text,
                        strip_source=bool(CLEAN["strip_source"]),
                        byline_max_len=int(CLEAN["byline_max_len"]),
                        lead_max_chars=int(CLEAN["lead_max_chars"]),
                        head_chars=int(CFG["calibration"]["head_chars"]))
                    if d["is_empty"] or (not d["title"] and not d["body_clean"]):
                        continue
                    out.append({
                        "sample_id": row["sample_id"],
                        "category": c,
                        "category_en": LABEL_EN.get(c, ""),
                        "label_index": classes.index(c),
                        "zip_entry": row["zip_entry"],
                        "zip_read_key": row["zip_read_key"],
                        **d,
                    })
                docs[c] = out
        finally:
            zf.close()
        print(f"      parsed {sum(len(v) for v in docs.values()):,} docs "
              f"({time.time()-t0:.1f}s)", flush=True)

        print("[4/6] exact + near-duplicate grouping ...", flush=True)
        dedup_report = {}
        kept: dict[str, list[dict]] = {}
        for c in classes:
            seen: dict[str, int] = {}
            uniq: list[dict] = []
            exact_groups = 0
            for d in docs[c]:
                key = sha256_text(d["body_clean"] or d["title"])
                if key in seen:
                    exact_groups += 1
                    continue
                seen[key] = 1
                uniq.append(d)
            groups, lstats = near_dup_groups(uniq, args.near_dup_threshold,
                                             args.seed)
            multi = [g for g in groups if len(g) > 1]
            reps = [uniq[g[0]] for g in groups]
            kept[c] = reps
            dedup_report[c] = {
                "parsed": len(docs[c]), "exact_dupes_removed": exact_groups,
                "after_exact": len(uniq),
                "near_dup_groups": len(multi),
                "near_dup_docs_removed": sum(len(g) - 1 for g in multi),
                "final": len(reps), **lstats,
            }
            print(f"      {c}: {dedup_report[c]}", flush=True)

        print("[5/6] stratified split ...", flush=True)
        subsets: dict[str, list[dict]] = {k: [] for k in SHARD_ORDER}
        subsets["reserve"] = []
        short = {}
        for c in classes:
            lst = kept[c]
            if len(lst) < need:
                short[c] = len(lst)
            pos = 0
            assigned = {}
            for name in SHARD_ORDER:
                take = min(split[name], len(lst) - pos)
                assigned[name] = lst[pos:pos + take]
                subsets[name].extend(assigned[name])
                pos += take
            subsets["reserve"].extend(lst[pos:])
            sizes = {n: len(assigned[n]) for n in SHARD_ORDER}
            print(f"      {c}: {sizes}  reserve={len(lst)-pos}", flush=True)
        if short:
            print(f"[FATAL] not enough clean candidates for {short}",
                  file=sys.stderr)
            return 3

        # ---- verbatim passage purge ------------------------------------
        # Whole-document near-duplicate grouping is not enough: two template
        # announcements that differ everywhere except one 200-character
        # paragraph score ~0.6 overall Jaccard, both survive de-duplication,
        # and the pair still leaks the passage verbatim.  A train document that
        # quotes the test set inflates every accuracy number, so such documents
        # are dropped from the NON-TEST side only (the test set is never
        # edited after freezing) and refilled from the reserve pool.
        def _text_of(r):
            return (r.get("title", "") + " " + r.get("body_clean", "")).strip()

        def _test_index(L: int) -> OverlapIndex:
            idx = OverlapIndex(L=L, step=max(L // 3, 1))
            for r in subsets["test"]:
                idx.add(r["sample_id"], _text_of(r))
            return idx

        overlap_sweep: dict[str, int] = {}
        purged: dict[str, list[str]] = {}
        thresholds = sorted(set([int(x) for x in args.overlap_sweep]
                                + [int(args.purge_overlap_chars)]))
        if args.purge_overlap_chars > 0:
            for thr in thresholds:                       # measured BEFORE purge
                idx = _test_index(thr)
                overlap_sweep[str(thr)] = sum(
                    1 for nm in SHARD_ORDER if nm != "test"
                    for r in subsets[nm] if idx.query(_text_of(r)))
            print(f"      verbatim overlap vs test, measured before purge:",
                  flush=True)
            for thr in thresholds:
                print(f"        >= {thr:4d} chars: {overlap_sweep[str(thr)]} "
                      f"non-test documents affected", flush=True)

            idx = _test_index(args.purge_overlap_chars)
            for name in SHARD_ORDER:
                if name == "test":
                    continue
                keep, dropped = [], []
                for r in subsets[name]:
                    (dropped if idx.query(_text_of(r)) else keep).append(r)
                purged[name] = [r["sample_id"] for r in dropped]
                counts = Counter(r["category"] for r in keep)
                for cand in list(subsets["reserve"]):
                    if all(counts[c] >= split[name] for c in classes):
                        break
                    c = cand["category"]
                    if counts[c] >= split[name] or idx.query(_text_of(cand)):
                        continue
                    keep.append(cand)
                    counts[c] += 1
                    subsets["reserve"].remove(cand)
                subsets[name] = keep
                short = {c: counts[c] for c in classes if counts[c] < split[name]}
                assert not short, (name, short)
            print(f"      purged at >= {args.purge_overlap_chars} consecutive "
                  f"chars and refilled from reserve:", flush=True)
            for name in SHARD_ORDER:
                if name == "test":
                    continue
                print(f"        {name:11s} dropped {len(purged[name]):4d} "
                      f"-> now {len(subsets[name]):4d}", flush=True)

            residual = _test_index(args.purge_overlap_chars)
            left = sum(1 for nm in SHARD_ORDER if nm != "test"
                       for r in subsets[nm] if residual.query(_text_of(r)))
            assert left == 0, f"verbatim overlap survives purge: {left}"
            print(f"      residual overlap after purge: 0", flush=True)

        # ---- isolation assertions ----
        ids = {n: {d["sample_id"] for d in rows} for n, rows in subsets.items()}
        overlap = []
        for i, a in enumerate(SHARD_ORDER):
            for b in SHARD_ORDER[i + 1:]:
                if ids[a] & ids[b]:
                    overlap.append((a, b, sorted(ids[a] & ids[b])[:5]))
        test_leak = ids["test"] & pilot
        all_leak = set().union(*ids.values()) & pilot
        assert not overlap, f"subsets overlap: {overlap}"
        assert not test_leak, f"test set intersects pilot_ids: {sorted(test_leak)[:5]}"
        assert not all_leak, "a formal subset intersects pilot_ids"
        for n in SHARD_ORDER:
            assert len(ids[n]) == split[n] * len(classes), \
                (n, len(ids[n]), split[n] * len(classes))
        print("      assertions passed: pairwise disjoint; "
              f"test ∩ pilot = ∅ ({len(test_leak)}); all subsets ∩ pilot = ∅",
              flush=True)

        print("[6/6] writing artefacts ...", flush=True)
        written = {}
        if not args.dry_run:
            from utils.dataio import write_jsonl
            for name in SHARD_ORDER + ["reserve"]:
                rows = subsets[name]
                if name == "reserve":
                    path = out_path("data", "processed", "reserve_ids.txt")
                    path.write_text(
                        "\n".join(r["sample_id"] for r in rows) + "\n",
                        encoding="utf-8")
                    written[name] = str(path.relative_to(ROOT))
                    continue
                if name == "transfer":
                    path = out_path("data", "transfer", "transfer_texts.jsonl")
                    # label deliberately stripped: only M3c may read the labels
                    # NOTE: category_en was originally kept here and leaked the
                    # label through the back door (an English class name is
                    # still a class name).  Only text + provenship identifiers
                    # may live in the unlabeled transfer file.
                    slim = [{k: r[k] for k in
                             ("sample_id", "zip_read_key", "zip_entry",
                              "title", "lead", "body_clean")}
                            for r in rows]
                    write_jsonl(path, slim)
                    lab = out_path("data", "transfer", "transfer_labels.json")
                    lab.write_text(json.dumps({
                        "WARNING": "Ground-truth labels for the transfer set. "
                                   "READ ONLY by experiment M3c (oracle "
                                   "reference). M3a/M3b and the teacher "
                                   "pipeline must never open this file.",
                        "catset": args.catset, "seed": args.seed,
                        "labels": {r["sample_id"]: r["category"] for r in rows},
                    }, ensure_ascii=False, indent=1), encoding="utf-8")
                    written[name] = str(path.relative_to(ROOT))
                    continue
                path = out_path("data", "processed", f"{name}.jsonl")
                slim = [{k: r[k] for k in
                         ("sample_id", "category", "category_en", "label_index",
                          "zip_read_key", "zip_entry", "title", "byline",
                          "lead", "head", "body_clean", "n_title_chars",
                          "n_body_chars_clean", "chars_stripped",
                          "source_markers_head600")}
                        for r in rows]
                write_jsonl(path, slim)
                written[name] = str(path.relative_to(ROOT))

            sums = out_path("data", "manifests", "sha256sums.txt")
            lines = []
            for name in SHARD_ORDER:
                rel = (written[name] if name != "transfer"
                       else "data/transfer/transfer_texts.jsonl")
                if name == "transfer":
                    lines.append(f"{sha256_file(ROOT / rel)}  {rel}")
                    lines.append(f"{sha256_file(out_path('data','transfer','transfer_labels.json'))}"
                                 f"  data/transfer/transfer_labels.json")
                    continue
                lines.append(f"{sha256_file(ROOT / rel)}  {rel}")
            sums.write_text("\n".join(lines) + "\n", encoding="utf-8")

            man = out_path("data", "manifests", "split_v1.json")
            man.write_text(json.dumps({
                "version": "split_v1",
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "task": {"catset": args.catset, "classes": classes,
                         "input_form_default": "title_lead",
                         "provenance": "scripts/task_calibration.py 24-cell "
                                       "matrix; pending final confirmation "
                                       "after the student-model pilot"},
                "seed": args.seed,
                "split_per_class": split,
                "totals": {n: len(subsets[n]) for n in SHARD_ORDER},
                "reserve_docs": len(subsets["reserve"]),
                "sampling": {
                    "corpus_docs_per_class": {c: corpus_counts[c] for c in classes},
                    "candidate_pool_per_class": {c: len(kept[c]) for c in classes},
                    "pilot_ids_excluded": len(pilot),
                    "order": "seeded random permutation (NOT sample_id order: "
                             "file numbers follow crawl/temporal order)",
                    "dedup": dedup_report,
                },
                "verbatim_purge": {
                    "threshold_chars": int(args.purge_overlap_chars),
                    "window_step": max(int(args.purge_overlap_chars) // 3, 1),
                    "overlap_before_purge_by_threshold": overlap_sweep,
                    "dropped_per_subset": {k: len(v) for k, v in purged.items()},
                    "dropped_ids": purged,
                    "residual_overlap_after_purge": 0,
                    "note": "only the non-test side is edited; the frozen test "
                            "set is never modified",
                },
                "isolation": {
                    "pairwise_disjoint": True,
                    "test_intersect_pilot": len(test_leak),
                    "all_subsets_intersect_pilot": len(all_leak),
                    "transfer_labels_isolated_in":
                        "data/transfer/transfer_labels.json (M3c only)",
                    "sha256sums": "data/manifests/sha256sums.txt",
                },
                "class_prior_note": "All subsets are class-balanced by design; "
                                    "the corpus prior "
                                    f"({ {c: corpus_counts[c] for c in classes} }) "
                                    "is deliberately not reproduced.",
                "files": written,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"      {man}")
            print(f"      {sums}")
            for n, rel in written.items():
                print(f"        {n:<11s} {rel}")
        else:
            print("      DRY RUN - no files written", flush=True)

        print(f"[done] {time.time()-t0:.1f}s", flush=True)
        note(SCRIPT, "split complete", catset=args.catset,
             totals={n: len(subsets[n]) for n in SHARD_ORDER},
             dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())