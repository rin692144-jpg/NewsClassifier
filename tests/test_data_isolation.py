"""Tests for the split / de-duplication / test-set isolation contract (V3.0 s3).

Two layers:
  1. unit tests of the near-duplicate grouping machinery, incl. planted dupes
  2. audit tests that re-verify the ACTUAL artefacts on disk, so a regression
     in prepare_dataset.py fails loudly instead of quietly contaminating the
     formal test set

Run:  python -X utf8 tests/test_data_isolation.py
"""
from __future__ import annotations

import hashlib
import json
import re
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_dataset import minhash, near_dup_groups, shingle_codes  # noqa: E402
from utils.tfidf import assert_ngrams_active, make_vectorizer                # noqa: E402

SUBSETS = {
    "train": "data/processed/train.jsonl",
    "valid": "data/processed/valid.jsonl",
    "extra_real": "data/processed/extra_real.jsonl",
    "transfer": "data/transfer/transfer_texts.jsonl",
    "test": "data/processed/test.jsonl",
}
FORMAL = list(SUBSETS)


def _rows(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    return [json.loads(l) for l in
            p.read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------- unit layer
def test_minhash_is_deterministic_for_a_given_seed():
    from scripts.prepare_dataset import _init_perms
    doc = {"body_clean": "沪深基指大幅低开，盘中宽幅震荡下挫，至收盘跌幅均逾三个百分点。" * 6}
    _init_perms(42)
    a = minhash(shingle_codes(doc["body_clean"])[0])
    _init_perms(42)
    b = minhash(shingle_codes(doc["body_clean"])[0])
    assert list(a) == list(b)
    _init_perms(43)
    c = minhash(shingle_codes(doc["body_clean"])[0])
    assert list(a) != list(c), "different seeds must give different permutations"


def test_planted_near_duplicate_is_grouped():
    """Fixtures built from REAL corpus text.

    shingle_codes() windows the first 1200 characters, so the planted edit must
    stay inside that window AND preserve total length; an earlier fixture also
    dropped the tail, which pushed Jaccard to 0.68 and made the (correct)
    algorithm look broken.  Both sides of the threshold are asserted.
    """
    rows = [json.loads(l) for l in
            (ROOT / "data" / "dev" / "dev_pool.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    base = next(r["body_clean"] for r in rows if len(r["body_clean"]) > 1300)
    other = next(r["body_clean"] for r in rows
                 if len(r["body_clean"]) > 1300 and r["category"] != "科技"
                 and r["body_clean"] != base)

    def shingles(t):
        return shingle_codes(t)[1]

    near = base[:400] + "，此处替换了若干措辞。" + base[415:]     # ~15 chars
    far = base[:400] + "。" * 300 + base[700:]                   # ~300 chars
    A, N, F, O = map(shingles, (base, near, far, other))
    jac = lambda X, Y: len(X & Y) / len(X | Y)
    assert jac(A, N) >= 0.95, f"fixture too different: {jac(A, N):.3f}"
    assert jac(A, F) <= 0.75, f"far fixture still too similar: {jac(A, F):.3f}"
    assert jac(A, O) < 0.05, f"unrelated docs too similar: {jac(A, O):.3f}"

    groups, stats = near_dup_groups([{"body_clean": base},
                                     {"body_clean": near},
                                     {"body_clean": far},
                                     {"body_clean": other}],
                                    thr=0.8, seed=42)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 1, 2], f"expected base+near grouped only, got {sizes}"
    assert stats["lsh_candidate_pairs"] >= 1


def test_exact_duplicate_is_grouped():
    t = "央行宣布下调存款准备金率五个基点，市场流动性预期改善。" * 10
    groups, _ = near_dup_groups([{"body_clean": t}, {"body_clean": t}],
                                thr=0.8, seed=42)
    assert [len(g) for g in groups] == [2]


def test_unrelated_documents_are_not_grouped():
    a = {"body_clean": "沪深两市今日放量上涨，金融股领涨，成交额创月度新高。" * 10}
    b = {"body_clean": "火箭队在丰田中心进行了常规训练，姚明参加全部训练项目。" * 10}
    groups, _ = near_dup_groups([a, b], thr=0.8, seed=42)
    assert sorted(len(g) for g in groups) == [1, 1], groups


def test_shingle_codes_are_stable_bytes_and_capped():
    s = "文本" * 5000
    codes, raw = shingle_codes(s, limit=1200, cap=3000)
    assert codes.size <= 3000 and codes.size > 0
    assert all(isinstance(x, bytes) for x in raw)


# ------------------------------------------------- representation guard
def test_tfidf_factory_honours_ngram_range():
    docs = ["科技 新闻 发布 新 产品", "财经 市场 波动 科技 新闻"]
    info = assert_ngrams_active(make_vectorizer(), docs, expect_order=2)
    assert info["ngram_orders_present"] == [1, 2]


# ---------------------------------------------------- artefact audit layer
def test_formal_subsets_exist_and_are_balanced():
    # the transfer set is intentionally label-free, so its class balance has to
    # be verified through the isolated label file instead
    labels = json.loads((ROOT / "data" / "transfer" /
                         "transfer_labels.json").read_text(encoding="utf-8"))["labels"]
    for name, rel in SUBSETS.items():
        rows = _rows(rel)
        assert rows is not None, f"missing {rel} - run scripts/prepare_dataset.py"
        per = {}
        for r in rows:
            cat = r.get("category") or labels[r["sample_id"]]
            per[cat] = per.get(cat, 0) + 1
        assert len(per) == 5, (name, per)
        assert len(set(per.values())) == 1, f"{name} is not class-balanced: {per}"


def test_formal_subsets_are_pairwise_disjoint():
    ids = {n: {r["sample_id"] for r in _rows(rel)} for n, rel in SUBSETS.items()}
    for i, a in enumerate(FORMAL):
        for b in FORMAL[i + 1:]:
            assert not (ids[a] & ids[b]), f"{a} ∩ {b} = {sorted(ids[a] & ids[b])[:5]}"


def test_test_set_is_disjoint_from_every_dev_id_source():
    m = ROOT / "data" / "manifests"
    test_ids = {r["sample_id"] for r in _rows(SUBSETS["test"])}
    for fn in ("pilot_ids.json", "pilot_eval_ids.json"):
        f = m / fn
        if not f.exists():
            continue
        used = set(json.loads(f.read_text(encoding="utf-8"))["ids"])
        assert not (test_ids & used), f"{fn} leaks into test: {sorted(test_ids & used)[:5]}"
    reserve = {x for x in (m.parent / "processed" / "reserve_ids.txt")
               .read_text(encoding="utf-8").splitlines() if x.strip()}
    assert not (test_ids & reserve)


def test_transfer_texts_carry_no_label():
    rows = _rows(SUBSETS["transfer"])
    forbidden = {"category", "label", "label_index", "category_en"}
    for r in rows:
        leaked = forbidden & set(r)
        assert not leaked, f"transfer text row leaks {leaked}"
    lab = json.loads((ROOT / "data" / "transfer" /
                      "transfer_labels.json").read_text(encoding="utf-8"))
    assert set(lab["labels"]) == {r["sample_id"] for r in rows}
    assert "WARNING" in lab["labels"] or "WARNING" in lab


def test_sha256sums_match_the_files_on_disk():
    sums = (ROOT / "data" / "manifests" / "sha256sums.txt").read_text(
        encoding="utf-8")
    checked = 0
    for line in sums.splitlines():
        if not line.strip():
            continue
        digest, rel = line.split()
        path = ROOT / rel.replace("\\", "/")
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == digest, f"hash mismatch for {rel}"
        checked += 1
    assert checked >= 6, checked


def test_runlog_scrubs_every_machine_specific_path_form():
    """Absolute paths have leaked into the public log three separate times.

    Cases covered: the project root, the root as it appears inside a
    JSON-escaped string, the home directory (which carries the account name),
    and an arbitrary other drive prefix.
    """
    from utils.runlog import _scrub, ROOT as _R
    root = str(_R)
    cases = {
        f"{root}\\results\\metrics\\x.csv": None,
        f"{root}/results/x.csv": None,
        f"{root.replace(chr(92), chr(92)*2)}\\\\x": None,
        "C:\\Users\\someone\\AppData\\x.py": None,
        "C:/Users/someone/x": None,
        "D:\\other\\path": None,
    }
    for raw in cases:
        out = _scrub(raw)
        assert "Users" not in out, (raw, out)
        assert "someone" not in out, (raw, out)
        assert not re.match(r"^[A-Za-z]:[\\/]", out), (raw, out)
        if root in raw:
            assert root not in out, (raw, out)
    # nested structures are walked
    nested = {"a": [f"{root}\\x", {"b": "C:\\Users\\u"}]}
    txt = json.dumps(_scrub(nested))
    assert root not in txt and "Users" not in txt, txt


def test_runlog_scrub_is_idempotent_and_file_safe():
    from utils.runlog import LOG_PATH, scrub_file
    n = scrub_file()
    assert n > 0
    blob = LOG_PATH.read_text(encoding="utf-8")
    assert "cxdownload" not in blob
    assert "Users" not in blob
    assert not re.search(r"[A-Za-z]:[\\\\/]{1,2}", blob), \
        re.search(r"[A-Za-z]:[\\\\/]{1,2}[^,]{0,40}", blob).group(0)
    # running it twice must not corrupt anything
    n2 = scrub_file()
    assert n2 == n
    assert LOG_PATH.read_text(encoding="utf-8") == blob

def test_split_manifest_records_the_contract():
    sp = json.loads((ROOT / "data" / "manifests" /
                     "split_v1.json").read_text(encoding="utf-8"))
    iso = sp["isolation"]
    assert iso["pairwise_disjoint"] is True
    assert iso["test_intersect_pilot"] == 0
    assert iso["all_subsets_intersect_pilot"] == 0
    assert "order" in sp["sampling"] and "random" in sp["sampling"]["order"].lower()
    assert sp["sampling"]["pilot_ids_excluded"] > 0
    for c, d in sp["sampling"]["dedup"].items():
        assert d["final"] >= sum(sp["split_per_class"].values()), (c, d)


def test_only_the_accessor_knows_the_oracle_path():
    """No pipeline file may open the oracle except via the guarded accessor.

    The previous version of this test grepped for the substring
    "transfer_labels", which matched the NAME of the labelling script and its
    own docstrings - a false positive that proved nothing about safety.  The
    guarantee now lives in utils.dataio.load_transfer_oracle_labels, so this
    test only has to prove nobody bypasses it.
    """
    import ast as _ast

    def code_strings(path):
        """String literals that are code, excluding every docstring.

        Docstrings are matched by VALUE, not by node identity: an earlier
        revision collected id(node) of the docstring Constant and then tested
        membership while walking again, which silently kept the module
        docstring in the candidate set and flagged the labelling script for
        merely *describing* the oracle path it must not read.
        """
        tree = _ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        docs = set()
        nodes = [tree] + [n for n in _ast.walk(tree)
                          if isinstance(n, (_ast.FunctionDef,
                                            _ast.AsyncFunctionDef,
                                            _ast.ClassDef))]
        for node in nodes:
            d = _ast.get_docstring(node, clean=False)
            if d:
                docs.add(d)
        out = []
        for n in _ast.walk(tree):
            if isinstance(n, _ast.Constant) and isinstance(n.value, str):
                if n.value in docs:
                    continue
                out.append(n.value)
        return out

    bypass = []
    for folder in ("scripts", "training", "models", "llm", "evaluation", "web"):
        for path in (ROOT / folder).glob("*.py"):
            if path.name in ("prepare_dataset.py",        # the writer
                             "run_experiments.py"):        # sanctioned M3c site
                continue
            for lit in code_strings(path):
                if "transfer_labels.json" in lit:
                    bypass.append(f"{folder}/{path.name}: {lit[:60]}")
    assert not bypass, bypass


def test_oracle_accessor_refuses_every_group_but_M3c():
    from utils.dataio import (ORACLE_ACCESS_LOG, OracleAccessError,
                              load_transfer_oracle_labels)
    for g in ("M0", "M1", "M2b", "M2c", "M3a", "M3b", "teacher", "", None):
        try:
            load_transfer_oracle_labels(ROOT, g)
            raise AssertionError(f"accessor allowed group={g!r}")
        except OracleAccessError:
            pass
    labels = load_transfer_oracle_labels(ROOT, "M3c", run_id="unit-test")
    assert isinstance(labels, dict) and len(labels) == 1000, len(labels)
    assert ORACLE_ACCESS_LOG[-1]["caller_group"] == "M3c"
    assert ORACLE_ACCESS_LOG[-1]["run_id"] == "unit-test"

def test_labelling_pipeline_never_imports_the_accessor():
    """scripts/run_teacher_transfer_labels.py must not be able to read the
    oracle at all, so the teacher labels cannot be contaminated by truth."""
    import ast as _ast
    path = ROOT / "scripts" / "run_teacher_transfer_labels.py"
    tree = _ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for n in _ast.walk(tree):
        if isinstance(n, _ast.ImportFrom):
            names |= {a.name for a in n.names}
        elif isinstance(n, _ast.Attribute):
            names.add(n.attr)
    assert "load_transfer_oracle_labels" not in names, sorted(names)
    # and it must not build the oracle path out of components either
    docs = {_ast.get_docstring(tree, clean=False)}
    lit = [n.value for n in _ast.walk(tree)
           if isinstance(n, _ast.Constant) and isinstance(n.value, str)
           and n.value not in docs]
    assert not any("transfer_labels.json" in x for x in lit), lit


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
