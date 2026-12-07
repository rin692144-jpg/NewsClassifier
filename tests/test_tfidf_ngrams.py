"""Regression test for the silent ngram_range downgrade (see utils/tfidf.py).

Run:  python -m pytest tests -q        (or)   python -X utf8 tests/test_tfidf_ngrams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer

from utils.tfidf import assert_ngrams_active, make_vectorizer, tokenise

DOCS = ["科技 新闻 发布 新 产品", "财经 市场 波动 科技 新闻"]


def test_correct_factory_produces_bigrams():
    vec = make_vectorizer(ngram_min=1, ngram_max=2)
    info = assert_ngrams_active(vec, DOCS, expect_order=2)
    assert info["ngram_orders_present"] == [1, 2], info
    assert "科技 新闻" in vec.vocabulary_


def test_callable_analyzer_is_the_bug_and_is_detected():
    """The buggy form must NOT pass silently."""
    buggy = TfidfVectorizer(analyzer=lambda s: s.split(), ngram_range=(1, 2))
    try:
        assert_ngrams_active(buggy, DOCS, expect_order=2)
    except (AssertionError, UserWarning):
        return                      # correctly caught
    raise AssertionError("regression guard failed: unigram downgrade not detected")


def test_tokenise_is_deterministic_and_space_joined():
    a, b = tokenise("沪深基指大幅低开"), tokenise("沪深基指大幅低开")
    assert a == b and " " in a
    vec = make_vectorizer()
    X = vec.fit_transform([a, b])
    assert X.shape[1] >= 4


def test_unigram_only_mode_still_works():
    vec = make_vectorizer(ngram_min=1, ngram_max=1)
    info = assert_ngrams_active(vec, DOCS, expect_order=1)
    assert info["ngram_orders_present"] == [1]


def test_vectorizer_never_touches_a_callable_analyzer():
    vec = make_vectorizer()
    assert isinstance(vec.analyzer, str), "analyzer must be a string so ngrams apply"
    assert vec.token_pattern == r"\S+"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print("all tests passed" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)