r"""Single source of truth for the TF-IDF representation.

WHY THIS FILE EXISTS
--------------------
`TfidfVectorizer(analyzer=<callable>, ngram_range=(1, 2))` silently IGNORES
ngram_range: scikit-learn emits
``UserWarning: The parameter 'ngram_range' will not be used since 'analyzer'
is callable`` and produces UNIGRAMS ONLY.  Every accuracy number then looks
plausible but is measured on a different representation than documented.
This actually happened in the V3 pipeline (24-cell calibration + shortcut
diagnosis + the SVM reference row of the student pilot).

The correct form is `analyzer="word", token_pattern=r"\S+"` applied to text
that has already been jieba-tokenised and joined by single spaces.  With that
form ngram_range is honoured (verified by tests/test_tfidf_ngrams.py).

Use `tokenise()` to prepare text and `make_vectorizer()` to build the vectoriser;
never construct a TfidfVectorizer inline in an experiment script.
"""
from __future__ import annotations

import warnings

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

_NGRAM_CACHE: dict[tuple[int, int, int], list[set[str]]] = {}


def tokenise(text) -> str:
    """jieba word segmentation, joined by single spaces (idempotent-ish).

    Raises TypeError on a sequence argument: passing a list of documents here
    silently produced garbage features in an earlier revision, because jieba
    received a list and the result was a string of joined tokens per document.
    """
    import jieba
    if isinstance(text, (list, tuple, np.ndarray)):
        raise TypeError(
            "tokenise() takes ONE string; use tokenise_many() for a sequence "
            f"(got {type(text).__name__} of length {len(text)})")
    return " ".join(jieba.cut(text))


def tokenise_many(texts) -> list[str]:
    import jieba
    return [" ".join(jieba.cut(t)) for t in texts]


def make_vectorizer(max_features: int = 50000, ngram_min: int = 1,
                    ngram_max: int = 2, binary: bool = False,
                    sublinear: bool = True,
                    lowercase: bool = False) -> TfidfVectorizer:
    """TF-IDF over pre-tokenised text that HONOURS ngram_range.

    ``lowercase=False`` by default: the TextCNN receives the raw cleaned text,
    so a TF-IDF baseline that silently lower-cased Latin/digits would be
    measured on a different normalisation and the comparison would not be
    apples-to-apples.
    """
    if not (1 <= ngram_min <= ngram_max):
        raise ValueError("invalid ngram range")
    return TfidfVectorizer(
        analyzer="word",                 # string, NOT callable -> ngrams apply
        token_pattern=r"\S+",            # input is already whitespace-joined
        lowercase=bool(lowercase),
        ngram_range=(ngram_min, ngram_max),
        max_features=max_features,
        sublinear_tf=bool(sublinear and not binary),
        binary=bool(binary),
    )


def assert_ngrams_active(vectorizer: TfidfVectorizer, docs, expect_order: int):
    """Fail loudly if the fitted vocabulary does not contain expect-order grams.

    Guards against the silent unigram downgrade.  Raises AssertionError, and
    also escalates scikit-learn's ngram_range UserWarning into an error.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        X = vectorizer.fit_transform(docs)
    vocab = vectorizer.vocabulary_
    orders = {len(g.split()) for g in vocab}
    if expect_order > 1 and expect_order not in orders:
        raise AssertionError(
            f"ngram_range silently ignored: fitted vocabulary contains only "
            f"orders {sorted(orders)} but order {expect_order} was requested. "
            f"Use utils.tfidf.make_vectorizer() (analyzer='word', "
            f"token_pattern=r'\\S+') instead of a callable analyzer.")
    return {"n_features": int(X.shape[1]), "ngram_orders_present": sorted(orders)}