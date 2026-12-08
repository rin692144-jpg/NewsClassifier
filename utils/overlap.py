"""Verbatim passage-overlap detection between text collections.

Whole-document near-duplicate scoring (MinHash + Jaccard over the first 1200
characters) does NOT catch two documents that share one long verbatim passage
but differ elsewhere - which is exactly what template news produces: two
university announcements identical except for a name and a date score ~0.6
overall Jaccard, get both kept, and still leak 200 characters verbatim.

This module indexes fixed-length windows so an overlap is reported as
"these two documents share >= L consecutive characters", independent of how
different the rest of the documents are.  llm/client.py's prompt guard and
scripts/audit_split_overlap.py both use it, so the online guard and the
offline audit cannot disagree.
"""
from __future__ import annotations

import hashlib
import re


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


class OverlapIndex:
    """Hash index of L-length windows sampled every `step` characters."""

    def __init__(self, L: int = 60, step: int = 20):
        self.L, self.step = L, step
        self.table: dict[bytes, list[tuple[str, int]]] = {}
        self.n_docs = 0

    def _windows(self, t: str):
        for i in range(0, max(len(t) - self.L + 1, 0), self.step):
            yield i, t[i:i + self.L]

    def add(self, doc_id: str, text: str) -> None:
        t = _norm(text)
        if not t:
            return
        self.n_docs += 1
        for i, w in self._windows(t):
            self.table.setdefault(hashlib.blake2b(
                w.encode("utf-8"), digest_size=8).digest(), []).append(
                (doc_id, i))

    def query(self, text: str) -> list[dict]:
        """Return per-document best verbatim overlap with this text."""
        t = _norm(text)
        best: dict[str, int] = {}
        if len(t) < self.L:
            return []
        for _i, w in self._windows(t):
            for doc_id, pos in self.table.get(hashlib.blake2b(
                    w.encode("utf-8"), digest_size=8).digest(), ()):
                # consecutive windows step by `step`, so a run of k hits means
                # at least L + (k-1)*step shared characters
                run = best.get(doc_id, 0)
                best[doc_id] = run + 1
        return sorted(({"overlap_doc": d,
                        "window_hits": n,
                        "min_shared_chars": self.L + (n - 1) * self.step}
                       for d, n in best.items()),
                      key=lambda x: -x["window_hits"])


def build_index(rows, text_of, doc_of, L: int = 60, step: int = 20) -> OverlapIndex:
    idx = OverlapIndex(L=L, step=step)
    for r in rows:
        idx.add(doc_of(r), text_of(r))
    return idx