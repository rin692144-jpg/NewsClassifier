"""Tokenisation + id encoding for the char-level and word-level models.

Both encoders share the same truncation/padding contract so the two
representations differ ONLY in granularity.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Encoder:
    name: str
    vocab: dict[str, int]
    max_len: int

    def encode(self, text: str) -> tuple[list[int], int]:
        raise NotImplementedError

    def encode_batch(self, texts: list[str]):
        import torch
        ids, lens, trunc = [], [], 0
        for t in texts:
            seq, n_raw = self.encode(t)
            trunc += int(n_raw > self.max_len)
            lens.append(n_raw)
            ids.append(seq)
        return torch.tensor(ids, dtype=torch.long), lens, trunc

    def oov_rate(self, text: str) -> float:
        toks = self.tokenize(text)
        if not toks:
            return 0.0
        return sum(1 for t in toks if t not in self.vocab) / len(toks)

    def tokenize(self, text: str) -> list[str]:
        raise NotImplementedError


class CharEncoder(Encoder):
    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def encode(self, text: str) -> tuple[list[int], int]:
        toks = self.tokenize(text)
        ids = [self.vocab.get(c, self.vocab["<UNK>"]) for c in toks[: self.max_len]]
        pad = self.max_len - len(ids)
        return ids + [self.vocab["<PAD>"]] * pad, len(toks)


class WordEncoder(Encoder):
    def tokenize(self, text: str) -> list[str]:
        import jieba
        return [t for t in jieba.cut(text) if t.strip()]

    def encode(self, text: str) -> tuple[list[int], int]:
        toks = self.tokenize(text)
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in toks[: self.max_len]]
        pad = self.max_len - len(ids)
        return ids + [self.vocab["<PAD>"]] * pad, len(toks)


def make_encoder(kind: str, vocab: dict, max_len: int) -> Encoder:
    if kind == "char":
        return CharEncoder("char", vocab, max_len)
    if kind == "word":
        return WordEncoder("word", vocab, max_len)
    raise ValueError(kind)