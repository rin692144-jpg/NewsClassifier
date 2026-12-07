"""Char-level TextCNN factory (V3.0 s5.1 - the preferred student model)."""
from __future__ import annotations

from models.textcnn import TextCNN
from utils.encoder import CharEncoder, make_encoder


def build(vocab: dict, num_classes: int, hp: dict) -> tuple[TextCNN, CharEncoder]:
    enc = make_encoder("char", vocab, int(hp["max_len"]))
    return TextCNN(len(vocab), num_classes, embed_dim=int(hp["embed_dim"]),
                    kernel_sizes=tuple(hp["kernel_sizes"]),
                    num_filters=int(hp["num_filters"]),
                    dropout=float(hp["dropout"])), enc