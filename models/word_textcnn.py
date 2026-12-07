"""Word-level TextCNN factory - the V1.0 configuration, kept for comparison."""
from __future__ import annotations

from models.textcnn import TextCNN
from utils.encoder import WordEncoder, make_encoder


def build(vocab: dict, num_classes: int, hp: dict) -> tuple[TextCNN, WordEncoder]:
    enc = make_encoder("word", vocab, int(hp["max_len"]))
    return TextCNN(len(vocab), num_classes, embed_dim=int(hp["embed_dim"]),
                    kernel_sizes=tuple(hp["kernel_sizes"]),
                    num_filters=int(hp["num_filters"]),
                    dropout=float(hp["dropout"])), enc