"""Shared TextCNN used by every core experiment (V3.0 s5.4).

Input  : (B, L) integer token ids, 0 == <PAD>
Output : (B, C) logits

Embedding -> parallel Conv1d over multiple kernel sizes -> global max
pooling -> concat -> dropout -> linear.  Kept deliberately small so the
deployed artefact stays in the million-parameter range.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 128,
                 kernel_sizes: tuple[int, ...] = (2, 3, 4, 5),
                 num_filters: int = 128, dropout: float = 0.3,
                 padding_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self.hyper = {"vocab_size": vocab_size, "num_classes": num_classes,
                      "embed_dim": embed_dim, "kernel_sizes": kernel_sizes,
                      "num_filters": num_filters, "dropout": dropout}

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids).transpose(1, 2)
        x = [F.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.dropout(torch.cat(x, dim=1)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())