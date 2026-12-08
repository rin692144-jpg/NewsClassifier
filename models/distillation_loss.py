"""Losses for the three supervision regimes (V3.0 s5.2).

  L_hard   cross entropy on labelled documents (real + accepted synthetic)
  L_pseudo cross entropy on teacher argmax labels for the transfer set  (M3a)
  L_soft   KL between the teacher distribution and the student          (M3b)

Hinton-style temperature distillation is only used when genuine teacher
logits exist.  Here the teacher is an API model that verbalises a probability
vector, so L_soft is a distribution-matching KL on those verbalised
probabilities and `temperature_distillation` stays False in every artefact.
Claiming temperature distillation without logits would be a false method
description.

Losses are computed per sample and combined with a mask, because a batch mixes
labelled and transfer documents:

    L = mean_i [ w_i * ( (1-a) * CE_i + a * lam * KL_i ) ]

where w_i is 0 for unlabelled rows in the CE term and 1 only for transfer rows
in the KL term.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100


def soft_targets(probs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-sharpen a probability vector (renormalised).

    Only meaningful for genuine logits; for verbalised probabilities the
    caller keeps temperature at 1.0 and this reduces to the identity.
    """
    if temperature == 1.0:
        return probs
    p = probs.clamp_min(1e-12)
    logits = p.log() / temperature
    return F.softmax(logits, dim=1)


def combined_loss(logits: torch.Tensor,
                  hard_labels: torch.Tensor,
                  teacher_probs: torch.Tensor | None,
                  transfer_mask: torch.Tensor,
                  lam: float = 1.0,
                  alpha: float = 0.5,
                  temperature: float = 1.0,
                  kl_weight_scale: float = 1.0):
    """Return (loss, dict of components).

    logits          (B, C) student logits
    hard_labels     (B,)   int labels, IGNORE for transfer-only rows
    teacher_probs   (B, C) teacher distribution, or None for M3a
    transfer_mask   (B,)   bool, True for transfer-set rows
    """
    if not (logits.shape[0] == hard_labels.shape[0] == transfer_mask.shape[0]):
        raise ValueError(
            f"batch size mismatch: logits={tuple(logits.shape)}, "
            f"hard_labels={tuple(hard_labels.shape)}, "
            f"transfer_mask={tuple(transfer_mask.shape)}")
    if teacher_probs is not None and teacher_probs.shape != logits.shape:
        raise ValueError(
            f"teacher_probs must match logits: "
            f"{tuple(teacher_probs.shape)} vs {tuple(logits.shape)}")
    ce_all = F.cross_entropy(logits, hard_labels, reduction="none")
    labelled = hard_labels != IGNORE
    ce = ce_all[labelled].mean() if labelled.any() else logits.new_zeros(())

    parts = {"ce": float(ce.item())}
    if teacher_probs is not None and transfer_mask.any():
        sub = logits[transfer_mask]
        q = soft_targets(teacher_probs[transfer_mask].to(sub.dtype), temperature)
        logp = F.log_softmax(sub, dim=1)
        # forward KL(q || p): mean-seeking, the KD direction used when the
        # teacher distribution is the reference
        kl = F.kl_div(logp, q, reduction="batchmean")
        kl = kl * (temperature ** 2) * kl_weight_scale
        parts["kl"] = float(kl.item())
        loss = (1 - alpha) * ce + alpha * lam * kl
    elif transfer_mask.any():
        # M3a: transfer rows carry a pseudo hard label, already inside `ce`
        parts["kl"] = 0.0
        loss = ce
    else:
        parts["kl"] = 0.0
        loss = ce
    parts["loss"] = float(loss.item())
    return loss, parts


def entropy(probs: torch.Tensor) -> torch.Tensor:
    p = probs.clamp_min(1e-12)
    return -(p * p.log2()).sum(dim=1)