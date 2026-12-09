"""Shared training loops.

Two entry points over one budget:

  fit          plain cross entropy (M0 reference is SVM, M1/M2b/M2c/M3c use
               hard labels only)
  fit_distill  hard cross entropy plus an optional KL term over the transfer
               rows (M3a hard pseudo-labels, M3b teacher soft labels)

Both use the identical optimiser family, batch size, epoch ceiling, patience
and selection metric (validation Macro-F1), so a difference between groups is
a difference in data or supervision and never in training budget.  Selection
reads the validation subset only; the frozen test set is touched exclusively
by the evaluation step in run_experiments.py.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

IGNORE = -100


def _batches(n: int, bs: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def evaluate_macro_f1(model, X: torch.Tensor, y: np.ndarray,
                      bs: int = 256) -> tuple[float, np.ndarray]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i + bs]).argmax(1).numpy())
    pred = np.concatenate(preds) if preds else np.array([], dtype=int)
    return float(f1_score(y, pred, average="macro")), pred


def _run_loop(model, X_train, y_train_t, X_val, y_val, hp, seed, log,
              loss_fn):
    """Common epoch loop; `loss_fn(batch_idx) -> (loss, components)`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]))
    bs = int(hp["batch_size"])
    best_f1, best_state, best_epoch, hist = -1.0, None, -1, []
    patience, since = int(hp["patience"]), 0
    t0 = time.time()

    for epoch in range(int(hp["max_epochs"])):
        model.train()
        tot = 0.0
        for b in _batches(len(X_train), bs, rng):
            opt.zero_grad()
            loss, _ = loss_fn(b)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
        vf1, _ = evaluate_macro_f1(model, X_val, y_val)
        hist.append({"epoch": epoch,
                     "train_loss": round(tot / max(len(X_train), 1), 4),
                     "val_macro_f1": round(vf1, 4)})
        if vf1 > best_f1 + 1e-6:
            best_f1, best_epoch, since = vf1, epoch, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                log(f"        early stop @epoch {epoch} "
                    f"(best val macro-F1 {best_f1:.4f} @ {best_epoch})")
                break
    if best_state:
        model.load_state_dict(best_state)
    return {"best_val_macro_f1": best_f1, "best_epoch": best_epoch,
            "history": hist, "train_sec": round(time.time() - t0, 1)}


def fit(model, enc, train_rows, texts_train, y_train, X_val, y_val,
        hp: dict, seed: int, log=print):
    """Plain hard-label training."""
    X_train = enc.encode_batch(list(texts_train))[0]
    y_train_t = torch.tensor(np.asarray(y_train, dtype=int), dtype=torch.long)

    def loss_fn(b):
        logits = model(X_train[b])
        l = F.cross_entropy(logits, y_train_t[b])
        return l, {"ce": float(l.item()), "loss": float(l.item())}

    return _run_loop(model, X_train, y_train_t, X_val, y_val, hp, seed, log,
                     loss_fn)


def fit_distill(model, enc, texts_train, y_train, X_val, y_val,
                teacher_probs, transfer_mask, hp: dict, seed: int, log=print):
    """Hard cross entropy plus KL over the transfer rows.

    `y_train` uses IGNORE (-100) for transfer rows that carry no hard label,
    so M3b (soft only) trains those documents purely through the KL term,
    while M3a (teacher argmax) and M3c (true labels) give them a hard label and
    pass teacher_probs=None.
    """
    from models.distillation_loss import combined_loss

    X_train = enc.encode_batch(list(texts_train))[0]
    y_train_t = torch.tensor(np.asarray(y_train, dtype=int), dtype=torch.long)
    tp = (None if teacher_probs is None
          else torch.tensor(np.asarray(teacher_probs, dtype=np.float32)))
    mask = torch.tensor(np.asarray(transfer_mask, dtype=bool))
    lam = float(hp.get("distill_lambda", 1.0))
    alpha = float(hp.get("distill_alpha", 0.5))
    temperature = float(hp.get("distill_temperature", 1.0))

    def loss_fn(b):
        logits = model(X_train[b])
        sub_tp = tp[b] if tp is not None else None
        return combined_loss(logits, y_train_t[b], sub_tp, mask[b],
                             lam=lam, alpha=alpha, temperature=temperature)

    return _run_loop(model, X_train, y_train_t, X_val, y_val, hp, seed, log,
                     loss_fn)