"""Generic TextCNN trainer with validation-based early stopping.

Identical budget for every representation/seed: same optimiser, same batch
size, same epoch ceiling, same patience, same selection metric
(validation Macro-F1).  Checkpoints are chosen on `valid` only.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def _batches(n: int, bs: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def evaluate_macro_f1(model, X: torch.Tensor, y: np.ndarray, bs: int = 256) -> tuple[float, np.ndarray]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i + bs]).argmax(1).numpy())
    pred = np.concatenate(preds) if preds else np.array([], dtype=int)
    return float(f1_score(y, pred, average="macro")), pred


def fit(model, enc, train_rows, texts_train, y_train,
        X_val, y_val, hp: dict, seed: int, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    X_train = enc.encode_batch(texts_train)[0]
    y_train_t = torch.tensor(y_train, dtype=torch.long)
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
            loss = F.cross_entropy(model(X_train[b]), y_train_t[b])
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
        vf1, _ = evaluate_macro_f1(model, X_val, y_val)
        hist.append({"epoch": epoch, "train_loss": round(tot / len(X_train), 4),
                     "val_macro_f1": round(vf1, 4)})
        if vf1 > best_f1 + 1e-6:
            best_f1, best_epoch, since = vf1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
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