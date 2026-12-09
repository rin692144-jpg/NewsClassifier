"""metrics.py -- evaluation, seed aggregation and paired significance tests.

Why paired tests and not two independent confidence intervals
-------------------------------------------------------------
The whole phase-1 calibration argument is that differences smaller than the
sampling interval cannot be resolved.  Two models evaluated on the SAME 2,500
test documents are not independent samples: most documents are classified
alike by both, and only the discordant pairs carry evidence.  Comparing
`acc_A - acc_B` against each model's own binomial CI therefore overstates the
noise, while a naive paired t-test on per-document 0/1 correctness is also
wrong.  McNemar's exact test on the discordant counts is the right tool, and
`delta Macro-F1` needs a paired bootstrap because it is not a mean of
per-document indicators.

Everything here is pure functions over arrays so the results are reproducible
from stored per-sample predictions, without retraining.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

EPS = 1e-12


def classification_report_dict(y_true, y_pred, labels) -> dict:
    """Accuracy, macro P/R/F1, per-class F1 and the confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per = f1_score(y_true, y_pred, average=None, labels=range(len(labels)))
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(_macro_pr(y_true, y_pred,
                                                 len(labels))[0]), 4),
        "macro_recall": round(float(_macro_pr(y_true, y_pred, len(labels))[1]), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class_f1": {labels[i]: round(float(per[i]), 4)
                         for i in range(len(labels))},
        "confusion": {labels[r]: [int(v) for v in row]
                      for r, row in enumerate(confusion_matrix(
                          y_true, y_pred, labels=range(len(labels))))},
    }


def _macro_pr(y_true, y_pred, n_labels):
    prec, rec = [], []
    cm = confusion_matrix(y_true, y_pred, labels=range(n_labels))
    for i in range(n_labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec.append(tp / (tp + fp) if (tp + fp) else 0.0)
        rec.append(tp / (tp + fn) if (tp + fn) else 0.0)
    return float(np.mean(prec)), float(np.mean(rec))


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a binomial proportion; better than the normal
    approximation near 0/1 and never leaves [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    ph = successes / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * math.sqrt((ph * (1 - ph) + z * z / (4 * n)) / n)
    return (round(max(0.0, (c - h) / d), 4), round(min(1.0, (c + h) / d), 4))


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant pairs.

    b = A wrong & B right, c = A right & B wrong.  Under the null the split of
    b+c discordances is binomial(1/2), so the two-sided p-value is exact and
    valid even for small discordance counts, unlike the chi-square form.
    """
    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    b = int(np.sum(~a_ok & b_ok))     # B better
    c = int(np.sum(a_ok & ~b_ok))     # A better
    n = b + c
    if n == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(b, c), n, 0.5,
                                  alternative="two-sided").pvalue)
    acc_a = float(a_ok.mean())
    acc_b = float(b_ok.mean())
    return {
        "n": int(len(y_true)),
        "b_b_better": b, "c_a_better": c, "discordant": n,
        "concordant": int(len(y_true) - n),
        "accuracy_a": round(acc_a, 4), "accuracy_b": round(acc_b, 4),
        "delta_accuracy": round(acc_b - acc_a, 4),
        "p_value": round(p, 6),
        "test": "exact binomial on discordant pairs (McNemar)",
        "interpretation_limit": (
            "tests the correctness difference only; it does NOT establish that "
            "Macro-F1 differs, which needs the paired bootstrap"),
    }


def paired_bootstrap_delta(y_true, pred_a, pred_b, n_boot: int = 2000,
                           seed: int = 42) -> dict:
    """Paired bootstrap CI for Macro-F1(B) - Macro-F1(A).

    Resampling document indices keeps the pairing: both models are scored on
    the same resampled multiset every time.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)
    if n == 0:
        return {"delta_macro_f1": None}
    labels = sorted(set(y_true.tolist()) | set(pred_a.tolist())
                    | set(pred_b.tolist()))
    idx = np.arange(n)
    f1 = lambda yt, yp: float(f1_score(yt, yp, average="macro",
                                       labels=labels, zero_division=0))
    point = f1(y_true, pred_b) - f1(y_true, pred_a)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        s = rng.choice(idx, size=n, replace=True)
        deltas[i] = f1(y_true[s], pred_b[s]) - f1(y_true[s], pred_a[s])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_macro_f1": round(float(point), 4),
        "boot_mean": round(float(deltas.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_boot": n_boot,
        "seed": seed,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "note": "paired: the same document indices are resampled for both "
                "models in every replicate",
    }


def aggregate_seeds(runs: list[dict], key: str = "macro_f1") -> dict:
    """mean / std / min / max over seeds for one metric."""
    v = np.array([float(r[key]) for r in runs if r.get(key) is not None])
    if v.size == 0:
        return {"mean": None, "std": None, "n_seeds": 0}
    return {"mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4) if v.size > 1 else 0.0,
            "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4),
            "n_seeds": int(v.size),
            "values": [round(float(x), 4) for x in v]}


def selection_noise(history: list[dict], top_k: int = 5) -> dict:
    """How noisy validation-based model selection is.

    Reports the spread of validation Macro-F1 over the best top_k epochs, which
    is what makes the seed-to-seed variance in the pilot what it was.
    """
    vf = [h["val_macro_f1"] for h in history]
    if len(vf) < 2:
        return {"n_epochs": len(vf)}
    tail = sorted(vf, reverse=True)[:top_k]
    return {"n_epochs": len(vf),
            "best_val_macro_f1": round(max(vf), 4),
            "spread_over_top5": round(max(tail) - min(tail), 4),
            "std_over_top5": round(float(np.std(tail, ddof=1)), 4)
            if len(tail) > 1 else 0.0,
            "argmax_epoch": int(np.argmax(vf))}