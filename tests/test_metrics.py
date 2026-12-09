"""Tests for evaluation/metrics.py - the statistics the whole report rests on.

Run:  python -X utf8 tests/test_metrics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import (aggregate_seeds, classification_report_dict,
                                mcnemar_exact, paired_bootstrap_delta,
                                selection_noise, wilson_ci)

L = ["a", "b", "c"]


def test_classification_report_matches_sklearn_definitions():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 2])
    r = classification_report_dict(y, p, L)
    assert r["n"] == 6
    assert abs(r["accuracy"] - 5 / 6) < 1e-4, r
    # class a: P=1, R=0.5 ; class b: P=2/3, R=1 ; class c: P=1, R=1
    assert abs(r["macro_precision"] - (1 + 2 / 3 + 1) / 3) < 1e-4
    assert abs(r["macro_recall"] - (0.5 + 1 + 1) / 3) < 1e-4
    assert r["confusion"]["a"] == [1, 1, 0]
    assert set(r["per_class_f1"]) == {"a", "b", "c"}


def test_perfect_and_worst_predictions():
    y = np.array([0, 1, 2, 0])
    assert classification_report_dict(y, y, L)["macro_f1"] == 1.0
    worst = np.array([1, 2, 0, 1])
    r = classification_report_dict(y, worst, L)
    assert r["accuracy"] < 0.3 and r["macro_f1"] < 0.4, r


def test_wilson_ci_bounds_and_monotonicity():
    lo, hi = wilson_ci(50, 100)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    assert (hi - lo) > 0.05
    # extreme proportions must stay inside [0,1], unlike the normal approx
    lo2, hi2 = wilson_ci(100, 100)
    assert hi2 <= 1.0 and lo2 > 0.9, (lo2, hi2)
    # more data => narrower interval
    assert (hi - lo) > (wilson_ci(500, 1000)[1] - wilson_ci(500, 1000)[0])
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_mcnemar_uses_only_discordant_pairs():
    y = np.array([0] * 100)
    a = np.array([0] * 60 + [1] * 40)
    b = np.array([0] * 60 + [1] * 40)
    same = mcnemar_exact(y, a, b)
    assert same["discordant"] == 0 and same["p_value"] == 1.0

    # 30 documents where B is right and A wrong, 10 the other way
    a2 = np.array([0] * 60 + [1] * 30 + [0] * 10)
    b2 = np.array([0] * 90 + [1] * 10)
    r = mcnemar_exact(y, a2, b2)
    assert r["b_b_better"] == 30 and r["c_a_better"] == 10, r
    assert r["concordant"] == 60
    assert abs(r["delta_accuracy"] - 0.20) < 1e-6, r
    assert 0 < r["p_value"] < 0.01, r
    assert "does NOT establish" in r["interpretation_limit"]


def test_mcnemar_exact_is_conservative_for_small_discordance():
    y = np.array([0, 0, 0, 0, 0, 0])
    a = np.array([0, 0, 0, 1, 1, 1])
    b = np.array([1, 1, 1, 0, 0, 0])
    r = mcnemar_exact(y, a, b)
    assert r["b_b_better"] == 3 and r["c_a_better"] == 3
    # perfectly balanced discordance cannot be significant
    assert r["p_value"] == 1.0 or abs(r["p_value"] - 1.0) < 1e-9, r


def test_paired_bootstrap_recovers_a_known_shift():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=600)
    a = y.copy()
    b = y.copy()
    flip = rng.choice(600, size=60, replace=False)
    a[flip] = (y[flip] + 1) % 3          # A is worse by a known margin
    r = paired_bootstrap_delta(y, a, b, n_boot=400, seed=7)
    assert r["delta_macro_f1"] > 0
    assert r["ci95_low"] > 0, r          # CI must exclude zero
    assert r["excludes_zero"] is True
    assert abs(r["boot_mean"] - r["delta_macro_f1"]) < 0.03, r


def test_paired_bootstrap_of_identical_models_has_zero_delta():
    y = np.array([0, 1, 2, 0, 1, 2] * 30)
    p = np.array([0, 1, 1, 0, 2, 2] * 30)
    r = paired_bootstrap_delta(y, p, p, n_boot=200, seed=3)
    assert r["delta_macro_f1"] == 0.0
    assert r["ci95_low"] == 0.0 and r["ci95_high"] == 0.0, r
    assert r["excludes_zero"] is False


def test_aggregate_seeds():
    runs = [{"macro_f1": 0.86}, {"macro_f1": 0.88}, {"macro_f1": 0.84},
            {"macro_f1": None}]
    a = aggregate_seeds(runs)
    assert a["n_seeds"] == 3, a
    assert abs(a["mean"] - 0.86) < 1e-9
    assert abs(a["std"] - float(np.std([.86, .88, .84], ddof=1))) < 1e-6
    assert a["min"] == 0.84 and a["max"] == 0.88
    assert aggregate_seeds([])["mean"] is None


def test_selection_noise_reports_top_epoch_spread():
    hist = [{"val_macro_f1": v} for v in
            [0.5, 0.7, 0.8, 0.84, 0.85, 0.845, 0.83, 0.86, 0.82, 0.855]]
    r = selection_noise(hist, top_k=5)
    assert r["n_epochs"] == 10
    assert r["best_val_macro_f1"] == 0.86
    # top-5 validation scores are .86 .855 .85 .845 .84 -> spread .02
    assert abs(r["spread_over_top5"] - (0.86 - 0.84)) < 1e-9, r
    assert r["argmax_epoch"] == 7, r
    assert selection_noise([{"val_macro_f1": 0.5}])["n_epochs"] == 1


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in fns:
        try:
            fn(); print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad += 1; print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)