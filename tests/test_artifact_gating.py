"""Tests that non-publishable runs can never surface as results.

A smoke run writes exactly the same files as a formal run.  These tests build
a temporary artefact tree and assert the reader refuses the smoke variant, so
the guarantee does not depend on remembering to delete files.

Run:  python -X utf8 tests/test_artifact_gating.py
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.artifacts import Artifacts          # noqa: E402

GROUPS = ["M0", "M1", "M2a", "M2b_eq", "M2b", "M2c", "M3a",
          "M3b", "M3c"]


def _tree(tmp: Path, publishable: bool) -> None:
    m = tmp / "results" / "metrics"
    m.mkdir(parents=True, exist_ok=True)
    with open(m / "experiments.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "seed", "n_train", "accuracy", "macro_f1",
                    "per_class_f1", "params", "val_macro_f1", "best_epoch",
                    "train_sec", "sources", "smoke"])
        for g in GROUPS:
            w.writerow([g, 42, 250, 0.9911, 0.9922, "0.9|0.9|0.9|0.9|0.9",
                        788741, 0.95, 40, 12.0, "{}", not publishable])
    (m / "summary.json").write_text(json.dumps({
        "smoke": not publishable, "publishable": publishable,
        "seeds": [42], "test_n": 2500, "comparisons": [],
    }), encoding="utf-8")


def test_smoke_metrics_are_refused():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _tree(tmp, publishable=False)
        c = Artifacts(tmp).comparison()
        assert c["available"] is False, c
        assert "smoke" in c["note"].lower(), c["note"]
        # and no fabricated number may leak through
        assert all(r["accuracy"] is None and r["macro_f1"] is None
                   for r in c["results"]), c["results"]
        assert c["curves"] == {} and c["matrices"] == {}


def test_formal_metrics_are_aggregated():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _tree(tmp, publishable=True)
        c = Artifacts(tmp).comparison()
        assert c["available"] is True
        assert len(c["results"]) == len(GROUPS)
        m1 = next(r for r in c["results"] if r["id"] == "M1")
        assert m1["accuracy"] == 0.9911 and m1["macro_f1"] == 0.9922, m1
        assert m1["params"] == 788741 and m1["runs"] == 1
        assert m1["n"] == 250


def test_missing_metrics_directory_is_not_an_error():
    with tempfile.TemporaryDirectory() as td:
        c = Artifacts(Path(td)).comparison()
        assert c["available"] is False
        assert "not run yet" in c["note"]
        assert len(c["results"]) == len(GROUPS)


def test_mock_augmentation_run_is_flagged():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a = tmp / "results" / "augmentation"
        a.mkdir(parents=True)
        (a / "trial_summary.json").write_text(json.dumps({
            "run_mode": "mock", "publishable": False,
            "notice": "MOCK RUN", "generation": {"era": {
                "n_requested": 10, "n_returned": 10, "n_accepted": 9,
                "acceptance_rate": 0.9, "reason_histogram": {},
                "flag_histogram_on_accepted": {},
                "per_class_accepted": {}, "provenance": {}}},
            "domain_gap": {}, "teacher": {},
        }), encoding="utf-8")
        got = Artifacts(tmp).augmentation()
        assert got["available"] is True
        assert got["publishable"] is False
        assert "MOCK" in got["notice"]


def test_real_repo_state_is_consistent():
    """The committed artefacts must not contain a smoke metrics tree."""
    s = ROOT / "results" / "metrics" / "summary.json"
    if s.exists():
        assert json.loads(s.read_text(encoding="utf-8")).get("publishable"), \
            "results/metrics/summary.json exists but is not publishable"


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