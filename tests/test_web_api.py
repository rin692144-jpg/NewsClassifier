"""Tests for the Flask backend and for the anti-fabrication guarantees.

These are the checks that matter for a course demo: an unfinished experiment
must render as "待测", never as a plausible number, and no response may leak a
credential or a local path.

Run:  python -X utf8 tests/test_web_api.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pytest
except ImportError:              # the file must also run standalone
    class _Skip(Exception):
        pass

    class _Shim:
        skip = staticmethod(lambda *a, **k: (_ for _ in ()).throw(_Skip()))
        fixture = staticmethod(lambda *a, **k: (lambda f: f))
        class Raises:
            def __init__(self, *a, **k):
                pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    pytest = _Shim()
    Skip = _Skip

from web.app import app                            # noqa: E402

PANELS = ("dataset", "augmentation", "teacher", "comparison", "deployment")


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def _get(c, path):
    r = c.get(path)
    return r.status_code, (r.get_json() if r.mimetype == "application/json"
                           else r.get_data())


def test_pages_and_assets_served(client):
    for p in ("/", "/index.html", "/classify.html", "/dataset.html",
              "/comparison.html", "/deployment.html"):
        assert client.get(p).status_code == 200, p
    for a in ("/static/js/app.js", "/static/js/demo-data.js",
              "/static/css/style.css", "/static/js/config.js"):
        assert client.get(a).status_code == 200, a
    assert client.get("/secret.html").status_code == 404


def test_health_reports_panel_availability(client):
    st, h = _get(client, "/api/health")
    assert st == 200
    assert set(h["panels"]) == set(PANELS)
    for k, v in h["panels"].items():
        assert isinstance(v, bool), k
    assert h["predict_ready"] is False
    assert h["meta"]["split_version"], h["meta"]


def test_dataset_payload_is_fully_populated(client):
    st, d = _get(client, "/api/dataset")
    assert st == 200 and d["available"] is True
    assert d["total_documents"] == 836075
    assert d["dev_pool"] == 7600
    assert [c["count"] for c in d["categories"]] == \
        [162929, 37098, 131604, 41936, 92632]
    cal = d["calibration"]
    assert cal["inputs"] == ["Title", "Title + Lead", "Title + Head128",
                             "Full Text"]
    assert cal["sizes"] == [50, 100, 250]
    for key in ("Easy5", "Hard5"):
        assert len(cal[key]["accuracy"]) == 4
        assert all(len(row) == 3 for row in cal[key]["accuracy"])
    # the CI matrix is what makes the saturation argument, it must be present
    assert all(all(v is not None for v in row)
               for row in cal["Easy5"]["ci95_halfwidth"])


def test_verbatim_leakage_is_reported_as_zero_after_purge(client):
    st, d = _get(client, "/api/dataset")
    v = d["verbatim_overlap"]
    assert v["threshold_chars"] == 60
    assert v["before_purge"] == 109
    assert v["after_purge"] == 0
    assert v["sensitivity"]["100"] == 0
    assert sum(v["dropped_per_subset"].values()) == 109


def test_unmeasured_panels_carry_no_numbers(client):
    """The core anti-fabrication guarantee."""
    for path in ("/api/comparison", "/api/deployment"):
        st, d = _get(client, path)
        assert st == 200, path
        if d.get("available"):
            pytest.skip("artefacts now exist; this test guards the empty state")
        blob = json.dumps(d)
        # every metric slot must be null / empty, never a placeholder number
        if path.endswith("comparison"):
            assert all(r["accuracy"] is None and r["macro_f1"] is None
                       and r["runs"] == 0 for r in d["results"]), d["results"]
            assert d["curves"] == {} and d["matrices"] == {}
            assert d["significance"] == [] and d["cases"] == []
        else:
            for side in ("fp32", "int8"):
                assert all(v is None for v in d[side].values()), (side, d[side])


def _json_object_after(raw, decl):
    """Extract the balanced JSON object assigned to `const <decl> = ...`.

    A regex over closing braces broke when the generator changed indentation,
    and a silently-unmatched fixture would have made this test vacuous.
    """
    i = raw.index(decl)
    i = raw.index("{", i)
    depth = 0
    in_str = False
    esc = False
    for j in range(i, len(raw)):
        ch = raw[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(raw[i:j + 1])
    raise AssertionError(f"unterminated object after {decl!r}")


def test_demo_fixtures_match_the_backend_contract(client):
    """demo-data.js must not contain invented experiment numbers.

    It previously generated accuracies, training curves, confusion matrices
    and McNemar p-values from formulas; those are exactly the values a
    screenshot could quote as results.
    """
    raw = client.get("/static/js/demo-data.js").get_data(as_text=True)
    comp = _json_object_after(raw, "const comparison =")
    assert comp["available"] is False, comp
    assert all(r["accuracy"] is None for r in comp["results"]), comp["results"]
    assert comp["curves"] == {} and comp["matrices"] == {}
    assert comp["significance"] == [] and comp["cases"] == []
    assert '"p":' not in json.dumps(comp)        # no invented p-values
    d = _json_object_after(raw, "const dataset =")
    assert d["total_documents"] == 836075
    assert d["dev_pool"] == 7600
    assert d["domain_gap"]["era_controlled"] == 0.974
    assert d["source"]["before"] == 0.946
    assert d["verbatim_overlap"]["after_purge"] == 0
    dep = _json_object_after(raw, "const deployment =")
    assert all(v is None for side in ("fp32", "int8")
               for v in dep[side].values()), dep
    # the old file generated exponential training curves; none may survive
    assert "Math.exp" not in raw


def test_predict_is_refused_not_simulated(client):
    r = client.post("/api/predict", json={"text": "央行下调存款准备金率",
                                          "model": "M2b", "top_k": 5})
    assert r.status_code == 503
    body = r.get_json()
    assert "probabilities" not in body, body
    assert "not enabled" in body["error"]


def test_predict_input_validation(client):
    for payload, code in (({"text": "", "model": "M2b"}, 400),
                          ({"text": "   ", "model": "M2b"}, 400),
                          ({"text": "央行下调存款准备金率", "model": "M9"}, 400),
                          ({"text": "央行下调存款准备金率", "model": "M0"}, 400),
                          ({"text": "x" * 5000, "model": "M2b"}, 400),
                          ({"text": "央行下调存款准备金率", "model": "M2b",
                            "top_k": "abc"}, 400)):
        r = client.post("/api/predict", json=payload)
        assert r.status_code == code, (payload, r.status_code, r.get_json())


def test_no_response_leaks_credentials_or_local_paths(client):
    import os
    key = ""
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text(encoding="utf-8").splitlines():
            if line.startswith("QWEN_API_KEY="):
                key = line.split("=", 1)[1].strip()
    paths = ["/", "/api/health", "/api/dataset", "/api/augmentation",
             "/api/teacher", "/api/comparison", "/api/deployment",
             "/static/js/demo-data.js"]
    for p in paths:
        body = client.get(p).get_data(as_text=True)
        assert "cxdownload" not in body, p
        assert "C:\\Users" not in body and "C:/Users" not in body, p
        if key:
            assert key not in body, p
        assert not re.search(r"sk-[A-Za-z0-9]{20,}", body), p
    # and the rejected-predict body must not echo a path either
    r = client.post("/api/predict", json={"text": "央行", "model": "M2b"})
    assert "cxdownload" not in r.get_data(as_text=True)


def test_augmentation_panel_reports_the_measured_trial(client):
    st, a = _get(client, "/api/augmentation")
    if not a.get("available"):
        pytest.skip("no generation artefacts yet")
    assert a["run_mode"] in ("live", "mock")
    for mode, rec in a["trial"].items():
        assert 0 <= rec["acceptance_rate"] <= 1
        assert rec["n_accepted"] <= rec["n_returned"] <= rec["n_requested"]
    dg = a["domain_gap"]
    for mode in ("normal", "era"):
        assert dg[mode]["auc_controlled"]["auc_mean"] > 0.9, mode


def test_teacher_panel_states_the_ceiling(client):
    st, t = _get(client, "/api/teacher")
    if not t.get("available"):
        pytest.skip("no teacher evaluation yet")
    assert t["eval_n"] == 250
    for m in t["models"]:
        assert 0 < m["accuracy"] <= 1
        assert m["effective_rate"] == 1.0, m["failure_reasons"]
        assert m["cost_reliable"] is True
    assert "ceiling_note" in t and "0.9107" in t["ceiling_note"]


if __name__ == "__main__":
    app.config["TESTING"] = True
    c = app.test_client()
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn(c)
            print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            if type(exc).__name__ == "_Skip" or str(exc).startswith("Skipped"):
                print(f"  SKIP  {name}")
                continue
            bad += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)