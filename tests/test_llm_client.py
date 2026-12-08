"""Unit tests for llm/client.py -- cache, retry, rate limit, cost, isolation.

Everything runs against MockTransport: **no network, no paid calls**.  A real
endpoint additionally requires LLM_ALLOW_PAID=1, asserted below.

Run:  python -X utf8 tests/test_llm_client.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.client import (BudgetExceeded, Completion, LLMClient, LLMError,
                        MissingKeyError, MockTransport, RetriesExhausted,
                        TestSetGuard, TestSetLeakError, _norm, get_test_guard)

TMP = Path(tempfile.mkdtemp(prefix="nc_llm_test_"))
FAST = {"backoff_base_sec": 0.01, "backoff_cap_sec": 0.05,
        "min_interval_ms": 0, "max_retries": 3, "max_concurrency": 4,
        "json_repair_attempts": 2, "daily_token_budget": 10_000_000}

TEST_JSONL = ROOT / "data" / "processed" / "test.jsonl"
_test_rows = [json.loads(l) for l in TEST_JSONL.read_text(encoding="utf-8")
              .splitlines() if l.strip()]
GUARD = get_test_guard(TEST_JSONL)


def make_client(responder=None, **overrides) -> LLMClient:
    cache = Path(tempfile.mkdtemp(prefix="cache_", dir=str(TMP)))
    return LLMClient(model="mock", transport=MockTransport(responder),
                     cache_dir=cache, guard=GUARD, allow_network=False,
                     cfg_overrides={**FAST, **overrides},
                     # tests must never write into results/llm/ - those are
                     # real artefacts; mock rows would be fabricated data
                     cost_log=Path(tempfile.mkdtemp(prefix="cost_", dir=str(TMP)))
                     / "cost_log.jsonl")


# ---------------------------------------------------------------- mock safety
def test_no_key_falls_back_to_mock():
    cli = LLMClient(model="mock", cache_dir=TMP / "a", guard=False,
                    env_path=TMP / "absent.env",
                    cost_log=TMP / "a_cost.jsonl")
    assert cli.mock_mode is True
    assert isinstance(cli.transport, MockTransport)


def test_paid_endpoint_requires_explicit_opt_in():
    envf = TMP / "withkey.env"
    envf.write_text("QWEN_API_KEY=DUMMY-NOT-A-REAL-KEY-replace-me\n"
                    "QWEN_BASE_URL=https://example.invalid/v1\n",
                    encoding="utf-8")
    os.environ.pop("LLM_ALLOW_PAID", None)
    cli = LLMClient(model="mock", cache_dir=TMP / "b", guard=False,
                    env_path=envf, cost_log=TMP / "b_cost.jsonl")
    assert cli.api_key, "key should have been read"
    assert cli.mock_mode is True, "without LLM_ALLOW_PAID=1 must stay offline"
    assert isinstance(cli.transport, MockTransport)


def test_allow_network_false_never_builds_http_transport():
    envf = TMP / "withkey2.env"
    envf.write_text("QWEN_API_KEY=DUMMY-NOT-A-REAL-KEY-replace-me\n"
                    "QWEN_BASE_URL=https://example.invalid/v1\n",
                    encoding="utf-8")
    os.environ["LLM_ALLOW_PAID"] = "1"
    try:
        try:
            LLMClient(model="mock", cache_dir=TMP / "e", guard=False,
                      env_path=envf, allow_network=False,
                      cost_log=TMP / "e_cost.jsonl")
            raise AssertionError("should have raised")
        except MissingKeyError as exc:
            assert "paid endpoint" in str(exc)
    finally:
        os.environ.pop("LLM_ALLOW_PAID", None)


# --------------------------------------------------------------------- cache
def test_cache_hit_avoids_second_transport_call():
    cli = make_client()
    msgs = [{"role": "user", "content": "请给出一个 JSON"}]
    a, b = cli.chat(msgs), cli.chat(msgs)
    assert a.from_cache is False and b.from_cache is True
    assert len(cli.transport.calls) == 1
    assert cli.stats()["cache_hits"] == 1
    assert b.content == a.content


def test_cache_key_is_parameter_sensitive():
    cli = make_client()
    msgs = [{"role": "user", "content": "hello"}]
    cli.chat(msgs, temperature=0.1)
    cli.chat(msgs, temperature=0.9)
    assert len(cli.transport.calls) == 2


def test_cache_roundtrip_is_valid_json():
    cli = make_client()
    cli.chat([{"role": "user", "content": "x"}])
    files = list(cli.cache_dir.rglob("*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(rec) >= {"request_id", "model", "content", "usage", "cost_usd"}


def test_cache_hit_is_not_billed_twice():
    cli = make_client()
    cli.chat([{"role": "user", "content": "bill me once"}])
    before = cli.stats()["calls"]
    cli.chat([{"role": "user", "content": "bill me once"}])
    assert cli.stats()["calls"] == before


# --------------------------------------------------------------------- retry
def test_retry_on_429_then_success():
    state = {"n": 0}

    def responder(msgs):
        state["n"] += 1
        if state["n"] < 3:
            return 429, {"error": "rate limited", "retry_after": 0.01}
        return 200, {"choices": [{"message": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    cli = make_client(responder)
    c = cli.chat([{"role": "user", "content": "hi"}])
    assert c.content == "ok" and c.attempts == 3
    assert cli.stats()["retries"] == 2


def test_non_retryable_status_fails_fast():
    cli = make_client(lambda m: (400, {"error": {"message": "bad request"}}))
    try:
        cli.chat([{"role": "user", "content": "hi"}])
        raise AssertionError("should have raised")
    except LLMError as exc:
        assert "non-retryable status 400" in str(exc)
    assert len(cli.transport.calls) == 1, "4xx must not be retried"


def test_retries_exhausted_raises():
    cli = make_client(lambda m: (503, {"error": "unavailable"}), max_retries=2)
    try:
        cli.chat([{"role": "user", "content": "hi"}])
        raise AssertionError("should have raised")
    except RetriesExhausted as exc:
        assert exc.attempts == 3 and exc.last_status == 503


def test_transport_exception_is_retried():
    class Boom(MockTransport):
        name = "boom"

        def complete(self, payload, headers):
            self.calls.append(payload)
            if len(self.calls) < 2:
                raise ConnectionError("socket closed")
            return 200, {"choices": [{"message": {"content": "recovered"}}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    cli = LLMClient(model="mock", transport=Boom(), cache_dir=TMP / "c",
                    guard=False, allow_network=False, cfg_overrides=FAST,
                    cost_log=TMP / "boom_cost.jsonl")
    assert cli.chat([{"role": "user", "content": "x"}]).content == "recovered"


# ----------------------------------------------------------------- cost/budget
def test_cost_accounting():
    def responder(msgs):
        return 200, {"choices": [{"message": {"content": "abcdefghij"}}],
                     "usage": {"prompt_tokens": 1_000_000,
                               "completion_tokens": 1_000_000}}

    cli = make_client(responder)
    cli.cfg["price_per_mtok"] = {"mock": {"input": 0.2, "output": 0.6}}
    c = cli.chat([{"role": "user", "content": "x"}])
    assert abs(c.cost_usd - 0.8) < 1e-9, c.cost_usd
    assert cli.stats()["cost_usd"] == 0.8
    assert cli.stats()["prompt_tokens"] == 1_000_000


def test_daily_budget_guard_reserves_before_spending():
    def responder(msgs):
        return 200, {"choices": [{"message": {"content": "x" * 4000}}],
                     "usage": {"prompt_tokens": 5000, "completion_tokens": 5000}}

    cli = make_client(responder, daily_token_budget=100)
    try:
        cli.chat([{"role": "user", "content": "hi"}])
        raise AssertionError("should have raised")
    except BudgetExceeded as exc:
        assert "budget" in str(exc)
    assert len(cli.transport.calls) == 0, "must refuse BEFORE spending"


# -------------------------------------------------------------- rate limiting
def test_min_interval_is_enforced():
    stamps = []

    def responder(msgs):
        stamps.append(time.monotonic())
        return 200, {"choices": [{"message": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    cli = make_client(responder, min_interval_ms=80)
    for i in range(5):
        cli.chat([{"role": "user", "content": f"msg {i}"}])
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert sum(gaps) / len(gaps) >= 0.07, gaps
    assert min(gaps) >= 0.04, gaps


def test_concurrency_semaphore_caps_parallel_requests():
    live = {"n": 0, "max": 0}
    lk = threading.Lock()

    def responder(msgs):
        with lk:
            live["n"] += 1
            live["max"] = max(live["max"], live["n"])
        time.sleep(0.05)
        with lk:
            live["n"] -= 1
        return 200, {"choices": [{"message": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    cli = make_client(responder, max_concurrency=2, min_interval_ms=0)
    ts = [threading.Thread(target=lambda i=i: cli.chat(
        [{"role": "user", "content": f"t{i}"}])) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert live["max"] <= 2, f"semaphore breached: {live['max']}"


# ------------------------------------------------------------ test isolation
def test_prompt_with_test_sample_id_is_refused():
    sid = _test_rows[0]["sample_id"]
    cli = make_client()
    try:
        cli.chat([{"role": "user", "content": f"请分析样本 {sid}"}])
        raise AssertionError("should have refused")
    except TestSetLeakError as exc:
        assert "sample_id" in str(exc)
    assert len(cli.transport.calls) == 0


def test_verbatim_test_text_is_refused_even_behind_a_prefix():
    """The alignment bug: a prefix must not defeat the guard."""
    r = _test_rows[3]
    blob = r["title"] + " " + r["body_clean"]
    for prefix in ("", "参考这条新闻：",
                  "以下是需要模仿风格的真实新闻正文，请阅读后生成同类样本："):
        cli = make_client()
        try:
            cli.chat([{"role": "user", "content": prefix + blob}])
            raise AssertionError(f"prefix {prefix[:8]!r}... was not refused")
        except TestSetLeakError:
            pass
        assert len(cli.transport.calls) == 0


def test_benign_prompt_passes_the_guard():
    cli = make_client()
    c = cli.chat([{"role": "user", "content":
                   "请为“财经”类别写一条关于央行下调存款准备金率的新闻标题与导语。"}])
    assert isinstance(c, Completion)


def test_guard_fails_closed_without_test_set():
    g = TestSetGuard(TMP / "does_not_exist.jsonl")
    cli = LLMClient(model="mock", transport=MockTransport(),
                    cache_dir=TMP / "d", guard=g, allow_network=False,
                    cfg_overrides=FAST, cost_log=TMP / "d_cost.jsonl")
    try:
        cli.chat([{"role": "user", "content": "anything"}])
        raise AssertionError("must fail closed")
    except TestSetLeakError as exc:
        assert "cannot verify" in str(exc)


def test_guard_bloom_has_no_meaningful_false_positive_rate():
    assert GUARD.loaded and len(GUARD.ids) == len(_test_rows)
    r = _test_rows[7]
    sh = list(GUARD._shingles(r["title"] + " " + r["body_clean"]))[:50]
    assert sh and all(s in GUARD.bloom for s in sh)
    noise = list(GUARD._shingles("完全无关的合成句子用于检查误报率上限" * 12))
    fp = sum(1 for s in noise if s in GUARD.bloom) / max(len(noise), 1)
    assert fp < 0.02, fp


# ------------------------------------------------------------------ chat_json
def test_chat_json_accepts_valid_object():
    cli = make_client()
    data, _ = cli.chat_json([{"role": "user", "content": "给个 JSON"}],
                            required_keys=["label", "title", "probs"])
    assert data["label"] == "科技" and "probs" in data


def test_chat_json_repairs_fenced_output():
    n = {"i": 0}

    def responder(msgs):
        n["i"] += 1
        if n["i"] == 1:
            return 200, {"choices": [{"message": {
                "content": "```json\n{\"label\": \"科技\"}\n```"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return 200, {"choices": [{"message": {"content": json.dumps(
            {"label": "科技", "title": "t", "lead": "l"},
            ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    cli = make_client(responder)
    data, _ = cli.chat_json([{"role": "user", "content": "x"}],
                            required_keys=["label", "title", "lead"])
    assert data["lead"] == "l" and n["i"] == 2


def test_chat_json_gives_up_after_repair_attempts():
    cli = make_client(
        lambda m: (200, {"choices": [{"message": {"content": "这不是 JSON"}}],
                         "usage": {"prompt_tokens": 1,
                                   "completion_tokens": 1}}),
        json_repair_attempts=1)
    try:
        cli.chat_json([{"role": "user", "content": "x"}], required_keys=["a"])
        raise AssertionError("should have raised")
    except LLMError as exc:
        assert "not valid JSON" in str(exc)


def test_extract_json_handles_fences_and_padding():
    assert LLMClient._extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert LLMClient._extract_json('前缀 {"a": 1} 后缀') == {"a": 1}
    assert LLMClient._extract_json('no json here') is None


def test_url_construction_is_idempotent():
    u = LLMClient._chat_url("https://x/compatible-mode/v1/")
    assert u == "https://x/compatible-mode/v1/chat/completions"
    assert LLMClient._chat_url(u) == u


Q = chr(34)  # double quote, avoids nested-escape confusion in these fixtures


def _cut_json(label):
    """A JSON object opened but never closed - what max_tokens truncation looks like."""
    return "{" + Q + "label" + Q + ": " + Q + label


def test_truncated_response_is_not_cached():
    """A response stopped at max_tokens must be re-requested, not replayed.

    Regression: truncated JSON used to be written to the cache, so every later
    run returned the same broken answer and the failure looked permanent.
    """
    full = json.dumps({"label": "科技", "title": "t", "lead": "l"},
                      ensure_ascii=False)
    state = {"n": 0}

    def responder(msgs):
        state["n"] += 1
        if state["n"] == 1:
            return 200, {"choices": [{"message": {"content": _cut_json("财经")},
                                      "finish_reason": "length"}],
                         "usage": {"prompt_tokens": 5,
                                   "completion_tokens": 5}}
        return 200, {"choices": [{"message": {"content": full},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 20}}

    cli = make_client(responder)
    data, comp = cli.chat_json([{"role": "user", "content": "x"}],
                               required_keys=["label", "title", "lead"])
    assert state["n"] >= 2, "truncated response must not be served from cache"
    assert data["label"] == "科技"


def test_truncation_is_reported_as_its_own_error_class():
    cli = make_client(lambda m: (200, {
        "choices": [{"message": {"content": _cut_json("财经")},
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5}}),
        json_repair_attempts=0)
    try:
        cli.chat_json([{"role": "user", "content": "x"}],
                      required_keys=["label"])
        raise AssertionError("should have raised")
    except LLMError as exc:
        assert "truncated" in str(exc) and "max_tokens" in str(exc), str(exc)


def test_completion_exposes_finish_reason():
    cli = make_client()
    c = cli.chat([{"role": "user", "content": "x"}])
    assert c.finish_reason == "" and c.truncated is False

def cleanup():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = []
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad.append(name)
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    cleanup()
    print(f"\n{len(fns) - len(bad)}/{len(fns)} passed")
    sys.exit(1 if bad else 0)