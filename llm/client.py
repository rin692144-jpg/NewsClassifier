#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""llm/client.py -- cached, rate-limited, cost-accounted chat client.

Phase-1 scope note: this module is INFRASTRUCTURE ONLY.  It performs no
augmentation, no teacher labelling and no distillation (V3.0 s9 forbids
starting those before the phase boundary), and **it will not contact any paid
endpoint unless a real key is present in .env**.  With ``LLM_MOCK=1`` (the
default used by the test-suite) it answers from a deterministic offline
transport, so the whole pipeline can be unit-tested with zero network and
zero cost.

Design
------
cache        every request is keyed by sha256(model | params | messages) and
             stored under data/llm_cache/.  A cache hit costs nothing, which
             makes re-running the augmentation pipeline after a crash free.
retry        429/5xx and transport errors retry with exponential backoff plus
             jitter, honouring Retry-After; permanent 4xx fail immediately.
rate limit   a minimum interval between requests and a bounded concurrency
             semaphore, so a parallel batch cannot trip the provider's limiter.
budget       prompt+completion tokens are accumulated per run and against a
             daily budget; exceeding it raises instead of silently spending.
cost         per-model USD/1M-token table in configs/base.yaml; every call is
             appended to results/llm/cost_log.jsonl (tokens and cost only, no
             prompt text, so the log is safe to publish).
isolation    fail-closed guard that refuses to send frozen test-set content:
             (1) any test sample_id appearing in the prompt, (2) a Bloom filter
             over 24-character shingles of every test document.  False
             positives only cause a refusal, never a leak.

Usage
-----
    from llm.client import LLMClient
    cli = LLMClient()                       # reads .env; mock mode if no key
    r = cli.chat([{"role": "user", "content": "你好"}])
    print(r.content, r.usage.as_dict(), r.from_cache)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, p  # noqa: E402

LLM = CFG["llm"]
CACHE_DIR = p(LLM["cache_dir"])
COST_LOG = p(LLM["cost_log"])

RETRY_STATUS = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------- errors
class LLMError(RuntimeError):
    pass


class RetriesExhausted(LLMError):
    def __init__(self, attempts: int, last_status, last_error: str):
        super().__init__(f" Giving up after {attempts} attempts "
                         f"(last status={last_status}, last error={last_error})")
        self.attempts, self.last_status, self.last_error = (attempts,
                                                            last_status,
                                                            last_error)


class BudgetExceeded(LLMError):
    pass


class MissingKeyError(LLMError):
    pass


class TestSetLeakError(LLMError):
    """Raised when a prompt contains frozen test-set content (fail closed)."""


# --------------------------------------------------------------------- types
@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {"prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total}


@dataclass
class Completion:
    content: str
    usage: Usage
    model: str
    from_cache: bool
    cost_usd: float
    attempts: int
    raw: dict = field(default_factory=dict)
    finish_reason: str = ""

    @property
    def truncated(self) -> bool:
        """True when the provider stopped at max_tokens.

        A truncated JSON body is not a malformed model answer; treating the
        two as one error class hid a configuration bug during phase 1.
        """
        return self.finish_reason == "length"


# ------------------------------------------------------------------ transports
class Transport:
    """Interface: return (http_status, response_json)."""

    name = "abstract"

    def complete(self, payload: dict, headers: dict) -> tuple[int, dict]:
        raise NotImplementedError


class RequestsTransport(Transport):
    """Real HTTP against an OpenAI-compatible endpoint."""

    name = "requests"

    def __init__(self, url: str, api_key: str, timeout: float):
        import requests                                # noqa: F401 (lazy)
        self._requests = requests
        self.url, self.api_key, self.timeout = url, api_key, timeout

    def complete(self, payload: dict, headers: dict) -> tuple[int, dict]:
        try:
            resp = self._requests.post(self.url, json=payload, headers=headers,
                                       timeout=self.timeout)
        except self._requests.RequestException as exc:
            raise ConnectionError(f"transport error: {exc}") from exc
        try:
            body = resp.json()
        except ValueError:
            body = {"_raw": resp.text[:2000]}
        return resp.status_code, body


class MockTransport(Transport):
    """Deterministic offline transport used by the unit tests.

    ``responder(messages) -> (status, body)`` may be supplied to script
    failures (429 then 200) or malformed JSON.  The default responder returns a
    stable synthetic completion derived from the prompt hash.
    """

    name = "mock"

    def __init__(self, responder: Callable[[list], tuple[int, dict]] | None = None):
        self.responder = responder or self._default
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    @staticmethod
    def _default(messages: list) -> tuple[int, dict]:
        blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(blob.encode()).hexdigest()
        pt = max(1, len(blob) // 4)
        content = json.dumps({"label": "科技",
                              "title": f"合成标题 {h[:8]}",
                              "lead": f"合成导语 {h[8:16]}。",
                              "probs": {"科技": 0.9, "财经": 0.03, "体育": 0.03,
                                        "教育": 0.02, "娱乐": 0.02}},
                             ensure_ascii=False)
        return 200, {"choices": [{"message": {"content": content}}],
                     "usage": {"prompt_tokens": pt,
                               "completion_tokens": len(content) // 4},
                     "_mock_hash": h}

    def complete(self, payload: dict, headers: dict) -> tuple[int, dict]:
        with self.lock:
            self.calls.append(payload)
        return self.responder(payload["messages"])


# ----------------------------------------------------------- test-set guard
def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


class BloomFilter:
    """Tiny bit-array Bloom filter (no external dependency)."""

    def __init__(self, capacity: int, bits_per_item: int = 16):
        self.n_bits = max(1024, capacity * bits_per_item)
        self.data = bytearray(self.n_bits // 8 + 1)
        self.n_items = 0

    def _positions(self, token: bytes):
        for salt in (b"a", b"b", b"c"):
            h = hashlib.blake2b(salt + token, digest_size=8).digest()
            yield int.from_bytes(h, "big") % self.n_bits

    def add(self, token: bytes) -> None:
        for pos in self._positions(token):
            self.data[pos >> 3] |= 1 << (pos & 7)
        self.n_items += 1

    def __contains__(self, token: bytes) -> bool:
        return all(self.data[pos >> 3] & (1 << (pos & 7))
                   for pos in self._positions(token))


class TestSetGuard:
    """Fail-closed guard: never let frozen test content into a prompt.

    Shingles are enumerated at EVERY offset (step=1) so detection does not
    depend on how much surrounding text a prompt adds.  A stepped grid was
    tried first: a 7-character prefix shifted every window off the build-time
    grid and the hit rate on verbatim test text dropped to 0%, i.e. the guard
    silently did nothing.
    """

    def __init__(self, test_jsonl, ngram: int | None = None,
                 step: int | None = None):
        test_jsonl = Path(test_jsonl)
        iso = LLM["test_isolation"]
        self.ngram = int(ngram or iso["ngram"])
        self.step = int(iso.get("step", 1) if step is None else step)
        self.min_matched = int(iso["min_matched_shingles"])
        # keep the online threshold tied to the offline purge threshold
        if int(iso.get("purge_min_shared_chars", 0)):
            expect = int(iso["purge_min_shared_chars"]) - self.ngram + 1
            if self.min_matched != expect:
                raise TestSetLeakError(
                    f"guard/purge threshold drift: min_matched_shingles="
                    f"{self.min_matched} but purge_min_shared_chars="
                    f"{iso['purge_min_shared_chars']} implies {expect}")
        self.min_overlap = float(iso["min_overlap"])
        self.check_cap = int(iso.get("check_cap", 3000))
        self.min_ratio_shingles = int(iso.get("min_ratio_shingles", 8))
        self.ids: set[str] = set()
        self.exact: set[str] = set()
        self.bloom = BloomFilter(capacity=1)
        self.loaded = False
        self.path = test_jsonl
        if test_jsonl.exists():
            self._build()

    def _shingles(self, text: str) -> Iterable[bytes]:
        t = _norm(text)
        if len(t) < self.ngram:
            if t:
                yield t.encode("utf-8")
            return
        for i in range(0, len(t) - self.ngram + 1, self.step):
            yield t[i:i + self.ngram].encode("utf-8")

    def _build(self) -> None:
        docs = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            self.ids.add(r["sample_id"])
            text = (r.get("title", "") + " " + r.get("body_clean", "")).strip()
            self.exact.add(_norm(text))
            docs.append(text)
        bf = BloomFilter(capacity=max(
            sum(max(len(_norm(d)) - self.ngram + 1, 1) // self.step + 1
                for d in docs), 4096))
        for d in docs:
            for sh in self._shingles(d):
                bf.add(sh)
        self.bloom = bf
        self.loaded = True

    def check(self, text: str) -> None:
        if not self.loaded:
            # fail CLOSED: no test set loaded means the contract cannot be
            # verified, so a real (paid) call must not be made either.
            raise TestSetLeakError(
                f"cannot verify test-set isolation: {self.path} missing. "
                f"Run scripts/prepare_dataset.py first.")
        for sid in self.ids:
            if sid in text:
                raise TestSetLeakError(f"prompt contains test sample_id {sid}")
        hits = tot = 0
        for sh in self._shingles(text):
            tot += 1
            if sh in self.bloom:
                hits += 1
                # >= min_matched consecutive matches implies a verbatim run of
                # at least min_matched + ngram - 1 characters
                if hits >= self.min_matched:
                    raise TestSetLeakError(
                        f"prompt quotes >= {hits} consecutive shingles of the "
                        f"frozen test set - refusing to send it")
            if tot >= self.check_cap:
                break
        # The ratio rule needs enough evidence: a 1-2 shingle prompt would
        # "overlap 100%" on a single Bloom false positive (~0.1% per lookup at
        # 16 bits/item), which would refuse perfectly benign prompts.
        if tot >= self.min_ratio_shingles and hits / tot >= self.min_overlap:
            raise TestSetLeakError(
                f"prompt overlaps the frozen test set ({hits}/{tot} shingles)"
                " - refusing to send it")


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


_GUARD_CACHE: dict = {}


def get_test_guard(path=None) -> "TestSetGuard":
    """Cached TestSetGuard; building the bloom costs a few seconds."""
    key = str(path or (p("data") / "processed" / "test.jsonl"))
    if key not in _GUARD_CACHE:
        _GUARD_CACHE[key] = TestSetGuard(key)
    return _GUARD_CACHE[key]


# ------------------------------------------------------------------ the client
class LLMClient:
    def __init__(self, model: str | None = None, transport: Transport | None = None,
                 cache_dir: Path | None = None, env_path: Path | None = None,
                 guard: TestSetGuard | None | bool = None,
                 allow_network: bool | None = None,
                 cfg_overrides: dict | None = None,
                 cost_log=None):
        self.cfg = {**LLM, **(cfg_overrides or {})}
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cost_log = Path(cost_log) if cost_log else COST_LOG
        # NOTE: the parent directory is created lazily inside _log_cost().
        # Creating it in __init__ made every test run litter the artefact
        # directory with an empty results/llm/ even when no call was made.

        env = self._load_env(env_path)
        self.api_key = env.get("QWEN_API_KEY", "").strip()
        self.base_url = env.get("QWEN_BASE_URL", "").strip()
        # A real (paid) call requires BOTH a key and an explicit opt-in.
        # This is the guard for "do not contact paid endpoints before the key
        # is configured / approved".
        paid_opt_in = os.environ.get("LLM_ALLOW_PAID", "") == "1"
        self.mock_mode = (os.environ.get("LLM_MOCK", "") == "1"
                          or transport is not None
                          or not self.api_key or not paid_opt_in)

        self.model = model or env.get("QWEN_MODEL_TEACHER") \
            or "qwen3.8-flash"
        if self.mock_mode:
            self.model = (model or env.get("QWEN_MODEL_TEACHER")
                          or "qwen3.8-flash")
            self.transport = transport or MockTransport()
        else:
            if allow_network is False:
                raise MissingKeyError(
                    "allow_network=False; refusing to call a paid endpoint")
            if not self.base_url:
                raise MissingKeyError("QWEN_BASE_URL is not configured")
            self.transport = transport or RequestsTransport(
                self._chat_url(self.base_url), self.api_key,
                float(self.cfg["timeout_sec"]))

        # guard=None -> build from the frozen test set; guard=False -> disabled
        if guard is False:
            self.guard = None
        elif isinstance(guard, TestSetGuard):
            self.guard = guard
        else:
            self.guard = get_test_guard(
                p("data") / "processed" / "test.jsonl")

        self._lock = threading.Lock()
        self._sem = threading.Semaphore(int(self.cfg["max_concurrency"]))
        self._last_call = 0.0
        self.totals = {"calls": 0, "cache_hits": 0, "retries": 0,
                       "prompt_tokens": 0, "completion_tokens": 0,
                       "cost_usd": 0.0, "errors": 0}

    # ------------------------------------------------------------ env / urls
    @staticmethod
    def _load_env(env_path: Path | None) -> dict:
        try:
            from dotenv import dotenv_values
        except ImportError:                                   # pragma: no cover
            return dict(os.environ)
        path = Path(env_path) if env_path else ROOT / ".env"
        vals = dict(dotenv_values(path)) if path.exists() else {}
        for k in ("QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL_TEACHER",
                  "QWEN_MODEL_STRONG"):
            if os.environ.get(k):
                vals[k] = os.environ[k]
        return vals

    @staticmethod
    def _chat_url(base_url: str) -> str:
        base = base_url.rstrip("/")
        return base if base.endswith("/chat/completions") \
            else base + "/chat/completions"

    def close(self) -> None:
        pass

    # ---------------------------------------------------------------- caching
    def cache_key(self, payload: dict) -> str:
        blob = json.dumps({"model": payload["model"],
                           "messages": payload["messages"],
                           "temperature": payload.get("temperature"),
                           "max_tokens": payload.get("max_tokens"),
                           "response_format": payload.get("response_format")},
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key[:2]}/{key}.json"

    def _read_cache(self, key: str) -> dict | None:
        f = self._cache_path(key)
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: str, record: dict) -> None:
        f = self._cache_path(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, f)

    # ------------------------------------------------------------------ cost
    def _price(self) -> dict:
        key = "mock" if self.mock_mode else self.model
        table = self.cfg["price_per_mtok"] or {}
        if key not in table:
            # A missing price row used to return {"input": 0, "output": 0},
            # which printed "cost=$0.000000" for a model that really cost
            # money.  Unpriced models are now recorded and flagged instead of
            # silently reported as free.
            with self._lock:
                self.totals["unpriced_models"] =                     self.totals.get("unpriced_models", 0) + 1
                if key not in self.totals.setdefault("unpriced_model_ids", []):
                    self.totals["unpriced_model_ids"].append(key)
            return {"input": 0.0, "output": 0.0, "unpriced": True}
        return dict(table[key])

    def _cost(self, u: Usage) -> float:
        pr = self._price()
        return round((u.prompt_tokens / 1e6 * float(pr["input"])
                      + u.completion_tokens / 1e6 * float(pr["output"])), 8)

    def _log_cost(self, key: str, u: Usage, cost: float, attempts: int,
                  from_cache: bool) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": self.model,
               "transport": self.transport.name, "request_id": key[:12],
               "prompt_tokens": u.prompt_tokens,
               "completion_tokens": u.completion_tokens,
               "total_tokens": u.total, "cost_usd": cost,
               "attempts": attempts, "from_cache": from_cache}
        with self._lock:
            self.cost_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cost_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------- rate limit
    def _throttle(self) -> None:
        min_gap = float(self.cfg["min_interval_ms"]) / 1000.0
        with self._lock:
            wait = self._last_call + min_gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    # ------------------------------------------------------------------ chat
    def chat(self, messages: Sequence[dict], *, temperature: float = 0.7,
             max_tokens: int = 512, response_format: str | None = None,
             model: str | None = None) -> Completion:
        text_for_guard = "\n".join(str(m.get("content", "")) for m in messages)
        if self.guard is not None:
            self.guard.check(text_for_guard)

        use_model = model or self.model
        payload = {"model": use_model, "messages": list(messages),
                   "temperature": temperature, "max_tokens": max_tokens}
        if response_format:
            payload["response_format"] = {"type": response_format}
        key = self.cache_key(payload)

        cached = self._read_cache(key)
        if cached is not None:
            with self._lock:
                self.totals["cache_hits"] += 1
            u = Usage(int(cached["usage"].get("prompt_tokens", 0)),
                        int(cached["usage"].get("completion_tokens", 0)))
            return Completion(content=cached["content"], usage=u,
                              model=cached.get("model", use_model),
                              from_cache=True,
                              cost_usd=float(cached.get("cost_usd", 0.0)),
                              attempts=0, raw=cached.get("raw", {}),
                              finish_reason=cached.get("finish_reason", ""))

        budget = int(self.cfg["daily_token_budget"])
        # reserve-based: estimate this request (prompt chars/4 + max_tokens)
        # and refuse BEFORE spending, so a runaway batch cannot overshoot.
        est = len(text_for_guard) // 4 + int(payload["max_tokens"])
        with self._lock:
            spent = self.totals["prompt_tokens"] + self.totals["completion_tokens"]
        if spent + est > budget:
            raise BudgetExceeded(
                f"daily token budget would be exceeded ({spent} spent + {est} "
                f"estimated > {budget}); refusing to spend more")

        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.api_key or 'mock'}"}
        base = float(self.cfg["backoff_base_sec"])
        cap = float(self.cfg["backoff_cap_sec"])
        max_attempts = int(self.cfg["max_retries"]) + 1
        last_status, last_error = None, ""

        for attempt in range(1, max_attempts + 1):
            self._throttle()
            with self._sem:
                try:
                    status, body = self.transport.complete(payload, headers)
                except ConnectionError as exc:
                    status, body, last_error = None, {}, str(exc)
                except OSError as exc:                  # pragma: no cover
                    status, body, last_error = None, {}, str(exc)
            if status == 200:
                try:
                    choice = body["choices"][0]
                    content = choice["message"]["content"]
                    finish = choice.get("finish_reason", "") or ""
                    usage = Usage(int(body.get("usage", {}).get(
                        "prompt_tokens", len(text_for_guard) // 4)),
                        int(body.get("usage", {}).get(
                            "completion_tokens", len(content) // 4)))
                except (KeyError, IndexError, TypeError) as exc:
                    raise LLMError(f"malformed success payload: {exc!r} "
                                   f"in {str(body)[:300]}") from exc
                cost = self._cost(usage)
                # Never cache a truncated response: doing so replayed the same
                # broken JSON on every retry and made the failure permanent.
                if finish != "length":
                    self._write_cache(key, {
                        "request_id": key, "model": use_model,
                        "content": content,
                        "usage": usage.as_dict(), "cost_usd": cost,
                        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "transport": self.transport.name,
                        "finish_reason": finish,
                        "messages_sha": hashlib.sha256(
                            text_for_guard.encode()).hexdigest()[:16]})
                self._log_cost(key, usage, cost, attempt, False)
                with self._lock:
                    self.totals["calls"] += 1
                    self.totals["prompt_tokens"] += usage.prompt_tokens
                    self.totals["completion_tokens"] += usage.completion_tokens
                    self.totals["cost_usd"] = round(
                        self.totals["cost_usd"] + cost, 8)
                return Completion(content=content, usage=usage, model=use_model,
                                  from_cache=False, cost_usd=cost,
                                  attempts=attempt, raw=body,
                                  finish_reason=finish)

            if status is not None and status not in RETRY_STATUS:
                with self._lock:
                    self.totals["errors"] += 1
                raise LLMError(f"non-retryable status {status}: "
                               f"{str(body)[:300]}")

            last_status = status
            last_error = str(body.get("error", body))[:200] if isinstance(body, dict) \
                else str(body)[:200]
            with self._lock:
                self.totals["retries"] += 1
            if attempt == max_attempts:
                break
            delay = min(cap, base * (2 ** (attempt - 1)))
            ra = (body.get("retry_after") if isinstance(body, dict) else None)
            if ra:
                try:
                    delay = max(delay, float(ra))
                except (TypeError, ValueError):
                    pass
            time.sleep(delay + 0.15 * (hash(key) % 100) / 100.0)

        with self._lock:
            self.totals["errors"] += 1
        raise RetriesExhausted(max_attempts, last_status, last_error)

    # -------------------------------------------------------------- json chat
    def chat_json(self, messages: Sequence[dict], *, required_keys,
                  temperature: float = 0.7, max_tokens: int = 512,
                  **kw) -> tuple[dict, Completion]:
        """chat() + strict JSON validation with bounded repair retries."""
        msgs = list(messages)
        last_completion = None
        for repair in range(int(self.cfg["json_repair_attempts"]) + 1):
            comp = self.chat(msgs, temperature=temperature,
                             max_tokens=max_tokens, **kw)
            last_completion = comp
            data = self._extract_json(comp.content)
            if isinstance(data, dict) and all(k in data for k in required_keys):
                return data, comp
            if repair >= int(self.cfg["json_repair_attempts"]):
                break
            msgs = list(messages) + [
                {"role": "assistant", "content": comp.content[:400]},
                {"role": "user", "content":
                 f"输出无效。请只输出一个 JSON 对象，必须包含键 "
                 f"{list(required_keys)}，不要任何解释或代码块标记。"}]
        if last_completion is not None and last_completion.truncated:
            raise LLMError(
                "response truncated before the JSON closed "
                f"(finish_reason=length, max_tokens={max_tokens}); raise "
                "max_tokens rather than retrying - retrying reproduces the "
                f"same cut-off. last content="
                f"{last_completion.content[:200]!r}")
        raise LLMError(f"response is not valid JSON with keys "
                       f"{list(required_keys)} after "
                       f"{self.cfg['json_repair_attempts']} repair attempts; "
                       f"last content={last_completion.content[:200]!r}")

    @staticmethod
    def _extract_json(text: str) -> Any | None:
        t = text.strip()
        t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
        return None

    def stats(self) -> dict:
        with self._lock:
            out = dict(self.totals)
        if self.totals.get("unpriced_model_ids"):
            out["WARNING"] = (f"cost is UNDER-REPORTED: no price row for "
                              f"{self.totals['unpriced_model_ids']} - add it to "
                              f"configs/base.yaml llm.price_per_mtok")
        out.update({"model": self.model, "transport": self.transport.name,
                    "mock_mode": self.mock_mode,
                    "guard_active": self.guard is not None and self.guard.loaded,
                    "cache_dir": _rel(self.cache_dir)})
        return out