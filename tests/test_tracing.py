"""Offline checks of the Sentry setup: no TokenRouter key or Sentry DSN needed.

A local fake OpenAI-style server answers the agent, and a capture transport
records the spans that would go to Sentry.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from trace_agent.agent import Tool, run_agent
from trace_agent.config import Prices, Settings
from trace_agent.observability import estimate_cost, init_sentry

PRICES = Prices(input_per_m=0.075, cached_input_per_m=0.0015, output_per_m=0.30)


# ---------- cost math ----------


def test_estimate_cost_basic() -> None:
    cost = estimate_cost(
        {
            "gen_ai.usage.input_tokens": 1_000_000,
            "gen_ai.usage.output_tokens": 1_000_000,
        },
        PRICES,
    )
    assert cost is not None
    assert cost["gen_ai.cost.total_tokens"] == pytest.approx(0.375)


def test_estimate_cost_cached_is_subset_and_clamped() -> None:
    cost = estimate_cost(
        {
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.cache_read.input_tokens": 90,
            "gen_ai.usage.output_tokens": 0,
        },
        PRICES,
    )
    assert cost is not None
    assert cost["gen_ai.cost.input_tokens"] == pytest.approx(
        (10 * 0.075 + 90 * 0.0015) / 1e6
    )
    # bad data (cached > input) must not go negative
    bad = estimate_cost(
        {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.cache_read.input_tokens": 90},
        PRICES,
    )
    assert bad is not None and bad["gen_ai.cost.total_tokens"] >= 0


def test_estimate_cost_none_without_tokens() -> None:
    assert estimate_cost({}, PRICES) is None


# ---------- end-to-end trace shape ----------


def _completion(message: dict[str, Any], finish: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek/deepseek-v4.1-flash-1017-free",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


class _FakeOpenAI(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        type(self).calls += 1
        if type(self).calls == 1:
            body = _completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "get_timezone",
                                "arguments": '{"city": "Tokyo"}',
                            },
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "get_timezone",
                                "arguments": '{"city": "Atlantis"}',
                            },
                        },
                    ],
                },
                "tool_calls",
            )
        else:
            body = _completion(
                {
                    "role": "assistant",
                    "content": "Tokyo is UTC+9; Atlantis is unknown.",
                },
                "stop",
            )
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_: Any) -> None:
        pass


class _CaptureTransport(Transport):
    def __init__(self, options: Any = None) -> None:
        super().__init__(options)
        self.envelopes: list[Any] = []

    def capture_envelope(self, envelope: Any) -> None:
        self.envelopes.append(envelope)

    def flush(self, *args: Any, **kwargs: Any) -> None:
        pass


def _spans(transport: _CaptureTransport) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "span_id" in node and "attributes" in node:
                found.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for env in transport.envelopes:
        for item in env.items:
            payload = (
                item.payload.json
                if item.payload.json is not None
                else json.loads(item.payload.get_bytes() or b"null")
            )
            walk(payload)
    return found


def _a(span: dict[str, Any], key: str) -> Any:
    v = span["attributes"].get(key)
    return v["value"] if isinstance(v, dict) and "value" in v else v


def test_agent_run_produces_agent_chat_and_tool_spans() -> None:
    from openai import OpenAI

    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    transport = _CaptureTransport()
    settings = Settings(
        tokenrouter_api_key="test",
        tokenrouter_base_url=f"http://127.0.0.1:{server.server_port}/v1",
        model="deepseek/deepseek-v4.1-flash-1017-free",
        sentry_dsn="https://public@example.invalid/1",
        sentry_environment="test",
        sentry_release="trace-agent@test",
        prices=PRICES,
    )
    init_sentry(settings)
    sentry_sdk.get_client().transport = transport

    def tz(city: str) -> dict[str, str]:
        if city != "Tokyo":
            raise LookupError(city)
        return {"city": city, "utc_offset": "UTC+9"}

    try:
        client = OpenAI(
            api_key="test", base_url=settings.tokenrouter_base_url, max_retries=0
        )
        result = run_agent(
            client,
            settings.model,
            "Test Agent",
            "sys",
            "Tokyo and Atlantis?",
            [
                Tool(
                    "get_timezone",
                    "tz",
                    {"type": "object", "properties": {"city": {"type": "string"}}},
                    tz,
                )
            ],
        )
        sentry_sdk.flush(timeout=5)
    finally:
        server.shutdown()

    assert result.answer.startswith("Tokyo is UTC+9")
    assert (result.steps, result.tool_calls, result.tool_errors) == (2, 2, 1)
    assert (result.input_tokens, result.output_tokens) == (240, 60)

    spans = _spans(transport)
    ops = [_a(s, "sentry.op") for s in spans]
    assert ops.count("gen_ai.invoke_agent") == 1, ops
    assert ops.count("gen_ai.chat") == 2, ops
    assert ops.count("gen_ai.execute_tool") == 2, ops

    agent = next(s for s in spans if _a(s, "sentry.op") == "gen_ai.invoke_agent")
    assert _a(agent, "gen_ai.agent.name") == "Test Agent"
    assert _a(agent, "trace_agent.tool_errors") == 1
    assert len({s["trace_id"] for s in spans}) == 1

    for chat in (s for s in spans if _a(s, "sentry.op") == "gen_ai.chat"):
        assert chat.get("parent_span_id") == agent["span_id"]
        assert (
            _a(chat, "gen_ai.agent.name") == "Test Agent"
        )  # added by before_send_span
        assert _a(chat, "gen_ai.usage.input_tokens") == 120
        assert (
            _a(chat, "gen_ai.response.model")
            == "deepseek/deepseek-v4.1-flash-1017-free"
        )
        assert _a(chat, "gen_ai.cost.total_tokens") == pytest.approx(
            (120 * 0.075 + 30 * 0.30) / 1e6
        )

    tools = [s for s in spans if _a(s, "sentry.op") == "gen_ai.execute_tool"]
    assert sorted(str(s.get("status")) for s in tools) == ["error", "ok"]


# ---------- DeepSeek cache fields (v2 fix) ----------


class _FakeDeepSeek(BaseHTTPRequestHandler):
    """Answers like DeepSeek: cache hits in prompt_cache_hit_tokens, no prompt_tokens_details."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        body = _completion({"role": "assistant", "content": "ok"}, "stop")
        body["usage"] = {
            "prompt_tokens": 14445,
            "completion_tokens": 24,
            "total_tokens": 14469,
            "prompt_cache_hit_tokens": 14336,
            "prompt_cache_miss_tokens": 109,
        }
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_: Any) -> None:
        pass


def _one_deepseek_chat(fix: bool, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from openai import OpenAI
    from sentry_sdk.integrations import openai as sentry_openai

    from trace_agent import observability

    # undo any earlier patch so each case starts from the stock integration
    monkeypatch.setattr(
        sentry_openai,
        "_calculate_completions_token_usage",
        sentry_openai._calculate_completions_token_usage,
    )
    monkeypatch.setattr(observability, "_CACHE_FIX_ON", False)
    if fix:
        observability.enable_deepseek_cache_fix()

    server = HTTPServer(("127.0.0.1", 0), _FakeDeepSeek)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    transport = _CaptureTransport()
    settings = Settings(
        "t",
        f"http://127.0.0.1:{server.server_port}/v1",
        "deepseek/x",
        "https://p@example.invalid/1",
        "test",
        "t@1",
        PRICES,
    )
    init_sentry(settings)
    sentry_sdk.get_client().transport = transport
    try:
        client = OpenAI(
            api_key="t", base_url=settings.tokenrouter_base_url, max_retries=0
        )
        with sentry_sdk.start_span(name="probe"):
            client.chat.completions.create(
                model="deepseek/x", messages=[{"role": "user", "content": "hi"}]
            )
        sentry_sdk.flush(timeout=5)
    finally:
        server.shutdown()
    return next(s for s in _spans(transport) if _a(s, "sentry.op") == "gen_ai.chat")


def test_stock_integration_misses_deepseek_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _one_deepseek_chat(fix=False, monkeypatch=monkeypatch)
    assert _a(chat, "gen_ai.usage.input_tokens") == 14445
    assert _a(chat, "gen_ai.usage.cache_read.input_tokens") is None
    # cost estimated as if nothing was cached
    assert _a(chat, "gen_ai.cost.total_tokens") == pytest.approx(
        (14445 * 0.075 + 24 * 0.30) / 1e6
    )


def test_cache_fix_records_deepseek_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _one_deepseek_chat(fix=True, monkeypatch=monkeypatch)
    assert _a(chat, "gen_ai.usage.cache_read.input_tokens") == 14336
    expected = (109 * 0.075 + 14336 * 0.0015 + 24 * 0.30) / 1e6
    assert _a(chat, "gen_ai.cost.total_tokens") == pytest.approx(expected)
