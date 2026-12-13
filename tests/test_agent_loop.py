"""Step-limit behaviour (F3): v1 returns no answer and must now be visible in Sentry;
v4 forces a final answer instead."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest
import sentry_sdk
from openai import OpenAI
from test_tracing import PRICES, _a, _CaptureTransport, _completion, _spans

from trace_agent.agent import FINAL_ANSWER_NUDGE, Tool, run_agent
from trace_agent.config import Settings
from trace_agent.observability import init_sentry


class _NeverStops(BaseHTTPRequestHandler):
    """Always asks for another search, unless tools are switched off."""

    requests: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        type(self).requests.append(req)
        if req.get("tool_choice") == "none":
            body = _completion(
                {"role": "assistant", "content": "Best answer from the pages read."},
                "stop",
            )
        else:
            n = len(type(self).requests)
            body = _completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{n}",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"q": "x"}'},
                        }
                    ],
                },
                "tool_calls",
            )
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_: Any) -> None:
        pass


def _run(
    final_answer_on_limit: bool,
) -> tuple[Any, list[dict[str, Any]], _CaptureTransport]:
    _NeverStops.requests = []
    server = HTTPServer(("127.0.0.1", 0), _NeverStops)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    init_sentry(
        Settings(
            "test",
            base,
            "m",
            "https://public@example.invalid/1",
            "test",
            "loop@test",
            PRICES,
        )
    )
    transport = _CaptureTransport()
    sentry_sdk.get_client().transport = transport
    try:
        result = run_agent(
            OpenAI(api_key="test", base_url=base, max_retries=0),
            "m",
            "Loop Agent",
            "sys",
            "question?",
            [
                Tool(
                    "search",
                    "s",
                    {"type": "object", "properties": {"q": {"type": "string"}}},
                    lambda q: ["page"],
                )
            ],
            max_steps=3,
            final_answer_on_limit=final_answer_on_limit,
            post_check=lambda answer, log: {
                "answer_chars": len(answer),
                "tool_log_len": len(log),
            },
        )
        sentry_sdk.flush(timeout=5)
    finally:
        server.shutdown()
    return result, _spans(transport), transport


def _events(transport: _CaptureTransport) -> list[dict[str, Any]]:
    out = []
    for env in transport.envelopes:
        for item in env.items:
            if item.type == "event":
                out.append(item.payload.json)
    return out


def test_v1_step_limit_gives_no_answer_and_sentry_sees_it() -> None:
    result, spans, transport = _run(final_answer_on_limit=False)
    assert (
        result.hit_max_steps and result.answer == "" and result.outcome == "no_answer"
    )
    assert result.checks == {"answer_chars": 0, "tool_log_len": 3}
    agent = next(s for s in spans if _a(s, "sentry.op") == "gen_ai.invoke_agent")
    assert agent["status"] == "error"
    assert _a(agent, "trace_agent.outcome") == "no_answer"
    assert _a(agent, "trace_agent.tool_log_len") == 3
    events = _events(transport)
    assert [
        e["message"] if "message" in e else e.get("logentry", {}).get("message")
        for e in events
    ] == ["Loop Agent returned no answer"]
    assert events[0]["fingerprint"] == ["agent-no-answer", "Loop Agent"]
    assert events[0]["contexts"]["trace"]["trace_id"] == agent["trace_id"]


def test_v4_step_limit_forces_final_answer() -> None:
    result, spans, transport = _run(final_answer_on_limit=True)
    assert result.hit_max_steps and result.outcome == "forced_answer"
    assert result.answer == "Best answer from the pages read."
    assert result.steps == 4  # 3 tool rounds + 1 final call
    last = _NeverStops.requests[-1]
    assert (
        last["tool_choice"] == "none"
        and last["messages"][-1]["content"] == FINAL_ANSWER_NUDGE
    )
    assert all(
        m.get("content") != FINAL_ANSWER_NUDGE for m in result.messages
    )  # nudge not kept
    assert result.messages[-1] == {
        "role": "assistant",
        "content": "Best answer from the pages read.",
    }
    agent = next(s for s in spans if _a(s, "sentry.op") == "gen_ai.invoke_agent")
    assert (
        agent["status"] == "ok" and _a(agent, "trace_agent.outcome") == "forced_answer"
    )
    assert _events(transport) == []


def test_check_answer_flags_unread_and_made_up_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trace_agent.docs import SITES
    from trace_agent.docs_agent import DocsAgent

    agent = DocsAgent(SITES["sentry"])
    monkeypatch.setattr(agent.checker, "exists", lambda url: "made-up" not in url)
    answer = (
        "See https://docs.sentry.io/platforms/python/tracing/ and "
        "(https://docs.sentry.io/product/alerts.md), also https://docs.sentry.io/made-up/page.md."
    )
    log = [
        {
            "name": "read_doc",
            "ok": True,
            "args": {"url": "https://docs.sentry.io/platforms/python/tracing.md"},
        }
    ]
    checks = agent.check_answer(answer, log, read_before=set())
    assert (checks["cited_urls"], checks["cited_unread"], checks["cited_missing"]) == (
        3,
        2,
        1,
    )
    assert json.loads(checks["cited_missing_list"]) == [
        "https://docs.sentry.io/made-up/page"
    ]


# ---------- F8: response text cleanup ----------


class _Reasoner(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        type(self).calls += 1
        if type(self).calls == 1:
            msg = {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Need the docs first.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "x"}'},
                    }
                ],
            }
            body = _completion(msg, "tool_calls")
        else:
            body = _completion(
                {
                    "role": "assistant",
                    "content": "Done.",
                    "reasoning_content": "Enough info.",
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


@pytest.mark.parametrize("fix", [False, True])
def test_response_text_fix(fix: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from trace_agent import observability

    monkeypatch.setattr(observability, "_RESPONSE_FIX_ON", fix)
    _Reasoner.calls = 0
    server = HTTPServer(("127.0.0.1", 0), _Reasoner)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    init_sentry(
        Settings(
            "test",
            base,
            "m",
            "https://public@example.invalid/1",
            "test",
            "f8@test",
            PRICES,
        )
    )
    transport = _CaptureTransport()
    sentry_sdk.get_client().transport = transport
    try:
        run_agent(
            OpenAI(api_key="test", base_url=base, max_retries=0),
            "m",
            "F8 Agent",
            "sys",
            "q?",
            [
                Tool(
                    "search",
                    "s",
                    {"type": "object", "properties": {"q": {"type": "string"}}},
                    lambda q: "page",
                )
            ],
        )
        sentry_sdk.flush(timeout=5)
    finally:
        server.shutdown()
    chats = [s for s in _spans(transport) if _a(s, "sentry.op") == "gen_ai.chat"]
    first, second = chats[0], chats[1]
    if not fix:
        assert '"content": "None"' in _a(first, "gen_ai.response.text")  # the bug
        return
    assert _a(first, "gen_ai.response.text") is None
    assert json.loads(_a(first, "gen_ai.response.tool_calls"))[0]["name"] == "search"
    parts = json.loads(_a(first, "gen_ai.output.messages"))[0]["parts"]
    assert [p["type"] for p in parts] == ["reasoning", "tool_call"]
    assert _a(second, "gen_ai.response.text") == "Done."
