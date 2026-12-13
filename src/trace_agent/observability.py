"""Sentry setup and agent-span helpers.

Model calls are traced by Sentry's built-in OpenAI integration (TokenRouter
speaks the OpenAI API). This module adds what that integration can't know:

* the `gen_ai.invoke_agent` span around one agent run (needed for the
  AI Agents dashboard),
* `gen_ai.execute_tool` spans for our own tools,
* `gen_ai.agent.name` on the auto-made chat spans, so usage splits per agent,
* `gen_ai.cost.*`, because the free model is priced at $0 and its name isn't
  in models.dev / OpenRouter, so Sentry would otherwise show cost = 0.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import sentry_sdk
import sentry_sdk.ai
from sentry_sdk.integrations.logging import LoggingIntegration

from .config import Prices, Settings

# span_id of an open invoke_agent span -> agent name. Lets the span hook
# label child chat spans made by the OpenAI integration.
_AGENT_BY_SPAN: dict[str, str] = {}
_PRICES: Prices | None = None

MODEL_SPAN_OPS = {"gen_ai.chat", "gen_ai.text_completion", "gen_ai.generate_content"}


def _attr(value: Any) -> Any:
    """Span attributes may be raw values or {"value": ..., "type": ...}."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _num(value: Any) -> float:
    value = _attr(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def estimate_cost(attrs: dict[str, Any], prices: Prices) -> dict[str, float] | None:
    """Turn gen_ai.usage.* on a span into gen_ai.cost.* (USD). None if no tokens."""
    input_tokens = _num(attrs.get("gen_ai.usage.input_tokens"))
    output_tokens = _num(attrs.get("gen_ai.usage.output_tokens"))
    if input_tokens <= 0 and output_tokens <= 0:
        return None
    # cached tokens are a subset of input tokens; clamp so bad data can't go negative
    cached = min(_num(attrs.get("gen_ai.usage.cache_read.input_tokens")), input_tokens)

    input_cost = (
        (input_tokens - cached) * prices.input_per_m
        + cached * prices.cached_input_per_m
    ) / 1e6
    cache_cost = cached * prices.cached_input_per_m / 1e6
    output_cost = output_tokens * prices.output_per_m / 1e6
    return {
        "gen_ai.cost.input_tokens": input_cost,
        "gen_ai.cost.cache_read.input_tokens": cache_cost,
        "gen_ai.cost.output_tokens": output_cost,
        "gen_ai.cost.total_tokens": input_cost + output_cost,
    }


def before_send_span(span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    attrs = span.get("attributes") or {}
    if _attr(attrs.get("sentry.op")) not in MODEL_SPAN_OPS:
        return span

    if "gen_ai.agent.name" not in attrs:
        agent = _AGENT_BY_SPAN.get(span.get("parent_span_id") or "")
        if agent:
            attrs["gen_ai.agent.name"] = agent

    if _RESPONSE_FIX_ON:
        _clean_chat_output(attrs)

    has_cost = isinstance(_attr(attrs.get("gen_ai.cost.total_tokens")), (int, float))
    if _PRICES is not None and not has_cost:
        cost = estimate_cost(attrs, _PRICES)
        if cost:
            attrs.update(cost)
            attrs["trace_agent.cost_source"] = "estimate:paid-twin-price"

    span["attributes"] = attrs
    return span


_RESPONSE_FIX_ON = False


def enable_response_text_fix() -> None:
    """Instrumentation fix (F8): for Chat Completions, Sentry's OpenAI integration stores the
    whole message object as `gen_ai.response.text`, with None values as the string "None".
    A tool-calling turn then shows "None" as the model's reply, and the tool calls and the
    model's reasoning (`reasoning_content`) are buried in that blob. This splits it into
    response text, tool calls and output messages with a separate reasoning part."""
    global _RESPONSE_FIX_ON
    _RESPONSE_FIX_ON = True


def _none(v: Any) -> bool:
    return v is None or v == "None" or v == ""


def _clean_chat_output(attrs: dict[str, Any]) -> None:
    raw = _attr(attrs.get("gen_ai.response.text"))
    if not isinstance(raw, str) or not raw.lstrip().startswith(("{", "[")):
        return
    try:
        parsed = json.loads(raw)
    except ValueError:
        return
    messages = parsed if isinstance(parsed, list) else [parsed]
    if not all(isinstance(m, dict) and "role" in m for m in messages):
        return
    texts, calls, out = [], [], []
    for m in messages:
        parts: list[dict[str, Any]] = []
        if not _none(m.get("reasoning_content")):
            parts.append({"type": "reasoning", "content": m["reasoning_content"]})
        if not _none(m.get("content")):
            texts.append(m["content"])
            parts.append({"type": "text", "content": m["content"]})
        tcs = m.get("tool_calls")
        tcs = [tcs] if isinstance(tcs, dict) else (tcs if isinstance(tcs, list) else [])
        for tc in tcs:
            fn = tc.get("function") or {}
            call = {
                "type": "tool_call",
                "id": tc.get("id"),
                "name": fn.get("name"),
                "arguments": fn.get("arguments"),
            }
            calls.append(call)
            parts.append(call)
        out.append({"role": "assistant", "parts": parts})
    if texts:
        attrs["gen_ai.response.text"] = (
            json.dumps(texts) if len(texts) > 1 else texts[0]
        )
    else:
        attrs.pop("gen_ai.response.text", None)
    if calls:
        attrs["gen_ai.response.tool_calls"] = json.dumps(calls)
    attrs["gen_ai.output.messages"] = json.dumps(out)


_CACHE_FIX_ON = False


def enable_deepseek_cache_fix() -> None:
    """v2 instrumentation fix: record DeepSeek-style prompt cache hits on gen_ai.chat spans.

    Sentry's OpenAI integration only reads `usage.prompt_tokens_details.cached_tokens`
    (OpenAI's field). DeepSeek, and gateways that pass its usage through, report cache
    hits as `usage.prompt_cache_hit_tokens` instead, so `gen_ai.usage.cache_read.input_tokens`
    is never set: Token Types shows 0% cached and cost is estimated as if nothing was cached.
    This wraps the integration's usage function and fills the attribute from DeepSeek's
    field when OpenAI's is missing. Same idea as a one-line upstream fix.
    """
    global _CACHE_FIX_ON
    if _CACHE_FIX_ON:
        return
    from sentry_sdk.integrations import openai as sentry_openai

    original = sentry_openai._calculate_completions_token_usage

    def patched(
        messages: Any, response: Any, span: Any, *args: Any, **kwargs: Any
    ) -> None:
        original(messages, response, span, *args, **kwargs)
        usage = getattr(response, "usage", None)
        if (
            usage is None and len(args) >= 2
        ):  # streaming: total usage is passed separately
            usage = args[1]
        hit = getattr(usage, "prompt_cache_hit_tokens", None)
        if hit is None and usage is not None:
            hit = (getattr(usage, "model_extra", None) or {}).get(
                "prompt_cache_hit_tokens"
            )
        if isinstance(hit, int) and hit > 0:
            current = (span.get_attributes() or {}).get(
                "gen_ai.usage.cache_read.input_tokens"
            )
            if not current:
                span.set_attribute("gen_ai.usage.cache_read.input_tokens", hit)

    sentry_openai._calculate_completions_token_usage = patched
    _CACHE_FIX_ON = True


def init_sentry(settings: Settings) -> bool:
    """Start the Sentry SDK. Returns True if events will actually be sent."""
    global _PRICES
    _PRICES = settings.prices
    sentry_sdk.init(
        dsn=settings.sentry_dsn or None,
        release=settings.sentry_release,
        environment=settings.sentry_environment,
        # Every run is kept: low volume, and the write-up needs all of them.
        traces_sample_rate=1.0,
        # Prompts / outputs on: Conversations needs them. Use synthetic data only.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        before_send_span=before_send_span,
        integrations=[LoggingIntegration(level=logging.INFO)],
        _experiments={"agent_setup_complete": True},
    )
    return bool(settings.sentry_dsn)


def _msg(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


@dataclass
class AgentRun:
    agent_name: str
    conversation_id: str
    span: Any
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def set(self, key: str, value: Any) -> None:
        """Domain fact on the agent span, e.g. run.set("retries", 2)."""
        self.span.set_attribute(f"trace_agent.{key}", value)

    def finish(self, output_text: str) -> None:
        self.span.set_attribute(
            "gen_ai.output.messages", json.dumps([_msg("assistant", output_text)])
        )


@contextmanager
def agent_run(
    agent_name: str,
    user_input: str,
    *,
    conversation_id: str | None = None,
    user_id: str = "demo-user",
    system_prompt: str | None = None,
    tool_definitions: list[dict[str, Any]] | None = None,
) -> Iterator[AgentRun]:
    """One agent run = one new trace with an invoke_agent root span."""
    conversation_id = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
    with sentry_sdk.isolation_scope():
        sentry_sdk.new_trace()
        sentry_sdk.ai.set_conversation_id(conversation_id)
        sentry_sdk.set_user({"id": user_id})

        attributes: dict[str, Any] = {
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_name,
            "gen_ai.input.messages": json.dumps([_msg("user", user_input)]),
        }
        if system_prompt:
            attributes["gen_ai.system_instructions"] = system_prompt
        if tool_definitions:
            attributes["gen_ai.tool.definitions"] = json.dumps(tool_definitions)

        with sentry_sdk.start_span(
            name=f"invoke_agent {agent_name}", attributes=attributes
        ) as span:
            run = AgentRun(
                agent_name=agent_name, conversation_id=conversation_id, span=span
            )
            _AGENT_BY_SPAN[span.span_id] = agent_name
            try:
                yield run
            except Exception:
                span.status = "error"
                raise
            finally:
                span.set_attribute("trace_agent.steps", run.steps)
                span.set_attribute("trace_agent.tool_calls", run.tool_calls)
                span.set_attribute("trace_agent.tool_errors", run.tool_errors)
                _AGENT_BY_SPAN.pop(span.span_id, None)


@contextmanager
def tool_span(
    run: AgentRun, tool_name: str, arguments: Any, description: str = ""
) -> Iterator[Any]:
    """execute_tool span. Raise inside it, or call mark_tool_error(), to count a tool error."""
    run.tool_calls += 1
    attributes: dict[str, Any] = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.agent.name": run.agent_name,
        "gen_ai.tool.name": tool_name,
        "gen_ai.tool.call.arguments": arguments
        if isinstance(arguments, str)
        else json.dumps(arguments),
    }
    if description:
        attributes["gen_ai.tool.description"] = description
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}", attributes=attributes
    ) as span:
        try:
            yield span
        except Exception as exc:
            mark_tool_error(run, span, exc)
            raise


def mark_tool_error(run: AgentRun, span: Any, exc: BaseException | str) -> None:
    """Flag a tool span as failed (fills the Tool Errors widget) without raising."""
    run.tool_errors += 1
    span.status = "error"
    span.set_attribute(
        "sentry.status.message", repr(exc) if isinstance(exc, BaseException) else exc
    )
    span.set_attribute(
        "error.type",
        type(exc).__name__ if isinstance(exc, BaseException) else "ToolError",
    )


def report_no_answer(run: AgentRun, user_input: str) -> None:
    """A turn that ends without an answer is a failure for the user, even if every span
    succeeded. Mark the agent span as failed and open one Sentry issue per agent for it
    (linked to this trace), so it shows up in Issues and can alert."""
    run.span.status = "error"
    run.span.set_attribute("sentry.status.message", "agent returned no answer")
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = ["agent-no-answer", run.agent_name]
        scope.set_tag("gen_ai.agent.name", run.agent_name)
        scope.set_tag("trace_agent.steps", str(run.steps))
        scope.set_context(
            "agent_turn",
            {
                "question": user_input[:500],
                "steps": run.steps,
                "tool_calls": run.tool_calls,
                "conversation_id": run.conversation_id,
            },
        )
        sentry_sdk.capture_message(
            f"{run.agent_name} returned no answer", level="error"
        )


def set_tool_result(span: Any, result: Any) -> None:
    span.set_attribute(
        "gen_ai.tool.call.result",
        result if isinstance(result, str) else json.dumps(result),
    )
