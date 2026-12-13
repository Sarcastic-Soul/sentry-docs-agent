"""A small tool-calling agent loop on any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .config import Settings
from .observability import (
    agent_run,
    mark_tool_error,
    report_no_answer,
    set_tool_result,
    tool_span,
)

FINAL_ANSWER_NUDGE = (
    "You have used all your tool steps. Answer the question now using only the pages you have read. "
    "If they do not fully answer it, say what is missing and link the closest pages you found."
)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class AgentResult:
    answer: str
    conversation_id: str
    steps: int
    tool_calls: int
    tool_errors: int
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0
    served_models: set[str] = field(default_factory=set)
    hit_max_steps: bool = False
    # "answered" | "forced_answer" (step limit, then a final no-tools call) | "no_answer"
    outcome: str = ""
    # One record per tool call: name, args, ok, error.
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    # Extra facts from the caller's post-check (also set on the agent span).
    checks: dict[str, Any] = field(default_factory=dict)
    # Conversation so far, without the system prompt: pass back as `history` next turn.
    messages: list[dict[str, Any]] = field(default_factory=list)
    # One record per model call, straight from the provider's raw `usage` (ground truth,
    # independent of what Sentry records).
    calls: list[dict[str, Any]] = field(default_factory=list)


def raw_usage(resp: Any) -> dict[str, Any]:
    """Provider usage as returned, including non-OpenAI fields like DeepSeek's cache counts."""
    usage = resp.usage
    if usage is None:
        return {}
    data = usage.model_dump()
    details = data.get("prompt_tokens_details") or {}
    openai_cached = details.get("cached_tokens")
    deepseek_hit = data.get("prompt_cache_hit_tokens")
    return {
        "prompt_tokens": data.get("prompt_tokens") or 0,
        "completion_tokens": data.get("completion_tokens") or 0,
        "openai_cached_tokens": openai_cached,
        "deepseek_cache_hit_tokens": deepseek_hit,
        "deepseek_cache_miss_tokens": data.get("prompt_cache_miss_tokens"),
        "cached_tokens": (openai_cached or 0) or (deepseek_hit or 0),
    }


def make_client(settings: Settings) -> OpenAI:
    if not settings.tokenrouter_api_key:
        raise SystemExit(
            "TOKENROUTER_API_KEY is not set. Copy app/.env.example to app/.env and fill it in."
        )
    return OpenAI(
        api_key=settings.tokenrouter_api_key,
        base_url=settings.tokenrouter_base_url,
        max_retries=2,
    )


def run_agent(
    client: OpenAI,
    model: str,
    agent_name: str,
    system_prompt: str,
    user_input: str,
    tools: list[Tool],
    *,
    max_steps: int = 6,
    conversation_id: str | None = None,
    temperature: float | None = 0.2,
    history: list[dict[str, Any]] | None = None,
    final_answer_on_limit: bool = False,
    extra_body: dict[str, Any] | None = None,
    post_check: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> AgentResult:
    """Run one user turn. Options (all off = the v1 behaviour):
    final_answer_on_limit: when steps run out, make one more call with tool_choice="none".
    extra_body: provider-specific request fields, e.g. {"thinking": {"type": "disabled"}}.
    post_check: fn(answer, tool_log) -> attributes recorded on the agent span (quality checks).
    """
    by_name = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *(history or []),
        {"role": "user", "content": user_input},
    ]
    started = time.perf_counter()

    with agent_run(
        agent_name,
        user_input,
        conversation_id=conversation_id,
        system_prompt=system_prompt,
        tool_definitions=[s["function"] for s in schemas],
    ) as run:
        result = AgentResult("", run.conversation_id, 0, 0, 0)

        def call_model(msgs: list[dict[str, Any]], **extra: Any) -> Any:
            run.steps += 1
            kwargs: dict[str, Any] = {"model": model, "messages": msgs, **extra}
            if schemas:
                kwargs["tools"] = schemas
            if temperature is not None:
                kwargs["temperature"] = temperature
            if extra_body:
                kwargs["extra_body"] = extra_body
            # Traced automatically by Sentry's OpenAI integration (gen_ai.chat span).
            call_started = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            usage = raw_usage(resp)
            result.calls.append(
                {
                    "step": run.steps,
                    "seconds": round(time.perf_counter() - call_started, 3),
                    "served_model": resp.model,
                    "finish_reason": resp.choices[0].finish_reason,
                    **usage,
                }
            )
            result.input_tokens += usage.get("prompt_tokens", 0)
            result.output_tokens += usage.get("completion_tokens", 0)
            result.cached_tokens += usage.get("cached_tokens", 0)
            if resp.model:
                result.served_models.add(resp.model)
            return resp

        for _ in range(max_steps):
            resp = call_model(messages)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                result.answer = msg.content or ""
                messages.append({"role": "assistant", "content": result.answer})
                break

            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                tool = by_name.get(call.function.name)
                entry: dict[str, Any] = {
                    "name": call.function.name,
                    "args": call.function.arguments,
                    "ok": True,
                }
                with tool_span(
                    run,
                    call.function.name,
                    call.function.arguments,
                    tool.description if tool else "",
                ) as span:
                    try:
                        if tool is None:
                            raise KeyError(f"unknown tool {call.function.name!r}")
                        args = json.loads(call.function.arguments or "{}")
                        entry["args"] = args
                        output = tool.fn(**args)
                    except Exception as exc:  # noqa: BLE001 - report to the model, keep the run going
                        mark_tool_error(run, span, exc)
                        output = {"error": f"{type(exc).__name__}: {exc}"}
                        entry.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                    set_tool_result(span, output)
                result.tool_log.append(entry)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": output
                        if isinstance(output, str)
                        else json.dumps(output),
                    }
                )
        else:
            result.hit_max_steps = True
            run.set("hit_max_steps", True)
            if final_answer_on_limit:
                # One last call, tools off. The nudge is not kept in the history.
                resp = call_model(
                    [*messages, {"role": "user", "content": FINAL_ANSWER_NUDGE}],
                    tool_choice="none",
                )
                result.answer = resp.choices[0].message.content or ""
                messages.append({"role": "assistant", "content": result.answer})

        if not result.answer.strip():
            result.outcome = "no_answer"
        else:
            result.outcome = "forced_answer" if result.hit_max_steps else "answered"
        run.set("outcome", result.outcome)
        if post_check:
            result.checks = post_check(result.answer, result.tool_log)
            for key, value in result.checks.items():
                run.set(key, value)
        if result.outcome == "no_answer":
            report_no_answer(run, user_input)

        run.finish(result.answer)
        result.steps, result.tool_calls, result.tool_errors = (
            run.steps,
            run.tool_calls,
            run.tool_errors,
        )

    result.seconds = time.perf_counter() - started
    result.messages = messages[1:]
    return result
