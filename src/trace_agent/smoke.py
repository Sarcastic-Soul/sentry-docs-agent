"""Setup check: is TokenRouter reachable, does the model call tools, does Sentry get a trace.

Run:  uv run trace-agent                 (model + tool call + trace)
      uv run trace-agent --test-error    (just send one test error to Sentry)
"""

from __future__ import annotations

import sys
import time

import sentry_sdk

from .agent import Tool, make_client, run_agent
from .config import load_settings
from .observability import init_sentry

# Synthetic data only: prompts and tool results are sent to Sentry.
_CITY_TIMES = {
    "tokyo": "UTC+9",
    "london": "UTC+0",
    "new york": "UTC-5",
    "mumbai": "UTC+5:30",
}


def _timezone(city: str) -> dict[str, str]:
    key = city.strip().lower()
    if key not in _CITY_TIMES:
        raise LookupError(f"no timezone for {city!r}")
    return {"city": city, "utc_offset": _CITY_TIMES[key]}


SMOKE_TOOLS = [
    Tool(
        name="get_timezone",
        description="Get the UTC offset for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Tokyo"}
            },
            "required": ["city"],
        },
        fn=_timezone,
    )
]


def main() -> None:
    settings = load_settings()
    sending = init_sentry(settings)
    print(f"model    : {settings.model}")
    print(f"endpoint : {settings.tokenrouter_base_url}")
    print(
        f"sentry   : {'ON  release=' + settings.sentry_release if sending else 'OFF (SENTRY_DSN empty, nothing sent)'}"
    )

    if "--test-error" in sys.argv:
        # Uncaught on purpose: Sentry's excepthook integration reports it, as it
        # would any real crash in this app.
        raise RuntimeError(f"Sentry test error {int(time.time())}")

    client = make_client(settings)

    # 1. Plain call: what the gateway returns.
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=settings.model,
        messages=[{"role": "user", "content": "Reply with exactly: pong"}],
    )
    print("\n[1] plain chat")
    print(f"  latency       : {time.perf_counter() - t0:.2f}s")
    print(f"  served model  : {resp.model}")
    print(f"  finish_reason : {resp.choices[0].finish_reason}")
    print(f"  usage         : {resp.usage.model_dump() if resp.usage else None}")
    print(f"  reply         : {resp.choices[0].message.content!r}")

    # 2. Tool calling through the traced agent loop.
    result = run_agent(
        client,
        settings.model,
        agent_name="Smoke Test Agent",
        system_prompt="You answer timezone questions. Always use the get_timezone tool; never guess.",
        user_input="What are the UTC offsets of Tokyo and Mumbai?",
        tools=SMOKE_TOOLS,
    )
    print("\n[2] agent run with tools")
    print(f"  conversation  : {result.conversation_id}")
    print(
        f"  steps         : {result.steps}   tool calls: {result.tool_calls}   tool errors: {result.tool_errors}"
    )
    print(
        f"  tokens        : in={result.input_tokens} (cached {result.cached_tokens}) out={result.output_tokens}"
    )
    print(f"  served models : {sorted(result.served_models)}")
    print(
        f"  latency       : {result.seconds:.2f}s   hit_max_steps: {result.hit_max_steps}"
    )
    print(f"  answer        : {result.answer!r}")
    if result.tool_calls == 0:
        print(
            "  WARNING: model made no tool calls. Tool calling may not work on this model."
        )

    if sending:
        sentry_sdk.flush(timeout=10)
        print(
            "\nSent. In Sentry: Explore -> Traces (AI Spans), and Dashboards -> AI Agents."
        )
