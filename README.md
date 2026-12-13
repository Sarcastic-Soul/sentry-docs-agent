# Docs Agent, traced with Sentry

A small AI agent that answers "how do I set this up?" questions from any docs site that publishes
an `llms.txt` (Sentry, Stripe, Supabase, Cloudflare, Pydantic are configured). It searches the
docs, reads the right pages and answers with code and links.

Every model call, tool call and token count goes to **Sentry Agent Tracing**. I used those traces
to find and fix problems across 7 releases (`docs-agent@v1` to `@v7`), including two bugs in how
Sentry's own OpenAI integration records DeepSeek responses.

Built for the [DEV Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

- **Model:** `deepseek/deepseek-v4.1-flash-1017-free` through [TokenRouter](https://www.tokenrouter.com)
  (OpenAI-compatible).
- **Harness:** a small Python tool-calling loop (`src/trace_agent/agent.py`) with two tools,
  `search_docs` and `read_doc`.
- **Tracing:** `sentry-sdk` 3.1 (span streaming) + its OpenAI integration.

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env      # add your TokenRouter key; SENTRY_DSN is optional
uv sync
uv run docs-agent --site sentry --version v6 chat      # ask questions
uv run docs-agent sites                                # list docs sites
```

Leave `SENTRY_DSN` empty to run without sending anything to Sentry.

## Versions

Each version is a Sentry release, so the same benchmark can be compared release by release.

| release | change | flag |
|---|---|---|
| v1 | as first built | |
| v2 | record DeepSeek prompt-cache hits (Sentry showed 0% cached) and clean up response text ("None" replies) | `--cache-fix` |
| v3 | complete docs index (Sentry's `sitemap.md` has no framework guides) + platform filter + `read_doc` `.txt` fix | `--search-v3` |
| v4 | "when to stop" rule + forced final answer at the step limit (empty answers) | `--loop-v4` |
| v5 | model thinking off (34% faster, same graded quality) | `--no-thinking` |
| v6 | platform filter falls back to unfiltered search when it matches nothing (regression on Stripe) | `--search-fallback` |
| v7 | add `sitemap.xml` pages that `llms.txt` leaves out (Stripe: 485 to 3,743 pages); curated pages keep the top 5 search slots | `--sitemap-index` |

`--version vN` sets all flags up to that version and the release name `docs-agent@vN`.

## Benchmark and reports

```bash
uv run docs-agent --site sentry --version v6 bench --workers 3   # 20 conversations x 3 turns
uv run python -m trace_agent.report                              # provider truth vs what Sentry recorded
uv run python -m trace_agent.judge runs/sentry/docs-agent_v6/<file>.jsonl   # LLM-graded answer quality
uv run python -m trace_agent.sentry_quality docs-agent@v1        # citation checks from Sentry's stored data
```

- `bench/<site>.json`: scripted conversations.
- `runs/<site>/<release>/*.jsonl`: one row per turn, with raw provider usage per model call
  (including DeepSeek's cache fields), tool calls, answer and checks.
- `runs/judged/`: grades.

## What goes to Sentry

| What | Span / event | Source |
|---|---|---|
| agent turn | `gen_ai.invoke_agent` (one trace per turn) | `observability.agent_run` |
| model call | `gen_ai.chat` | Sentry's OpenAI integration, plus agent name and cost from `before_send_span` |
| tool call | `gen_ai.execute_tool`, failed status on errors | `observability.tool_span` |
| conversation | `gen_ai.conversation.id` on every span | `sentry_sdk.ai.set_conversation_id` |
| turn with no answer | agent span failed + issue "<agent> returned no answer" | `observability.report_no_answer` |
| cost | `gen_ai.cost.*` at the paid twin's prices (the free model is $0) | `observability.estimate_cost` |

Instrumentation fixes for DeepSeek on the OpenAI integration (both on with `--cache-fix`):

- `enable_deepseek_cache_fix()`: DeepSeek reports cache hits as `usage.prompt_cache_hit_tokens`;
  the integration only reads OpenAI's `prompt_tokens_details.cached_tokens`.
- `enable_response_text_fix()`: for Chat Completions the integration stores the whole message
  object as `gen_ai.response.text` (`"None"` for tool-calling turns); this splits it into text,
  tool calls and reasoning.

## Project page

`site/index.html` is a one-page write-up of the results, styled like Sentry's own UI. Open it in a
browser; it has no build step.

## Tests

```bash
uv run pytest -q
```

Uses a fake OpenAI-compatible server and a capturing Sentry transport: no network, no keys.
