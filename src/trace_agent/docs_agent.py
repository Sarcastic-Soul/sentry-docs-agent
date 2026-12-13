"""Docs Agent: answers setup questions from any docs site that publishes llms.txt.

  uv run docs-agent --site sentry chat
  uv run docs-agent --site sentry --release docs-agent@v1 bench [--limit N] [--workers N]
  uv run docs-agent sites                         # list configured sites

Versions (one Sentry release each; `--version vN` sets the flags and the release name):
  v1  as first built
  v2  + --cache-fix    Sentry records DeepSeek prompt-cache hits (instrumentation only;
                       since v5 also cleans up response text: F8)
  v3  + --search-v3    complete docs index + platform filter + read_doc .txt fix
  v4  + --loop-v4      stop rule in the prompt + forced final answer at the step limit
  v5  + --no-thinking  model thinking off (experiment)
  v6  + --search-fallback  platform filter with no matches falls back to an unfiltered search
  v7  + --sitemap-index    add sitemap.xml pages the site's llms.txt leaves out (Stripe)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import sentry_sdk

from .agent import Tool, make_client, run_agent
from .config import APP_DIR, load_settings
from .docs import SITES, DocsSource, Site, normalize_url
from .observability import (
    enable_deepseek_cache_fix,
    enable_response_text_fix,
    init_sentry,
)

BENCH_DIR = APP_DIR / "bench"
RUNS_DIR = APP_DIR / "runs"
VERSIONS: dict[str, dict[str, bool]] = {
    "v1": {},
    "v2": {"cache_fix": True},
    "v3": {"cache_fix": True, "search_v3": True},
    "v4": {"cache_fix": True, "search_v3": True, "loop_v4": True},
    "v5": {"cache_fix": True, "search_v3": True, "loop_v4": True, "no_thinking": True},
    "v6": {
        "cache_fix": True,
        "search_v3": True,
        "loop_v4": True,
        "no_thinking": True,
        "search_fallback": True,
    },
    "v7": {
        "cache_fix": True,
        "search_v3": True,
        "loop_v4": True,
        "no_thinking": True,
        "search_fallback": True,
        "sitemap_index": True,
    },
}


@dataclass
class DocsAgent:
    site: Site
    search_v3: bool = False
    loop_v4: bool = False
    no_thinking: bool = False
    search_fallback: bool = False
    sitemap_index: bool = False
    source: DocsSource = field(init=False)
    checker: DocsSource = field(
        init=False
    )  # full index, used only to check cited links

    def __post_init__(self) -> None:
        mode = "basic"
        if self.search_v3:
            mode = "sitemap" if self.sitemap_index else "full"
        self.source = DocsSource(self.site, index_mode=mode)
        self.checker = DocsSource(self.site, index_mode="full")

    @property
    def name(self) -> str:
        return f"{self.site.name} Docs Agent"

    def system_prompt(self) -> str:
        s = self.site
        return f"""You are the {s.name} Docs Assistant. You help developers set up and use {s.name} by answering their questions from {s.name}'s official documentation ({s.host}).

Today's date: {dt.date.today().isoformat()}.

How to work:
1. Use search_docs to find the relevant pages, then read_doc to read them before you answer.{self._stop_rule()}
2. Answer only from the docs you read. If the docs don't cover something, say so.
3. Keep answers short and practical. Include code snippets when they help.
4. End with the doc URLs you used."""

    def _stop_rule(self) -> str:
        if not self.loop_v4:
            return ""
        return (
            " Usually 1-2 searches and 1-3 pages are enough: stop once the pages you read answer the question."
            " If your searches keep returning the same pages, stop searching and answer from what you have."
        )

    def _search_v3(self, query: str, platform: str | None = None) -> Any:
        results = self.source.search(query, platform=platform)
        if platform and not results and self.search_fallback:
            # v6: the platform filter assumes Sentry-style URLs (platforms/<name>/...). On other sites
            # it can match nothing; fall back instead of returning an empty list.
            return {
                "note": f"No pages matched platform '{platform}'. Showing results without the platform filter.",
                "results": self.source.search(query),
            }
        return results

    def tools(self) -> list[Tool]:
        s, src = self.site, self.source
        read_doc = Tool(
            name="read_doc",
            description=f"Read one {s.name} documentation page as {'Markdown' if s.md_suffix else 'text'}. Use a URL returned by search_docs.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": f"A https://{s.host}/... URL",
                    }
                },
                "required": ["url"],
            },
            fn=lambda url: src.read(url),
        )
        if not self.search_v3:  # v1/v2: as first shipped
            search = Tool(
                name="search_docs",
                description=f"Search {s.name}'s documentation index. Returns matching pages with title, URL, section and a one-line summary.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"Keywords, e.g. '{s.query_example}'",
                        }
                    },
                    "required": ["query"],
                },
                fn=lambda query: src.search(query),
            )
        else:  # v3: complete index + optional platform filter
            example = "agent tracing openai" if s.key == "sentry" else s.query_example
            platforms = (
                "python, node, nextjs, django, react-native"
                if s.key == "sentry"
                else "python, node, react"
            )
            search = Tool(
                name="search_docs",
                description=(
                    f"Search {s.name}'s documentation index. Returns matching pages with title, URL, section and a "
                    "one-line summary. Pass `platform` when the user names a language or framework."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"Keywords, e.g. '{example}'",
                        },
                        "platform": {
                            "type": "string",
                            "description": f"Optional language or framework to filter platform pages, e.g. {platforms}.",
                        },
                    },
                    "required": ["query"],
                },
                fn=self._search_v3,
            )
        return [search, read_doc]

    def check_answer(
        self, answer: str, tool_log: list[dict[str, Any]], read_before: set[str]
    ) -> dict[str, Any]:
        """Cheap quality checks, recorded on the agent span:
        cited_urls: links to this docs site in the answer
        cited_unread: cited pages the agent never read in this conversation
        cited_missing: cited pages that don't exist (made-up links)"""
        host = re.escape(self.site.host)
        cited = {
            normalize_url(u.rstrip(".,;:'\"`*_"))
            for u in re.findall(rf"https?://{host}/[^\s)\]>\"'`]+", answer)
        }
        read = read_before | {
            normalize_url(e["args"]["url"])
            for e in tool_log
            if e["name"] == "read_doc"
            and e["ok"]
            and isinstance(e.get("args"), dict)
            and "url" in e["args"]
        }
        unread = sorted(cited - read)
        missing = [u for u in unread[:8] if not self.checker.exists(u)]
        return {
            "answer_chars": len(answer),
            "cited_urls": len(cited),
            "cited_unread": len(unread),
            "cited_missing": len(missing),
            "cited_missing_list": json.dumps(missing),
        }

    def ask(
        self,
        client: Any,
        model: str,
        question: str,
        *,
        conversation_id: str,
        history: list[dict[str, Any]],
        read_before: set[str] | None = None,
    ) -> Any:
        read_before = read_before if read_before is not None else set()
        return run_agent(
            client,
            model,
            self.name,
            self.system_prompt(),
            question,
            self.tools(),
            max_steps=8,
            conversation_id=conversation_id,
            history=history,
            final_answer_on_limit=self.loop_v4,
            extra_body={"thinking": {"type": "disabled"}} if self.no_thinking else None,
            post_check=lambda answer, log: self.check_answer(answer, log, read_before),
        )


def _setup(args: argparse.Namespace) -> tuple[Any, Any, bool, DocsAgent]:
    if args.version:
        for flag, on in VERSIONS[args.version].items():
            setattr(args, flag, getattr(args, flag) or on)
        args.release = args.release or f"docs-agent@{args.version}"
    if args.release:
        os.environ["SENTRY_RELEASE"] = args.release
    settings = load_settings()
    if args.cache_fix:  # Sentry instrumentation fixes (don't change agent behaviour)
        enable_deepseek_cache_fix()
        enable_response_text_fix()
    sending = init_sentry(settings)
    agent = DocsAgent(
        SITES[args.site],
        search_v3=args.search_v3,
        loop_v4=args.loop_v4,
        no_thinking=args.no_thinking,
        search_fallback=args.search_fallback,
        sitemap_index=args.sitemap_index,
    )
    return settings, make_client(settings), sending, agent


def run_conversation(
    agent: DocsAgent,
    client: Any,
    model: str,
    conv: dict[str, Any],
    release: str,
    user_id: str,
) -> list[dict[str, Any]]:
    """Run every turn of one scripted conversation. Returns one row per turn."""
    conversation_id = f"conv_{conv['id']}_{uuid.uuid4().hex[:6]}"
    history: list[dict[str, Any]] = []
    read_so_far: set[str] = set()
    rows = []
    for turn, question in enumerate(conv["turns"], start=1):
        sentry_sdk.set_user({"id": user_id})
        result = agent.ask(
            client,
            model,
            question,
            conversation_id=conversation_id,
            history=history,
            read_before=set(read_so_far),
        )
        history = result.messages
        read_so_far |= {
            normalize_url(e["args"]["url"])
            for e in result.tool_log
            if e["name"] == "read_doc"
            and e["ok"]
            and isinstance(e.get("args"), dict)
            and "url" in e["args"]
        }
        rows.append(
            {
                "site": agent.site.key,
                "agent": agent.name,
                "release": release,
                "conversation": conv["id"],
                "conversation_id": conversation_id,
                "turn": turn,
                "question": question,
                "answer_chars": len(result.answer),
                "seconds": round(result.seconds, 3),
                "steps": result.steps,
                "tool_calls": result.tool_calls,
                "tool_errors": result.tool_errors,
                "hit_max_steps": result.hit_max_steps,
                "outcome": result.outcome,
                "checks": result.checks,
                "prompt_tokens": result.input_tokens,
                "cached_tokens": result.cached_tokens,
                "completion_tokens": result.output_tokens,
                "calls": result.calls,
                "tool_log": result.tool_log,
                "answer": result.answer,
            }
        )
        print(
            f"  {conv['id']} t{turn}: {result.seconds:5.1f}s  steps={result.steps} tools={result.tool_calls}"
            f"  in={result.input_tokens} cached={result.cached_tokens} out={result.output_tokens}"
            f"  {result.outcome} cited={result.checks.get('cited_urls')} unread={result.checks.get('cited_unread')}"
            f" missing={result.checks.get('cited_missing')}",
            flush=True,
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> None:
    calls = [c for r in rows for c in r["calls"]]
    prompt = sum(c["prompt_tokens"] for c in calls)
    cached = sum(c["cached_tokens"] for c in calls)
    secs = sorted(r["seconds"] for r in rows)
    p95 = secs[min(len(secs) - 1, round(0.95 * (len(secs) - 1)))] if secs else 0
    print("\nsummary")
    print(
        f"  conversations={len({r['conversation_id'] for r in rows})} turns={len(rows)} model calls={len(calls)}"
    )
    print(
        f"  prompt tokens={prompt}  cached (provider-reported)={cached}  cached share={cached / prompt:.1%}"
        if prompt
        else "  no tokens"
    )
    print(
        f"  turn latency avg={statistics.mean(secs):.1f}s p95={p95:.1f}s"
        if secs
        else ""
    )
    print(
        f"  tool calls={sum(r['tool_calls'] for r in rows)} tool errors={sum(r['tool_errors'] for r in rows)} max-step hits={sum(r['hit_max_steps'] for r in rows)}"
    )


def bench_file(site: str) -> Any:
    return BENCH_DIR / f"{site}.json"


def cmd_bench(args: argparse.Namespace) -> None:
    settings, client, sending, agent = _setup(args)
    convs = json.loads(bench_file(args.site).read_text())
    if args.only:
        convs = [c for c in convs if c["id"] in set(args.only.split(","))]
    convs = convs[: args.limit] if args.limit else convs
    release = settings.sentry_release
    print(
        f"bench: site={args.site} agent='{agent.name}' {len(convs)} conversations, release={release}, "
        f"sentry={'on' if sending else 'off'}, cache_fix={args.cache_fix}, search_v3={args.search_v3}, "
        f"loop_v4={args.loop_v4}, no_thinking={args.no_thinking}"
    )

    out = (
        RUNS_DIR
        / args.site
        / release.replace("@", "_")
        / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def one(conv: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            return run_conversation(
                agent, client, settings.model, conv, release, user_id="bench-user"
            )
        except Exception as exc:  # noqa: BLE001 - keep the batch going; the error is in Sentry too
            sentry_sdk.capture_exception(exc)
            print(
                f"  {conv['id']}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr
            )
            return []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for conv_rows in pool.map(one, convs):
            rows.extend(conv_rows)
            with out.open("a") as fh:
                for r in conv_rows:
                    fh.write(json.dumps(r) + "\n")

    summarize(rows)
    print(f"  raw rows: {out.relative_to(APP_DIR)}")
    if sending:
        sentry_sdk.flush(timeout=15)


def cmd_chat(args: argparse.Namespace) -> None:
    settings, client, _, agent = _setup(args)
    conversation_id = f"conv_chat_{uuid.uuid4().hex[:8]}"
    history: list[dict[str, Any]] = []
    read_so_far: set[str] = set()
    print(
        f"{agent.name} ({settings.model}, release {settings.sentry_release}). Empty line to quit."
    )
    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if not question:
            break
        result = agent.ask(
            client,
            settings.model,
            question,
            conversation_id=conversation_id,
            history=history,
            read_before=set(read_so_far),
        )
        history = result.messages
        read_so_far |= {
            normalize_url(e["args"]["url"])
            for e in result.tool_log
            if e["name"] == "read_doc"
            and e["ok"]
            and isinstance(e.get("args"), dict)
            and "url" in e["args"]
        }
        print(f"\nagent> {result.answer}")
        print(
            f"[{result.seconds:.1f}s, {result.tool_calls} tool calls, in={result.input_tokens} cached={result.cached_tokens} out={result.output_tokens}]"
        )
    sentry_sdk.flush(timeout=10)


def cmd_sites(_: argparse.Namespace) -> None:
    for key, s in SITES.items():
        has_bench = bench_file(key).exists()
        print(
            f"  {key:11s} {s.name:11s} {s.host:28s} index={', '.join(s.index_urls)}  bench={'yes' if has_bench else 'no'}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="docs-agent")
    parser.add_argument(
        "--site",
        default="sentry",
        choices=sorted(SITES),
        help="docs site (default: sentry)",
    )
    parser.add_argument(
        "--release", help="Sentry release, e.g. docs-agent@v1 (default: SENTRY_RELEASE)"
    )
    parser.add_argument(
        "--cache-fix",
        action="store_true",
        help="v2+: record DeepSeek prompt-cache hits in Sentry",
    )
    parser.add_argument(
        "--search-v3",
        action="store_true",
        help="v3: complete docs index + platform filter",
    )
    parser.add_argument(
        "--loop-v4",
        action="store_true",
        help="v4: stop rule + forced final answer at the step limit",
    )
    parser.add_argument(
        "--no-thinking", action="store_true", help="v5: turn model thinking off"
    )
    parser.add_argument(
        "--search-fallback",
        action="store_true",
        help="v6: unfiltered search when the platform filter matches nothing",
    )
    parser.add_argument(
        "--sitemap-index",
        action="store_true",
        help="v7: add sitemap.xml pages that the site's llms.txt leaves out",
    )
    parser.add_argument(
        "--version",
        choices=sorted(VERSIONS),
        help="shortcut: set the flags and release for vN",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--only", help="comma-separated conversation ids")
    b.add_argument("--workers", type=int, default=1)
    b.set_defaults(fn=cmd_bench)
    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    sub.add_parser("sites").set_defaults(fn=cmd_sites)
    args = parser.parse_args()
    args.fn(args)
