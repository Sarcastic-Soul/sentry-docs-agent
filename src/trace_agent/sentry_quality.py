"""Answer-quality checks computed from what Sentry stored (agent answers + read_doc spans).

Used for releases that ran before the checks were built into the agent (v1, v2), and to
cross-check later ones.

  uv run python -m trace_agent.sentry_quality docs-agent@v1 [docs-agent@v2 ...]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from typing import Any

from .docs import SITES, normalize_url
from .docs_agent import DocsAgent

TARGET = "personal-rkx/trace-agent"


def _spans(query: str, fields: list[str], limit: int = 1000) -> list[dict[str, Any]]:
    cmd = [
        "sentry",
        "span",
        "list",
        TARGET,
        "--json",
        "-q",
        query,
        "--fields",
        ",".join(fields),
        "-n",
        str(limit),
        "--period",
        "30d",
    ]
    out = subprocess.run(
        cmd, capture_output=True, text=True, timeout=180, check=False
    ).stdout
    data = json.loads(out)
    return data.get("data", data) if isinstance(data, dict) else data


def _answer(span: dict[str, Any]) -> str:
    raw = span.get("gen_ai.output.messages") or "[]"
    try:
        msgs = json.loads(raw)
    except (
        ValueError
    ):  # code snippets with lone backslashes come back as invalid JSON escapes
        msgs = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw))
    return "".join(
        p.get("content", "")
        for m in msgs
        for p in m.get("parts", [])
        if p.get("type") == "text"
    )


def quality(release: str, site: str = "sentry") -> dict[str, Any]:
    agent = DocsAgent(SITES[site])
    runs = _spans(
        f"gen_ai.operation.type:agent release:{release}",
        ["gen_ai.conversation.id", "gen_ai.output.messages", "precise.finish_ts"],
    )
    reads = _spans(
        f"gen_ai.operation.type:tool gen_ai.tool.name:read_doc span.status:ok release:{release}",
        ["gen_ai.conversation.id", "gen_ai.tool.input", "precise.start_ts"],
    )
    reads_by_conv: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in reads:
        try:
            url = json.loads(r.get("gen_ai.tool.input") or "{}").get("url")
        except ValueError:
            url = None
        if url:
            reads_by_conv[r.get("gen_ai.conversation.id", "")].append(
                (float(r["precise.start_ts"]), normalize_url(url))
            )

    totals = {
        "turns": 0,
        "no_answer": 0,
        "cited_urls": 0,
        "cited_unread": 0,
        "cited_missing": 0,
        "turns_with_missing": 0,
        "missing": [],
    }
    for run in runs:
        answer = _answer(run)
        end = float(run["precise.finish_ts"])
        read = {
            u
            for t, u in reads_by_conv.get(run.get("gen_ai.conversation.id", ""), [])
            if t <= end
        }
        c = agent.check_answer(answer, [], read_before=read)
        totals["turns"] += 1
        totals["no_answer"] += not answer.strip()
        for k in ("cited_urls", "cited_unread", "cited_missing"):
            totals[k] += c[k]
        totals["turns_with_missing"] += c["cited_missing"] > 0
        totals["missing"] += json.loads(c["cited_missing_list"])
    return totals


def main() -> None:
    for release in sys.argv[1:] or ["docs-agent@v1"]:
        t = quality(release)
        print(f"\n== {release}: {t['turns']} turns from Sentry")
        print(f"  no answer: {t['no_answer']}")
        print(
            f"  cited links: {t['cited_urls']}  not read by the agent: {t['cited_unread']}  "
            f"don't exist: {t['cited_missing']} (in {t['turns_with_missing']} turns)"
        )
        for u in t["missing"][:15]:
            print("   missing:", u)


if __name__ == "__main__":
    main()
