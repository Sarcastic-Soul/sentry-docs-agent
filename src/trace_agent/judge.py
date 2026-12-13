"""LLM judge for answer quality, so speed/cost changes can't silently make answers worse.

For each turn: the question (plus earlier questions in the conversation), the answer, and the
text of the docs pages the answer cites (or, if none, the pages the agent read). Scores 1-5:
  correct   - claims match the docs pages; no made-up APIs, options or steps
  complete  - actually answers what was asked, with the practical detail a developer needs

Same model family as the agent, thinking on, temperature 0. Not traced in Sentry.

  uv run python -m trace_agent.judge runs/sentry/docs-agent_v4/<file>.jsonl
  uv run python -m trace_agent.judge --release docs-agent@v1      # answers pulled from Sentry
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .agent import make_client
from .config import APP_DIR, load_settings
from .docs import SITES, DocsSource, normalize_url

PAGE_CHARS = 7000
MAX_PAGES = 3
JUDGE_PROMPT = """You grade answers from a documentation assistant for {site}.

Conversation so far (earlier user questions):
{earlier}

Question: {question}

Assistant's answer:
<answer>
{answer}
</answer>

Documentation pages the answer relies on:
{pages}

Score the answer:
- correct (1-5): do its claims match the documentation pages? 5 = everything checks out; 3 = mostly right with a
  wrong or unsupported detail; 1 = wrong or made-up APIs/options/steps. If a claim is not in the pages but is
  plausible general knowledge, do not punish it heavily.
- complete (1-5): does it answer what was asked, with the practical detail a developer needs? An empty answer is 1.

Reply with JSON only: {{"correct": n, "complete": n, "problem": "<one short sentence, or empty>"}}"""


def _pages_for(src: DocsSource, row: dict[str, Any]) -> list[tuple[str, str]]:
    host = re.escape(src.site.host)
    cited = [
        u.rstrip(".,;:'\"`*_")
        for u in re.findall(rf"https?://{host}/[^\s)\]>\"'`]+", row.get("answer", ""))
    ]
    read = [
        e["args"]["url"]
        for e in row.get("tool_log", [])
        if e.get("name") == "read_doc"
        and e.get("ok")
        and isinstance(e.get("args"), dict)
        and "url" in e["args"]
    ]
    urls, seen = [], set()
    for u in cited or read:
        n = normalize_url(u)
        if n not in seen:
            seen.add(n)
            urls.append(u)
    out = []
    for u in urls[:MAX_PAGES]:
        try:
            out.append((u, src.read(u)[:PAGE_CHARS]))
        except Exception:  # noqa: BLE001 - grade without the page
            out.append((u, "[page could not be fetched]"))
    return out


def judge_row(
    client: Any, model: str, src: DocsSource, row: dict[str, Any], earlier: list[str]
) -> dict[str, Any]:
    if not row.get("answer", "").strip():
        return {"correct": 1, "complete": 1, "problem": "empty answer"}
    pages = _pages_for(src, row)
    pages_txt = (
        "\n\n".join(f"--- {u}\n{t}" for u, t in pages) or "(no pages cited or read)"
    )
    prompt = JUDGE_PROMPT.format(
        site=src.site.name,
        earlier="\n".join(f"- {q}" for q in earlier) or "(none)",
        question=row["question"],
        answer=row["answer"],
        pages=pages_txt,
    )
    for _ in range(3):
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        text = resp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            data = json.loads(m.group(0)) if m else None
            if data and {"correct", "complete"} <= data.keys():
                return {
                    "correct": int(data["correct"]),
                    "complete": int(data["complete"]),
                    "problem": data.get("problem", ""),
                }
        except (ValueError, TypeError):
            pass
    return {"correct": None, "complete": None, "problem": "judge failed"}


def rows_from_sentry(release: str) -> list[dict[str, Any]]:
    from .sentry_quality import _answer, _spans

    runs = _spans(
        f"gen_ai.operation.type:agent release:{release}",
        [
            "gen_ai.conversation.id",
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "precise.start_ts",
        ],
    )
    rows = []
    for r in sorted(runs, key=lambda r: float(r["precise.start_ts"])):
        try:
            q = json.loads(r.get("gen_ai.input.messages") or "[]")[-1]["parts"][0][
                "content"
            ]
        except (ValueError, LookupError, TypeError):
            q = ""
        rows.append(
            {
                "conversation_id": r.get("gen_ai.conversation.id", ""),
                "question": q,
                "answer": _answer(r),
                "release": release,
                "site": "sentry",
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--release", help="pull answers from Sentry instead of a run file")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.release:
        rows = rows_from_sentry(args.release)
        name = args.release
    else:
        path = Path(args.file).resolve()
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        name = rows[0]["release"] if rows else path.name
    site = rows[0].get("site", "sentry") if rows else "sentry"
    src = DocsSource(SITES[site], index_mode="full")
    settings = load_settings()
    client = make_client(settings)

    earlier_by_row = []
    seen: dict[str, list[str]] = {}
    for r in rows:
        prev = seen.setdefault(r["conversation_id"], [])
        earlier_by_row.append(list(prev))
        prev.append(r["question"])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        grades = list(
            pool.map(
                lambda pair: judge_row(client, settings.model, src, *pair),
                zip(rows, earlier_by_row),
            )
        )

    out = APP_DIR / "runs" / "judged" / f"{site}_{name.replace('@', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r, g in zip(rows, grades):
            fh.write(
                json.dumps(
                    {
                        "conversation_id": r["conversation_id"],
                        "question": r["question"],
                        **g,
                    }
                )
                + "\n"
            )

    ok = [g for g in grades if g["correct"] is not None]
    print(f"== {name}: {len(rows)} turns judged ({len(rows) - len(ok)} judge failures)")
    print(
        f"  correct  avg {statistics.mean(g['correct'] for g in ok):.2f}  (<=3: {sum(g['correct'] <= 3 for g in ok)})"
    )
    print(
        f"  complete avg {statistics.mean(g['complete'] for g in ok):.2f}  (<=3: {sum(g['complete'] <= 3 for g in ok)})"
    )
    for r, g in zip(rows, grades):
        if g["correct"] is not None and (g["correct"] <= 2 or g["complete"] <= 2):
            print(f"  low: {r['conversation_id']}: {r['question'][:60]!r} -> {g}")
    print(f"  saved {out.relative_to(APP_DIR)}")


if __name__ == "__main__":
    main()
