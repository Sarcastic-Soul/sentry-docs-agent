"""Compare releases: provider-reported truth (runs/*.jsonl) vs what Sentry recorded.

uv run python -m trace_agent.report                 # latest run of every release
uv run python -m trace_agent.report --no-sentry     # local numbers only
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

from .config import APP_DIR, load_settings

RUNS_DIR = APP_DIR / "runs"
SENTRY_TARGET = "personal-rkx/trace-agent"


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, round(0.95 * (len(v) - 1)))]


def local_stats(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    calls = [c for r in rows for c in r["calls"]]
    prices = load_settings().prices
    prompt = sum(c["prompt_tokens"] for c in calls)
    cached = sum(c["cached_tokens"] for c in calls)
    out = sum(c["completion_tokens"] for c in calls)
    true_cost = (
        (prompt - cached) * prices.input_per_m
        + cached * prices.cached_input_per_m
        + out * prices.output_per_m
    ) / 1e6
    blind_cost = (prompt * prices.input_per_m + out * prices.output_per_m) / 1e6
    secs = [r["seconds"] for r in rows]
    convs = {r["conversation_id"] for r in rows}
    first = rows[0] if rows else {}
    return {
        "site": first.get("site", "sentry"),
        "agent": first.get("agent", "Sentry Docs Agent"),
        "release": first.get("release", path.parent.name),
        "file": str(path.relative_to(APP_DIR)),
        "conversations": len(convs),
        "turns": len(rows),
        "model_calls": len(calls),
        "tool_calls": sum(r["tool_calls"] for r in rows),
        "tool_errors": sum(r["tool_errors"] for r in rows),
        "max_step_hits": sum(r["hit_max_steps"] for r in rows),
        "tool_calls_per_turn": sum(r["tool_calls"] for r in rows) / max(len(rows), 1),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cached_share": cached / prompt if prompt else 0.0,
        "output_tokens": out,
        "prompt_tokens_per_turn": prompt / max(len(rows), 1),
        "turn_s_avg": statistics.mean(secs) if secs else 0.0,
        "turn_s_p95": _p95(secs),
        "cost_true": true_cost,
        "cost_if_cache_ignored": blind_cost,
        "cost_true_per_conversation": true_cost / max(len(convs), 1),
        "no_answer": sum(
            1 for r in rows if not r.get("answer", "x" * r["answer_chars"]).strip()
        ),
        "forced_answer": sum(1 for r in rows if r.get("outcome") == "forced_answer"),
        "cited_urls": sum(r.get("checks", {}).get("cited_urls", 0) for r in rows),
        "cited_unread": sum(r.get("checks", {}).get("cited_unread", 0) for r in rows),
        "cited_missing": sum(r.get("checks", {}).get("cited_missing", 0) for r in rows),
        "has_checks": any("checks" in r for r in rows),
    }


def sentry_stats(release: str, agent: str) -> dict[str, Any] | None:
    if not shutil.which("sentry"):
        return None
    cmd = [
        "sentry",
        "explore",
        SENTRY_TARGET,
        "--dataset",
        "spans",
        "-F",
        "count()",
        "-F",
        "sum(gen_ai.usage.input_tokens)",
        "-F",
        "sum(gen_ai.usage.cache_read.input_tokens)",
        "-F",
        "sum(gen_ai.usage.output_tokens)",
        "-F",
        "sum(gen_ai.cost.total_tokens)",
        "-q",
        f'span.op:gen_ai.chat release:{release} gen_ai.agent.name:"{agent}"',
        "--period",
        "30d",
        "--json",
    ]
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
        data = json.loads(res.stdout)
        rows = data.get("data", data)
        return rows[0] if rows else None
    except Exception:  # noqa: BLE001 - Sentry comparison is optional
        return None


def latest_runs() -> list[Path]:
    """Latest run file per runs/<site>/<release>/ folder."""
    out = []
    for d in sorted({f.parent for f in RUNS_DIR.rglob("*.jsonl") if "judged" not in f.parts}):
        out.append(max(d.glob("*.jsonl")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sentry", action="store_true")
    ap.add_argument(
        "files",
        nargs="*",
        help="specific runs/*.jsonl files (default: latest per release)",
    )
    args = ap.parse_args()
    files = [Path(f).resolve() for f in args.files] or latest_runs()

    for f in files:
        s = local_stats(f)
        print(f"\n== {s['agent']}  {s['release']}  ({s['file']})")
        print(
            f"  conversations {s['conversations']}  turns {s['turns']}  model calls {s['model_calls']}"
        )
        print(
            f"  tool calls {s['tool_calls']} ({s['tool_calls_per_turn']:.1f}/turn)  tool errors {s['tool_errors']}  max-step hits {s['max_step_hits']}"
        )
        print(
            f"  prompt tokens {s['prompt_tokens']:,} ({s['prompt_tokens_per_turn']:,.0f}/turn)  cached (provider) {s['cached_tokens']:,} = {s['cached_share']:.1%}  output {s['output_tokens']:,}"
        )
        print(f"  turn latency avg {s['turn_s_avg']:.1f}s  p95 {s['turn_s_p95']:.1f}s")
        line = f"  answers: empty {s['no_answer']}  forced at step limit {s['forced_answer']}"
        if s["has_checks"]:
            line += f"  cited {s['cited_urls']} (not read {s['cited_unread']}, made up {s['cited_missing']})"
        print(line)
        print(
            f"  est. cost at paid-twin rates: true ${s['cost_true']:.4f} (${s['cost_true_per_conversation']:.5f}/conv)  if cache ignored ${s['cost_if_cache_ignored']:.4f}"
        )
        if not args.no_sentry:
            sn = sentry_stats(s["release"], s["agent"])
            if sn:
                inp = sn.get("sum(gen_ai.usage.input_tokens)") or 0
                cr = sn.get("sum(gen_ai.usage.cache_read.input_tokens)") or 0
                print(
                    f"  SENTRY: chat spans {sn.get('count()')}  input {inp:,.0f}  cache_read {cr:,.0f}"
                    f" ({(cr / inp if inp else 0):.1%})  cost ${sn.get('sum(gen_ai.cost.total_tokens)') or 0:.4f}"
                    "  (all runs of this release, last 30d)"
                )


if __name__ == "__main__":
    main()
