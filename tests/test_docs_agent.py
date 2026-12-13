"""The general Docs Agent must behave exactly like the original Sentry-only agent on Sentry's
docs, so v1/v2/v3 runs before and after the refactor stay comparable."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from trace_agent.docs import SITES, DocsSource
from trace_agent.docs_agent import DocsAgent

GOLDEN = json.loads((Path(__file__).parent / "golden_sentry.json").read_text())
CACHE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "docs"
    / "docs.sentry.io"
    / "sitemap.md"
)
needs_cache = pytest.mark.skipif(
    not CACHE.exists(), reason="Sentry docs cache not present (run the agent once)"
)


def test_sentry_prompt_and_name_unchanged() -> None:
    agent = DocsAgent(SITES["sentry"])
    assert agent.name == GOLDEN["agent_name"]
    assert agent.system_prompt() == GOLDEN["system_prompt"].replace(
        "{date}", dt.date.today().isoformat()
    )


def test_sentry_tool_schemas_unchanged() -> None:
    assert [t.schema() for t in DocsAgent(SITES["sentry"]).tools()] == GOLDEN[
        "tools_v1"
    ]
    assert [
        t.schema() for t in DocsAgent(SITES["sentry"], search_v3=True).tools()
    ] == GOLDEN["tools_v3"]


@needs_cache
@pytest.mark.parametrize(
    ("mode", "golden_mode"), [("basic", "sitemap"), ("full", "sitemap+guides")]
)
def test_sentry_search_results_unchanged(mode: str, golden_mode: str) -> None:
    src = DocsSource(SITES["sentry"], index_mode=mode)
    assert len(src.pages()) == GOLDEN["search"][golden_mode + "|size"]
    for q, urls in GOLDEN["search"][golden_mode].items():
        assert [r["url"] for r in src.search(q)] == urls, q
    if mode == "full":
        for (q, p), urls in zip(
            [
                ("anthropic sdk tracing", "node"),
                ("add sentry to project", "django"),
                ("celery beat cron", "python"),
            ],
            GOLDEN["search"][golden_mode + "|platform"].values(),
        ):
            assert [r["url"] for r in src.search(q, platform=p)] == urls, q


def test_read_rejects_other_hosts() -> None:
    src = DocsSource(SITES["stripe"])
    with pytest.raises(ValueError):
        src.read("https://example.com/x")


def test_v6_platform_filter_falls_back_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_search(query, limit=8, platform=None):
        calls.append(platform)
        return [] if platform else [{"url": "https://docs.stripe.com/webhooks.md"}]

    v5 = DocsAgent(SITES["stripe"], search_v3=True)
    monkeypatch.setattr(v5.source, "search", fake_search)
    assert v5._search_v3("verify webhooks", platform="node") == []

    v6 = DocsAgent(SITES["stripe"], search_v3=True, search_fallback=True)
    monkeypatch.setattr(v6.source, "search", fake_search)
    out = v6._search_v3("verify webhooks", platform="node")
    assert (
        out["results"] == [{"url": "https://docs.stripe.com/webhooks.md"}]
        and "node" in out["note"]
    )
    assert v6._search_v3("verify webhooks") == [
        {"url": "https://docs.stripe.com/webhooks.md"}
    ]


def test_v7_sitemap_pages_added_and_curated_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trace_agent import docs

    monkeypatch.setattr(docs, "CACHE_ROOT", tmp_path)
    host = tmp_path / "docs.stripe.com"
    host.mkdir()
    (host / "llms.txt").write_text(
        "# Stripe\n"
        + "".join(
            f"- [Requests guide {i}](https://docs.stripe.com/guide-{i}.md): requests\n"
            for i in range(6)
        )
    )
    locs = [
        "guide-0",  # already in llms.txt: not added twice
        "api/idempotent_requests",
        "changelog/2025/requests",  # skipped section
        *[f"api/requests-{i}" for i in range(5)],
    ]
    (host / "sitemap.xml" / "__page__").parent.mkdir(parents=True)
    (host / "sitemap.xml" / "__page__").write_text(
        "<urlset>"
        + "".join(f"<url><loc>https://docs.stripe.com/{p}</loc></url>" for p in locs)
        + "<url><loc>https://other.example.com/x</loc></url></urlset>"
    )

    full = DocsSource(SITES["stripe"], index_mode="full")
    assert len(full.pages()) == 6
    sm = DocsSource(SITES["stripe"], index_mode="sitemap")
    extra = [p for p in sm.pages() if p.from_sitemap]
    assert [p.url for p in extra][:1] == [
        "https://docs.stripe.com/api/idempotent_requests.md"
    ]
    assert len(extra) == 6 and extra[0].title == "Idempotent requests"
    assert extra[0].section == "Api"

    res = [r["url"] for r in sm.search("requests")]
    assert len(res) == 8
    assert sum("/api/" in u for u in res) == 3  # sitemap pages get at most 3 slots
    assert sm.search("idempotent")[0]["url"].endswith("api/idempotent_requests.md")

    agent = DocsAgent(SITES["stripe"], search_v3=True, sitemap_index=True)
    assert agent.source.index_mode == "sitemap"
    assert DocsAgent(SITES["stripe"], sitemap_index=True).source.index_mode == "basic"
