"""Docs sites as a tool source: search an index of pages, read pages as text.

Works with any docs site that publishes `llms.txt` (a Markdown list of its pages,
`- [Title](url): summary`). Sentry also publishes `sitemap.md` in the same format.

Pages are cached on disk under app/data/docs/<host>/ so repeated runs don't refetch them.
"""

from __future__ import annotations

import html
import math
import re
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .config import APP_DIR

CACHE_ROOT = APP_DIR / "data" / "docs"
MAX_DOC_CHARS = 24_000
USER_AGENT = "docs-agent-demo/0.1 (hackathon demo; public docs only)"

_LINE = re.compile(
    r"^(?P<indent>\s*)- \[(?P<title>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)(?::\s*(?P<summary>.*))?$"
)
_WORD = re.compile(r"[a-z0-9]+")
_MD_LINK = re.compile(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)\s#]+\.md)\)")
_GUIDE_ROOT = re.compile(
    r"\[(?P<title>[^\]]+)\]\((?P<url>https://docs\.sentry\.io/platforms/(?P<platform>[a-z0-9-]+)/guides/(?P<guide>[a-z0-9-]+)\.md)\)"
)
_PLATFORM_ALIASES = {
    "nodejs": "node",
    "node.js": "node",
    "next.js": "nextjs",
    "next": "nextjs",
    "js": "javascript",
    "golang": "go",
    "c#": "dotnet",
    ".net": "dotnet",
    "ios": "apple",
}


@dataclass(frozen=True)
class Site:
    key: str
    name: str  # product name used in prompts, e.g. "Sentry"
    host: str  # e.g. "docs.sentry.io"
    index_urls: tuple[str, ...]  # Markdown link lists that make up the index
    md_suffix: bool = False  # pages can be fetched as Markdown by appending ".md"
    query_example: str = "getting started"
    full_index_extra: str | None = None  # extra index builder used in "full" mode (v3)
    # v7: sitemap.xml whose pages are added in "sitemap" mode when the published index skips them
    sitemap_xml: str | None = None
    sitemap_skip: tuple[
        str, ...
    ] = ()  # first path segments to leave out (e.g. changelog entries)
    sitemap_page_suffix: str = (
        ""  # appended to sitemap URLs so they read as Markdown, e.g. ".md"
    )

    @property
    def base(self) -> str:
        return f"https://{self.host}/"


SITES: dict[str, Site] = {
    "sentry": Site(
        key="sentry",
        name="Sentry",
        host="docs.sentry.io",
        index_urls=("https://docs.sentry.io/sitemap.md",),
        md_suffix=True,
        query_example="python agent tracing openai",
        full_index_extra="sentry_guides",
    ),
    "stripe": Site(
        "stripe",
        "Stripe",
        "docs.stripe.com",
        ("https://docs.stripe.com/llms.txt",),
        query_example="payment intents webhooks",
        # llms.txt is a curated 485 pages; sitemap.xml has 5,313 (e.g. api/idempotent_requests)
        sitemap_xml="https://docs.stripe.com/sitemap.xml",
        sitemap_skip=("changelog",),
        sitemap_page_suffix=".md",
    ),
    "supabase": Site(
        "supabase",
        "Supabase",
        "supabase.com",
        ("https://supabase.com/llms.txt",),
        query_example="row level security auth",
    ),
    "cloudflare": Site(
        "cloudflare",
        "Cloudflare",
        "developers.cloudflare.com",
        ("https://developers.cloudflare.com/llms.txt",),
        query_example="workers kv binding",
        full_index_extra="nested_llms",
    ),
    # llms.txt lives on docs.pydantic.dev but links to pages on pydantic.dev
    "pydantic": Site(
        "pydantic",
        "Pydantic",
        "pydantic.dev",
        ("https://docs.pydantic.dev/latest/llms.txt",),
        query_example="model validator",
    ),
}


@dataclass(frozen=True)
class Page:
    title: str
    url: str
    summary: str
    section: str  # parent titles, e.g. "Platforms > Python > Agent Tracing"
    from_sitemap: bool = False  # v7: only in sitemap.xml, not in the published index


def _fetch(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/markdown, text/plain, text/html",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _html_to_text(text: str) -> str:
    text = re.sub(
        r"(?is)<(script|style|nav|header|footer|svg)[^>]*>.*?</\1>", " ", text
    )
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|pre)>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def normalize_url(url: str) -> str:
    u = url.strip().split("#")[0].split("?")[0].rstrip("/")
    return u.removesuffix(".md").removesuffix("/index").rstrip("/")


def platform_token(platform: str) -> str:
    p = platform.strip().lower()
    return _PLATFORM_ALIASES.get(p, p).replace(" ", "-")


@dataclass
class DocsSource:
    site: Site
    # "basic": the site's published index only (what v1/v2 shipped with).
    # "full": plus site-specific extras for pages the published index leaves out (v3).
    # "sitemap": "full" plus pages from the site's sitemap.xml that are still missing (v7).
    index_mode: str = "basic"
    cache_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        if self.index_mode not in ("basic", "full", "sitemap"):
            raise ValueError(self.index_mode)
        self.cache_dir = CACHE_ROOT / self.site.host

    # ---------- fetching ----------

    def cached(self, url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        rel = parsed.path.strip("/") or "index"
        if parsed.query:
            rel += "__" + re.sub(r"[^A-Za-z0-9_.-]", "_", parsed.query)
        if not rel.endswith((".md", ".txt")):
            rel += "/__page__"  # avoid file/dir clashes for extension-less URLs
        path = self.cache_dir / rel
        if path.exists():
            return path.read_text()
        text = _fetch(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return text

    # ---------- index ----------

    def pages_basic(self) -> list[Page]:
        pages: list[Page] = []
        for index_url in self.site.index_urls:
            parents: list[str] = []
            for line in self.cached(index_url).splitlines():
                m = _LINE.match(line)
                if not m:
                    continue
                depth = len(m["indent"]) // 2
                parents = parents[:depth]
                pages.append(
                    Page(
                        m["title"],
                        m["url"],
                        (m["summary"] or "").strip(),
                        " > ".join(parents),
                    )
                )
                parents.append(m["title"])
        return pages

    @cached_property
    def index(self) -> tuple[list[Page], list[Counter[str]], dict[str, float]]:
        pages = self.pages_basic()
        if self.index_mode in ("full", "sitemap") and self.site.full_index_extra:
            pages.extend(
                _EXTRA[self.site.full_index_extra](self, {p.url for p in pages})
            )
        if self.index_mode == "sitemap" and self.site.sitemap_xml:
            pages.extend(_sitemap_pages(self, {normalize_url(p.url) for p in pages}))

        docs = [
            Counter(_tokens(f"{p.title} {p.title} {p.section} {p.summary} {p.url}"))
            for p in pages
        ]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(d.keys())
        idf = {w: math.log(1 + len(docs) / n) for w, n in df.items()}
        return pages, docs, idf

    def pages(self) -> list[Page]:
        return self.index[0]

    @cached_property
    def known_urls(self) -> set[str]:
        return {normalize_url(p.url) for p in self.pages()}

    def exists(self, url: str) -> bool:
        """True if the URL is in the index or can be fetched (used to spot made-up links)."""
        if normalize_url(url) in self.known_urls:
            return True
        try:
            self.read(url)
            return True
        except Exception:  # noqa: BLE001 - any fetch failure means 'does not exist'
            return False

    # ---------- tools ----------

    def search(
        self, query: str, limit: int = 8, platform: str | None = None
    ) -> list[dict[str, str]]:
        pages, docs, idf = self.index
        terms = _tokens(query)
        want = platform_token(platform) if platform else None
        scored = []
        for page, doc in zip(pages, docs):
            if want:
                path = (
                    urllib.parse.urlparse(page.url)
                    .path.strip("/")
                    .removesuffix(".md")
                    .split("/")
                )
                if want not in path:
                    continue
                if (
                    self.site.key == "sentry" and path[0] != "platforms"
                ):  # only that platform's pages
                    continue
            score = sum(
                idf.get(t, 0.0) * (1 + math.log(doc[t])) for t in terms if doc[t]
            )
            if score:
                scored.append((score, page))
        scored.sort(key=lambda x: -x[0])
        if self.index_mode == "sitemap":
            scored = _curated_first(scored, limit)
        return [
            {"title": p.title, "url": p.url, "section": p.section, "summary": p.summary}
            for _, p in scored[:limit]
        ]

    def read(self, url: str) -> str:
        url = url.strip()
        if not url.startswith(self.site.base):
            raise ValueError(f"only {self.site.base} pages can be read")
        # v1/v2 also turned llms.txt into llms.txt.md (404). Fixed in the v3 tools.
        txt_ok = self.index_mode in ("full", "sitemap") and url.endswith(".txt")
        if self.site.md_suffix and not url.endswith(".md") and not txt_ok:
            url = url.rstrip("/") + ".md"
        text = self.cached(url)
        if text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            text = _html_to_text(text)
        if text.startswith("---"):  # drop front matter
            end = text.find("\n---", 3)
            if end != -1:
                text = text[end + 4 :].lstrip()
        if "Page Not Found" in text[:300]:
            raise LookupError(f"page not found: {url}")
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS] + "\n\n[truncated]"
        return text


# ---------- site-specific index extras (v3) ----------


def _sentry_guides(src: DocsSource, known: set[str]) -> list[Page]:
    """Sentry's sitemap.md lists no framework guides (Node.js, Next.js, ...). llms.txt lists the
    101 guide roots; add them and the pages each root links to."""
    out: list[Page] = []
    for m in _GUIDE_ROOT.finditer(src.cached("https://docs.sentry.io/llms.txt")):
        root, platform = m["url"], m["platform"]
        section = f"Platforms > {platform.title()} > {m['title']}"
        try:
            text = src.cached(root)
        except Exception:  # noqa: BLE001, S112 - skip pages that fail to fetch
            continue
        desc = re.search(r'^description:\s*"?(.*?)"?$', text, re.MULTILINE)
        if root not in known:
            known.add(root)
            out.append(
                Page(
                    m["title"],
                    root,
                    desc.group(1) if desc else "",
                    f"Platforms > {platform.title()}",
                )
            )
        prefix = root.removesuffix(".md") + "/"
        for link in _MD_LINK.finditer(text):
            url = link["url"]
            if url.startswith(prefix) and url not in known:
                known.add(url)
                out.append(Page(link["title"], url, "", section))
    return out


def _nested_llms(src: DocsSource, known: set[str]) -> list[Page]:
    """Some sites' llms.txt is an index of per-product llms.txt files (Cloudflare). Follow
    those one level down so the agent can search actual pages, not just product names."""
    out: list[Page] = []
    for page in list(src.pages_basic()):
        if not page.url.endswith("llms.txt"):
            continue
        try:
            text = src.cached(page.url)
        except Exception:  # noqa: BLE001, S112 - skip sub-indexes that fail to fetch
            continue
        for line in text.splitlines():
            m = _LINE.match(line)
            if m and m["url"] not in known and not m["url"].endswith("llms.txt"):
                known.add(m["url"])
                out.append(
                    Page(m["title"], m["url"], (m["summary"] or "").strip(), page.title)
                )
    return out


_EXTRA = {"sentry_guides": _sentry_guides, "nested_llms": _nested_llms}


# ---------- sitemap pages (v7) ----------

_LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>")


def _title_from_slug(slug: str) -> str:
    words = re.sub(r"[-_]+", " ", slug).strip()
    return words[:1].upper() + words[1:]


def _sitemap_pages(src: DocsSource, known: set[str]) -> list[Page]:
    """Pages in the site's sitemap.xml that the published index (llms.txt) leaves out. The sitemap
    has URLs only, so title and section come from the URL path (api/idempotent_requests ->
    "Idempotent requests", section "Api")."""
    site = src.site
    assert site.sitemap_xml
    out: list[Page] = []
    for loc in _LOC.findall(src.cached(site.sitemap_xml)):
        parsed = urllib.parse.urlparse(html.unescape(loc))
        if parsed.netloc != site.host or parsed.query:
            continue
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if not parts or parts[0] in site.sitemap_skip:
            continue
        url = f"{site.base}{'/'.join(parts)}"
        if normalize_url(url) in known:
            continue
        known.add(normalize_url(url))
        out.append(
            Page(
                _title_from_slug(parts[-1]),
                url + site.sitemap_page_suffix,
                "",
                " > ".join(_title_from_slug(p) for p in parts[:-1]),
                from_sitemap=True,
            )
        )
    return out


SITEMAP_SLOTS = 3


def _curated_first(
    scored: list[tuple[float, Page]], limit: int
) -> list[tuple[float, Page]]:
    """Sitemap pages have URL-only titles and would crowd out the curated pages (on Stripe's own
    past queries, 304 of 442 curated top-8 results). Keep the best curated pages first and give
    sitemap pages at most SITEMAP_SLOTS places, unless there are too few curated matches."""
    curated = [x for x in scored if not x[1].from_sitemap]
    extra = [x for x in scored if x[1].from_sitemap]
    n_extra = max(SITEMAP_SLOTS, limit - len(curated))
    return (curated[: limit - min(n_extra, len(extra))] + extra[:n_extra])[:limit]
