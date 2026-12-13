"""Sentry screenshots for the post, taken the same way every time.

  uv run python scripts/screenshots.py login              # opens Chrome; log into Sentry once
  uv run python scripts/screenshots.py check              # is the saved session still logged in?
  uv run python scripts/screenshots.py take [name ...]    # capture shots from shots.json

Uses its own Chrome profile in app/.browser-profile (git-ignored), never your normal browser profile.
Screenshots are written to ../screenshots/<name>.png (outside the app repo).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

APP = Path(__file__).resolve().parents[1]
PROFILE = APP / ".browser-profile"
SHOTS_FILE = APP / "scripts" / "shots.json"
OUT = APP.parent / "screenshots"
ORG_HOST = "personal-rkx.sentry.io"
VIEWPORT = {"width": 1600, "height": 1000}


def _launch(p, headless: bool):
    return p.chromium.launch_persistent_context(
        str(PROFILE),
        channel="chrome",
        headless=headless,
        viewport=VIEWPORT,
        device_scale_factor=2,
        color_scheme="light",
    )


def _logged_in(page: Page) -> bool:
    url = page.url
    return ("personal-rkx" in url) and "/auth/" not in url and "/login" not in url


def _close_seer(page: Page) -> None:
    """Sentry sometimes opens the Seer side panel on its own; close it so it doesn't cover the view."""
    title = page.get_by_text("Seer Agent", exact=True)
    if title.count() and title.first.is_visible():
        try:
            title.first.locator("xpath=ancestor::*[.//button][1]").locator(
                "button"
            ).first.click(timeout=5000)
            page.wait_for_timeout(1500)
        except Exception as exc:  # noqa: BLE001 - best effort, the shot still works
            print(f"  could not close Seer panel: {exc}", flush=True)


def login() -> None:
    PROFILE.mkdir(exist_ok=True)
    with sync_playwright() as p:
        ctx = _launch(p, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(f"https://{ORG_HOST}/issues/")
        print(
            "Log into Sentry in the Chrome window. Waiting up to 10 minutes...",
            flush=True,
        )
        deadline = time.time() + 600
        while time.time() < deadline:
            try:
                if _logged_in(page):
                    page.wait_for_timeout(3000)
                    print(f"Logged in: {page.url}", flush=True)
                    break
            except Exception:  # noqa: BLE001, S110 - selector not on this page
                pass
            time.sleep(2)
        else:
            print("Timed out waiting for login.", flush=True)
        ctx.close()


def check() -> bool:
    with sync_playwright() as p:
        ctx = _launch(p, headless=True)
        page = ctx.new_page()
        page.goto(f"https://{ORG_HOST}/issues/", wait_until="domcontentloaded")
        page.wait_for_timeout(4000)
        ok = _logged_in(page)
        print("logged in" if ok else f"NOT logged in (at {page.url})")
        ctx.close()
        return ok


def take(names: list[str]) -> None:
    shots = json.loads(SHOTS_FILE.read_text())
    if names:
        shots = [s for s in shots if s["name"] in names]
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        ctx = _launch(p, headless=True)
        page = ctx.new_page()
        for s in shots:
            page.set_viewport_size(
                {
                    "width": s.get("width", VIEWPORT["width"]),
                    "height": s.get("height", VIEWPORT["height"]),
                }
            )
            page.goto(s["url"], wait_until="domcontentloaded")
            if not _logged_in(page):
                raise SystemExit("Session expired: run `screenshots.py login` again.")
            try:
                page.wait_for_load_state("networkidle", timeout=30_000)
            except Exception:  # noqa: BLE001, S110 - Sentry pages keep polling; take the shot anyway
                pass
            page.wait_for_timeout(s.get("wait_ms", 6000))
            _close_seer(page)
            for action in s.get("actions", []):  # e.g. {"click": "text=Tools"}
                if "click" in action:
                    page.click(action["click"], timeout=10_000)
                    page.wait_for_timeout(action.get("wait_ms", 2500))
                if "fill" in action:  # {"fill": selector, "text": "..."}
                    page.locator(action["fill"]).last.fill(
                        action["text"], timeout=10_000
                    )
                    page.wait_for_timeout(action.get("wait_ms", 2500))
            for sel in s.get("hide", []):  # e.g. banners
                page.locator(sel).evaluate_all(
                    "els => els.forEach(e => e.style.display = 'none')"
                )
            path = OUT / f"{s['name']}.png"
            if s.get("selector"):
                page.locator(s["selector"]).first.screenshot(path=str(path))
            else:
                page.screenshot(path=str(path), full_page=s.get("full_page", False))
            print(f"saved {path.relative_to(APP.parent)}  <- {s['url']}", flush=True)
        ctx.close()


def main() -> None:
    cmd, *rest = sys.argv[1:] or ["check"]
    {"login": lambda: login(), "check": lambda: check(), "take": lambda: take(rest)}[
        cmd
    ]()


if __name__ == "__main__":
    main()
