"""Polite, cached scraper for riyasewana.com used car listings (CLAUDE.md hard rule 2, DECISIONS D10-D13).

How it works:
    1. For each model in config.MODELS, read search pages 1, 2, ... (40 cards each, newest first) until DETAIL_CAP
       unique listing URLs are collected or the pages run out.
    2. Fetch each listing's detail page.
    3. Write data/raw/riyasewana/manifest.json: per model, the site's total count and the listing URLs.

Politeness rules built in:
    - one request at a time, at least DELAY_S seconds apart, honest User-Agent;
    - every response is cached under data/raw/riyasewana/ and never fetched again, so a rerun is free and the
      crawl can be stopped and resumed at any point;
    - paths disallowed by robots.txt are refused before any request is made;
    - a non-200 answer (except 404 / 410 for a listing that was just removed; 5 in a row
      counts as a block) or a CAPTCHA page raises ScrapeBlocked and
      stops the whole crawl: we never try to get around a block.

Run from the project folder:
    python -m src.data.scrape_riyasewana                         # all models, newest 200 each
    python -m src.data.scrape_riyasewana --models toyota/aqua --cap 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src.config import BASE_URL, DELAY_S, DETAIL_CAP, MODELS, RAW_DIR, USER_AGENT

# From https://riyasewana.com/robots.txt (checked 5 Dec 2026, DECISIONS D10).
DISALLOWED_PATHS = (
    "/vehicle_more.php",
    "/login.php",
    "/add-favorite.php",
    "/get-phone.php",
    "/get-price-range.php",
    "/sug.php",
)
TOTAL_RE = re.compile(r"of\s+([\d,]+)\s+Search Results", re.IGNORECASE)
MANIFEST = "manifest.json"

_last_request = 0.0  # time of the last real request, shared by every call so the delay holds across functions


class ScrapeBlocked(RuntimeError):
    """The site refused us (non-200 or CAPTCHA). The crawl stops and the user is told; we never work around it."""


class ListingGone(RuntimeError):
    """A listing page answered 404 / 410: the ad was removed between the search page and the detail request."""


class GoneTracker:
    """Counts removed listings in a row. A long streak means the site is refusing us, so it counts as a block."""

    def __init__(self, limit: int = 5):
        self.limit = limit
        self.streak = 0

    def ok(self) -> None:
        self.streak = 0

    def gone(self) -> None:
        self.streak += 1
        if self.streak >= self.limit:
            raise ScrapeBlocked(f"{self.streak} listing pages in a row answered 404/410")


def search_url(category: str, make: str, model: str, page: int) -> str:
    url = f"{BASE_URL}/search/{category}/{make}/{model}"
    return url if page == 1 else f"{url}?page={page}"


def cache_path(url: str, cache_dir: Path) -> Path:
    return cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.html"


def fetch_cached(url: str, cache_dir: Path, session: requests.Session, delay_s: float = DELAY_S) -> str:
    """Return the page's HTML from the cache, or fetch it politely and cache it."""
    global _last_request
    path = cache_path(url, cache_dir)
    if path.exists():
        return path.read_text(encoding="utf-8")
    if any(url.split("riyasewana.com", 1)[-1].startswith(p) for p in DISALLOWED_PATHS):
        raise ValueError(f"robots.txt disallows {url}")

    wait = delay_s - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    response = session.get(url, timeout=30)
    _last_request = time.monotonic()

    if response.status_code in (404, 410) and "/buy/" in url:
        raise ListingGone(url)
    if response.status_code != 200:
        raise ScrapeBlocked(f"HTTP {response.status_code} for {url}")
    if "captcha" in response.text.lower():
        raise ScrapeBlocked(f"CAPTCHA page for {url}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(response.text, encoding="utf-8")
    return response.text


def parse_search_page(html: str) -> tuple[int | None, list[str]]:
    """Return (the site's total result count, unique listing URLs in page order)."""
    soup = BeautifulSoup(html, "html.parser")
    header = soup.select_one(".results-header h2")
    match = TOTAL_RE.search(header.get_text(" ", strip=True)) if header else None
    total = int(match.group(1).replace(",", "")) if match else None

    urls: list[str] = []
    for link in soup.select("li.v-card .v-card-title a[href]"):
        href = link["href"]
        if href.startswith("//"):
            href = "https:" + href
        if "/buy/" in href and href not in urls:
            urls.append(href)
    return total, urls


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    return session


def collect_model_urls(
    category: str, make: str, model: str, cap: int, session: requests.Session, delay_s: float = DELAY_S
) -> dict:
    """Walk the search pages of one model until `cap` unique listing URLs are found or no new ones appear."""
    urls: list[str] = []
    total = None
    page = 1
    while len(urls) < cap:
        page_total, page_urls = parse_search_page(fetch_cached(search_url(category, make, model, page), RAW_DIR,
                                                                session, delay_s))
        total = total if total is not None else page_total
        new = [u for u in page_urls if u not in urls]
        if not new:
            break
        urls.extend(new)
        page += 1
    return {"category": category, "total": total, "pages": page, "urls": urls[:cap]}


def crawl(models=MODELS, cap: int = DETAIL_CAP, delay_s: float = DELAY_S) -> Path:
    session = make_session()
    manifest_path = RAW_DIR / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for category, make, model in models:
        key = f"{make}/{model}"
        info = collect_model_urls(category, make, model, cap, session, delay_s)
        gone = []
        tracker = GoneTracker()
        for i, url in enumerate(info["urls"], start=1):
            try:
                fetch_cached(url, RAW_DIR, session, delay_s)
                tracker.ok()
            except ListingGone:
                gone.append(url)
                tracker.gone()
            if i % 25 == 0:
                print(f"  {key}: {i}/{len(info['urls'])} detail pages", flush=True)
        info["urls"] = [u for u in info["urls"] if u not in gone]
        info["gone"] = len(gone)
        info["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        manifest[key] = info
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")  # saved after every model
        print(f"{key}: {len(info['urls'])} listings cached (site total {info['total']}, {len(gone)} gone)", flush=True)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", type=int, default=DETAIL_CAP, help="newest listings to fetch per model")
    parser.add_argument("--models", nargs="*", help="make/model keys, e.g. toyota/aqua (default: all)")
    parser.add_argument("--delay", type=float, default=DELAY_S, help="seconds between requests (minimum 3)")
    args = parser.parse_args()
    if args.delay < DELAY_S:
        parser.error(f"--delay must be at least {DELAY_S} seconds")
    models = [m for m in MODELS if not args.models or f"{m[1]}/{m[2]}" in args.models]
    try:
        print(f"Manifest: {crawl(models, args.cap, args.delay)}")
    except ScrapeBlocked as err:
        raise SystemExit(f"STOPPED: the site blocked the scraper ({err}). Not retrying; tell the user.") from err


if __name__ == "__main__":
    main()
