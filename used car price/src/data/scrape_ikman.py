"""Second source: polite, cached crawl of ikman.lk used-car listings, and a parser into the parsed_listings schema.

Added on 5 Dec 2026 after riyasewana answered HTTP 429 (DECISIONS D25). Same rules as the first source:
- robots.txt (checked 5 Dec 2026): no query parameters except page=, no URL containing "--", none of the
  disallowed paths below;
- one request at a time, at least 5 s apart, honest User-Agent, every page cached under data/raw/ikman/;
- any non-200 answer or CAPTCHA stops the crawl (ScrapeBlocked); we never work around a block.

Brand-new cars are skipped on the search page, so their detail pages are never requested. The parser keeps vehicle
facts, town, price, date and the scrubbed description; it never reads contactCard, account, shop or images.

Run from the project folder:
    python -m src.data.scrape_ikman [--cap 400] [--delay 5]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import requests

from src.config import DATA_DIR, MODELS, USER_AGENT
from src.data.parse_listings import (
    FUEL_MAP,
    GEAR_MAP,
    _condition,
    _normalise,
    listing_id,
    parse_cc,
    parse_mileage,
    parse_price,
    scrub_text,
)
from src.data.scrape_riyasewana import GoneTracker, ListingGone, ScrapeBlocked, cache_path

SOURCE = "ikman"
BASE_URL = "https://ikman.lk"
RAW_DIR = DATA_DIR / "raw" / "ikman"
MANIFEST = "manifest.json"
DELAY_S = 5.0
PAGE_SIZE = 25

# ikman's model slugs differ from riyasewana's for two models; Wagon R is listed under four variant slugs.
SLUGS: dict[str, list[str]] = {
    "suzuki/wagon-r": ["wagonr", "wagonr-stingray", "wagonr-fx", "wagonr-zx"],
    "toyota/c-hr": ["chr"],
}

_DISALLOWED_PATH_PARTS = ("/ads-locations", "/ads-categories", "/ads-filters", "/ads-type", "/saved-search/")
_DISALLOWED_PATH_ENDS = ("/confirm", "/promote", "/edit", "/delete", "/report")
_DATA_RE = re.compile(r"window\.initialData\s*=\s*(\{.*?\})\s*</script>", re.S)

_last_request = 0.0


def search_url(make: str, slug: str, page: int) -> str:
    url = f"{BASE_URL}/en/ads/sri-lanka/cars/{make}/{slug}"
    return url if page == 1 else f"{url}?page={page}"


def detail_url(slug: str) -> str:
    return f"{BASE_URL}/en/ad/{slug}"


def allowed_by_robots(url: str) -> bool:
    parts = urlsplit(url)
    if "--" in url:
        return False
    if any(key != "page" for key, _ in parse_qsl(parts.query, keep_blank_values=True)):
        return False
    if any(p in parts.path for p in _DISALLOWED_PATH_PARTS) or parts.path.endswith(_DISALLOWED_PATH_ENDS):
        return False
    return True


def fetch_cached(url: str, cache_dir: Path, session, delay_s: float = DELAY_S, max_delay_s: float | None = None) -> str:
    """Return the page from the cache, or fetch it politely (UTF-8) and cache it."""
    global _last_request
    if not allowed_by_robots(url):
        raise ValueError(f"robots.txt disallows {url}")
    path = cache_path(url, cache_dir)
    if path.exists():
        return path.read_text(encoding="utf-8")

    pause = random.uniform(delay_s, max_delay_s) if max_delay_s and max_delay_s > delay_s else delay_s
    wait = pause - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    response = session.get(url, timeout=30)
    _last_request = time.monotonic()

    if response.status_code in (404, 410) and "/en/ad/" in url:
        raise ListingGone(url)
    if response.status_code != 200:
        raise ScrapeBlocked(f"HTTP {response.status_code} for {url}")
    text = response.content.decode("utf-8", errors="replace")  # the server sends no charset; requests would guess wrong
    if "captcha" in text.lower():
        raise ScrapeBlocked(f"CAPTCHA page for {url}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def _initial_data(html: str) -> dict | None:
    match = _DATA_RE.search(html)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def parse_search_page(html: str) -> tuple[int | None, list[str]]:
    """Return (total listings for the model, slugs of non-brand-new ads in page order, top ads included once)."""
    data = _initial_data(html) or {}
    ads = data.get("serp", {}).get("ads", {})
    if ads.get("type") == "Failure" or "data" not in ads:
        return None, []
    block = ads["data"]
    slugs: list[str] = []
    for card in [*block.get("topAds", []), *block.get("ads", [])]:
        if card.get("details", "").strip().lower().endswith("brand new"):
            continue
        if card.get("slug") and card["slug"] not in slugs:
            slugs.append(card["slug"])
    return block.get("paginationData", {}).get("total"), slugs


def parse_detail_page(html: str, url: str) -> dict | None:
    """One ad page -> one row in the parsed_listings schema; None if the page holds no ad."""
    data = _initial_data(html)
    ad = (data or {}).get("adDetail", {}).get("data", {}).get("ad")
    if not ad:
        return None
    props = {p.get("key"): str(p.get("value", "")) for p in ad.get("properties", [])}
    if not props.get("brand") or not props.get("model"):
        return None
    description = scrub_text(ad.get("description") or "")
    price_text = (ad.get("money") or {}).get("amount", "")
    year = re.sub(r"[^\d]", "", props.get("model_year", ""))
    posted = (ad.get("adDate") or "")[:10] or None
    return {
        "listing_id": listing_id(SOURCE, ad.get("id") or ad.get("slug") or url),
        "source": SOURCE,
        "posted_at": posted,
        "make": props["brand"].strip(),
        "model_raw": props["model"].strip(),
        "yom": int(year) if year else None,
        "mileage_km": parse_mileage(props.get("mileage")),
        "engine_cc": parse_cc(props.get("engine_capacity")),
        "fuel_type": _normalise(props.get("fuel_type"), FUEL_MAP),
        "transmission": _normalise(props.get("transmission"), GEAR_MAP),
        "condition": _condition(props.get("condition")),
        "town": ((ad.get("location") or {}).get("name") or "").strip() or "unknown",
        "price_lkr": parse_price(price_text),
        "is_negotiable": "negotiable" in (price_text + " " + description).lower(),
        "n_options": None,  # ikman has no option tags
        "options": "",
        "description_clean": description,
    }


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    return session


def collect_model_slugs(
    make: str, slugs: list[str], cap: int | None, session, delay_s: float, max_delay_s: float | None = None
) -> list[str]:
    found: list[str] = []
    for slug in slugs:
        page = 1
        while cap is None or len(found) < cap:
            total, page_slugs = parse_search_page(
                fetch_cached(search_url(make, slug, page), RAW_DIR, session, delay_s, max_delay_s)
            )
            found += [s for s in page_slugs if s not in found]
            if total is None or page * PAGE_SIZE >= total:
                break
            page += 1
    return found if cap is None else found[:cap]


def crawl(
    cap: int | None, delay_s: float = DELAY_S, max_delay_s: float | None = None, models: list[str] | None = None
) -> Path:
    session = make_session()
    manifest_path = RAW_DIR / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tracker = GoneTracker()
    chosen = [m for m in MODELS if not models or f"{m[1]}/{m[2]}" in models]
    chosen.sort(key=lambda m: models.index(f"{m[1]}/{m[2]}") if models else 0)
    for category, make, model in chosen:
        key = f"{make}/{model}"
        slugs = collect_model_slugs(make, SLUGS.get(key, [model]), cap, session, delay_s, max_delay_s)
        urls = [detail_url(s) for s in slugs if allowed_by_robots(detail_url(s))]
        print(f"{key}: {len(urls)} used / reconditioned ads", flush=True)
        for i, url in enumerate(urls, 1):
            try:
                fetch_cached(url, RAW_DIR, session, delay_s, max_delay_s)
                tracker.ok()
            except ListingGone:
                tracker.gone()
            if i % 50 == 0:
                print(f"  {key}: {i}/{len(urls)} detail pages", flush=True)
        manifest[key] = {"category": category, "urls": urls}
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest_path


def parsed_rows() -> list[dict]:
    """Rows from every cached ikman ad page (used by src.data.parse_listings), whether or not its model has finished
    crawling; the model comes from the page's brand and model fields."""
    from src.data.parse_listings import CATEGORY_OF, model_key_for

    rows = []
    for path in sorted(RAW_DIR.glob("*.html")):
        row = parse_detail_page(path.read_text(encoding="utf-8"), path.name)
        key = row and model_key_for(row["make"], row["model_raw"])
        if not key:
            continue
        row["model_key"] = key
        row["body_category"] = CATEGORY_OF[key]
        row["scraped_at"] = datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cap", type=int, default=None, help="max ads per model (default: all)")
    parser.add_argument("--delay", type=float, default=DELAY_S, help="minimum seconds between requests")
    parser.add_argument("--models", nargs="*", help="make/model keys, crawled in the order given (default: all)")
    parser.add_argument("--max-delay", type=float, default=None, help="random wait between --delay and this")
    args = parser.parse_args()
    if args.delay < DELAY_S:
        parser.error(f"--delay must be at least {DELAY_S} s")
    try:
        print(f"manifest -> {crawl(args.cap, args.delay, args.max_delay, args.models)}")
    except ScrapeBlocked as err:
        print(f"STOPPED: ikman refused a request ({err}). Not retrying; report to the user.")
        raise SystemExit(2) from err


if __name__ == "__main__":
    main()
