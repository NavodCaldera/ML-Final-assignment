"""Turn cached riyasewana listing pages into one table: data/interim/parsed_listings.csv.

What it keeps (CLAUDE.md hard rule 3): vehicle fields, town, price, dates, the option tags and the description with
phone numbers, emails and links removed. What it never keeps: the seller's name ("Posted by ..."), phone numbers,
number plates, photos, the raw URL (only a SHA-256 hash of the site's listing number).

The description is kept only in this local, gitignored file so the text flags can be built from it in the next step;
it is never published (DECISIONS D10).

Run from the project folder:
    python -m src.data.parse_listings
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

import pandas as pd
from bs4 import BeautifulSoup

from src.config import INTERIM_DIR, MODELS, RAW_DIR
from src.data.scrape_riyasewana import MANIFEST, cache_path

SOURCE = "riyasewana"
OUT_PATH = INTERIM_DIR / "parsed_listings.csv"

# --- Number parsers -------------------------------------------------------------------------------------------------

_NUMBER = r"(\d+(?:[.,]\d+)*)"
_LAKH_RE = re.compile(_NUMBER + r"\s*(?:lakhs?|lks?|l)\b", re.IGNORECASE)
_MILLION_RE = re.compile(_NUMBER + r"\s*(?:m|mn|mil|million)\b", re.IGNORECASE)


def _to_float(number: str) -> float:
    return float(number.replace(",", ""))


def parse_price(text: str | None) -> int | None:
    """'Rs. 7,500,000' / '72.5 lakhs' / '7.25M' -> rupees; 'Negotiable' or empty -> None."""
    if not text:
        return None
    if match := _LAKH_RE.search(text):
        return round(_to_float(match.group(1)) * 100_000)
    if match := _MILLION_RE.search(text):
        return round(_to_float(match.group(1)) * 1_000_000)
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


def parse_mileage(text: str | None) -> int | None:
    """'100,000 km' -> 100000."""
    digits = re.sub(r"[^\d]", "", text or "")
    return int(digits) if digits else None


def parse_cc(text: str | None) -> int | None:
    """'1500' / '1500cc' / '1,496' -> cc; '0' or empty -> None (EVs and missing values)."""
    digits = re.sub(r"[^\d]", "", text or "")
    return int(digits) if digits and int(digits) > 0 else None


# --- Personal data ---------------------------------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Sri Lankan phone numbers: 0XX XXX XXXX, 07XXXXXXXX, +94 7X XXX XXXX ... = 9-11 digits with optional spaces/dashes.
# Commas are not allowed inside, so prices such as 7,500,000 survive.
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?94[\s-]?|0)\d(?:[\s-]?\d){7,9}(?!\d)")


# Sri Lankan number plates: optional province + 2-3 capital letters + 4 digits (WP CAB-1234, CAJ 1234, KX-9012),
# or lower case written together (cbh1234). Case matters, so "the 2015" or "new 1500" are kept.
_PLATE_RE = re.compile(r"\b(?:[A-Z]{2}\s)?[A-Z]{2,3}[\s-]?\d{4}\b|\b[a-z]{2,3}\d{4}\b")


def scrub_text(text: str) -> str:
    """Remove emails, links, phone numbers and number plates from free text."""
    text = _EMAIL_RE.sub(" ", text)
    text = _PLATE_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def source_id(url: str) -> str:
    """The site's listing number at the end of a /buy/ URL."""
    match = re.search(r"-(\d+)/?$", url)
    if not match:
        raise ValueError(f"no listing number in {url}")
    return match.group(1)


def listing_id(source: str, site_id: str) -> str:
    return hashlib.sha256(f"{source}:{site_id}".encode()).hexdigest()


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


CATEGORY_OF = {f"{make}/{model}": category for category, make, model in MODELS}


def model_key_for(make: str, model_raw: str) -> str | None:
    """Canonical model key (e.g. toyota/axio) from a page's make and model, or None if outside the scope.

    The model slug must appear in the model name; when several do ("Corolla Axio"), the later one names the model.
    """
    make_s, name = _squash(make), _squash(model_raw)
    best, best_pos = None, -1
    for key in CATEGORY_OF:
        key_make, key_model = key.split("/")
        pos = name.find(_squash(key_model))
        if _squash(key_make) == make_s and pos > best_pos:
            best, best_pos = key, pos
    return best


_CANONICAL_RE = re.compile(r'<link rel="canonical" href="([^"]+)"')


# --- Page parser -----------------------------------------------------------------------------------------------------

FUEL_MAP = {"petrol": "petrol", "hybrid": "hybrid", "electric": "electric", "diesel": "diesel"}
GEAR_MAP = {"automatic": "automatic", "manual": "manual", "tiptronic": "automatic", "cvt": "automatic"}


def _normalise(value: str | None, mapping: dict[str, str]) -> str:
    value = (value or "").strip().lower()
    for key, label in mapping.items():
        if key in value:
            return label
    return "unknown" if not value else "other"


def _condition(value: str | None) -> str:
    """'Registered (Used)' -> registered; 'Unregistered (Recondition)' -> unregistered; 'Brand New' -> brand_new."""
    value = (value or "").lower()
    if "unregistered" in value or "recondition" in value:
        return "unregistered"
    if "brand new" in value:
        return "brand_new"
    if "registered" in value or "used" in value:
        return "registered"
    return "unknown"


def _posted_date(value: str | None) -> str | None:
    """'2026 Dec 04, 10:02 pm' -> '2026-12-04'."""
    if not value:
        return None
    try:
        return datetime.strptime(value.split(",")[0].strip(), "%Y %b %d").date().isoformat()
    except ValueError:
        return None


def parse_detail_page(html: str, url: str) -> dict | None:
    """One listing page -> one row of facts. Returns None for a page that is not a listing (e.g. a removed ad)."""
    soup = BeautifulSoup(html, "html.parser")
    fields = {
        row.select_one(".detail-label").get_text(strip=True): row.select_one(".detail-value").get_text(" ", strip=True)
        for row in soup.select(".detail-card .detail-row")
        if row.select_one(".detail-label") and row.select_one(".detail-value")
    }
    if "Make" not in fields or "Model" not in fields:
        return None

    price_node = soup.select_one(".price-card .price-amount")
    price_text = price_node.get_text(" ", strip=True) if price_node else ""
    body = soup.select_one(".more-card .more-card-body")
    description = scrub_text(body.get_text(" ", strip=True)) if body else ""
    options = [chip.get_text(strip=True) for chip in soup.select(".option-chip")]
    year = re.sub(r"[^\d]", "", fields.get("Year", ""))

    return {
        "listing_id": listing_id(SOURCE, source_id(url)),
        "source": SOURCE,
        "posted_at": _posted_date(fields.get("Ad Date")),
        "make": fields["Make"].strip(),
        "model_raw": fields["Model"].strip(),
        "yom": int(year) if year else None,
        "mileage_km": parse_mileage(fields.get("Mileage")),
        "engine_cc": parse_cc(fields.get("Engine (cc)")),
        "fuel_type": _normalise(fields.get("Fuel Type"), FUEL_MAP),
        "transmission": _normalise(fields.get("Gear"), GEAR_MAP),
        "condition": _condition(fields.get("Condition")),
        "town": fields.get("Location", "").strip() or "unknown",
        "price_lkr": parse_price(price_text),
        "is_negotiable": "negotiable" in (price_text + " " + description).lower(),
        "n_options": len(options),
        "options": "|".join(options),
        "description_clean": description,
    }


def riyasewana_rows() -> tuple[list[dict], int]:
    """Rows from every cached riyasewana listing page (search pages are skipped), whether or not its model has
    finished crawling. The model comes from the manifest when the page is listed there, else from the page."""
    manifest_path = RAW_DIR / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    key_of = {cache_path(u, RAW_DIR).name: key for key, info in manifest.items() for u in info["urls"]}
    rows, skipped = [], 0
    for path in sorted(RAW_DIR.glob("*.html")):
        html = path.read_text(encoding="utf-8")
        match = _CANONICAL_RE.search(html)
        if not match or "/buy/" not in match.group(1):
            continue  # a search page
        row = parse_detail_page(html, match.group(1))
        key = key_of.get(path.name) or (row and model_key_for(row["make"], row["model_raw"]))
        if row is None or key is None:
            skipped += 1
            continue
        row["model_key"] = key
        row["body_category"] = CATEGORY_OF[key]
        row["scraped_at"] = datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()
        rows.append(row)
    return rows, skipped


def main() -> None:
    from src.data.scrape_ikman import parsed_rows as ikman_rows  # second source (D25); imported here to avoid a cycle

    rows, skipped = riyasewana_rows()
    ikman = ikman_rows()
    df = pd.DataFrame(rows + ikman).drop_duplicates("listing_id")
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(
        f"{len(df)} listings parsed ({len(rows)} riyasewana, {len(ikman)} ikman; {skipped} pages not listings or"
        f" outside the model list) -> {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
