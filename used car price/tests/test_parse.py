import re
from pathlib import Path

import pytest

from src.data import parse_listings as pl

FIXTURES = Path(__file__).parent / "fixtures"
PHONE_LIKE = re.compile(r"\d(?:[\s-]?\d){8,}")  # 9+ digits, optionally spaced: what a phone number looks like


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rs. 7,500,000", 7_500_000),
        ("Rs.7500000", 7_500_000),
        ("72.5 lakhs", 7_250_000),
        ("72.5 Lakh", 7_250_000),
        ("7.25M", 7_250_000),
        ("7.25 mn", 7_250_000),
        ("Negotiable", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_price_cases(text, expected):
    assert pl.parse_price(text) == expected


@pytest.mark.parametrize(("text", "expected"), [("100,000 km", 100_000), ("45000km", 45_000), ("", None), (None, None)])
def test_parse_mileage(text, expected):
    assert pl.parse_mileage(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("1500", 1500), ("1500cc", 1500), ("1,496", 1496), ("0", None), ("", None)]
)
def test_parse_cc(text, expected):
    assert pl.parse_cc(text) == expected


def test_scrub_text_removes_contacts():
    text = "1st owner. call 077 123 4567, 0771234567 or +94 71 234 5678 / 011-2345678, a@b.lk, www.x.lk/ad"
    clean = pl.scrub_text(text)
    assert not PHONE_LIKE.search(clean)
    assert "@" not in clean and "www." not in clean
    assert "1st owner" in clean


def test_scrub_text_keeps_prices_and_mileage():
    assert "7,500,000" in pl.scrub_text("price 7,500,000 negotiable, 100000 km")
    assert "100000 km" in pl.scrub_text("price 7,500,000 negotiable, 100000 km")


def test_listing_id_is_stable_hash():
    a = pl.listing_id("riyasewana", "12772764")
    assert a == pl.listing_id("riyasewana", "12772764")
    assert len(a) == 64 and "12772764" not in a


def test_source_id_from_url():
    assert pl.source_id("https://riyasewana.com/buy/toyota-aqua-sale-homagama-12772764") == "12772764"


def test_parse_detail_page_fixture():
    html = (FIXTURES / "detail_page.html").read_text(encoding="utf-8")
    row = pl.parse_detail_page(html, "https://riyasewana.com/buy/toyota-aqua-sale-homagama-12772764")
    assert row["listing_id"] == pl.listing_id("riyasewana", "12772764")
    assert row["make"] == "Toyota" and row["model_raw"] == "Aqua"
    assert row["yom"] == 2015
    assert row["mileage_km"] == 100_000
    assert row["engine_cc"] == 1500
    assert row["fuel_type"] == "petrol"
    assert row["transmission"] == "automatic"
    assert row["condition"] == "registered"
    assert row["town"] == "Homagama"
    assert row["posted_at"] == "2026-12-04"
    assert row["price_lkr"] == 7_500_000
    assert row["n_options"] == 3
    assert "1st owner" in row["description_clean"]
    flat = " ".join(str(v) for k, v in row.items() if k != "listing_id")  # the hex hash can contain digit runs
    assert "Test Seller" not in flat  # the seller's name never leaves the page
    assert "example.com" not in flat
    assert not PHONE_LIKE.search(row["description_clean"])
    assert "riyasewana.com/buy" not in flat  # no raw URL


def test_parse_detail_page_rejects_non_listing():
    assert pl.parse_detail_page("<html><body>Ad removed</body></html>", "https://riyasewana.com/buy/x-1") is None


@pytest.mark.parametrize("plate", ["CAJ-1234", "CAJ 1234", "WP CAB-5678", "KX-9012", "cbh1234"])
def test_scrub_text_removes_number_plates(plate):
    clean = pl.scrub_text(f"Aqua G {plate} 2015 registered")
    assert plate.lower() not in clean.lower()
    assert "Aqua G" in clean and "2015 registered" in clean


def test_scrub_text_keeps_years_after_short_words():
    assert pl.scrub_text("the 2015 model, new 1500 engine") == "the 2015 model, new 1500 engine"
