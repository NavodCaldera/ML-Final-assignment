import json

import pytest

from src.data import scrape_ikman as si


def _page(payload: dict) -> str:
    return f"<html><script>window.initialData = {json.dumps(payload)}</script></html>"


def _card(slug: str, details: str, price: str = "Rs 8,950,000") -> dict:
    return {"slug": slug, "title": "Toyota Aqua 2015", "details": details, "price": price, "shopName": "Some Dealer"}


def _detail(**overrides) -> dict:
    ad = {
        "id": "abc123", "slug": "toyota-aqua-2015-for-sale-colombo-1", "description": "1st owner. call 0771234567",
        "properties": [
            {"key": "brand", "value": "Toyota"}, {"key": "model", "value": "Aqua"},
            {"key": "model_year", "value": "2015"}, {"key": "condition", "value": "Used"},
            {"key": "transmission", "value": "Automatic"}, {"key": "fuel_type", "value": "Hybrid"},
            {"key": "engine_capacity", "value": "1,500 cc"}, {"key": "mileage", "value": "138,500 km"},
        ],
        "money": {"amount": "Rs 7,450,000"}, "adDate": "2026-12-05T01:15:07+05:30",
        "location": {"name": "Kohuwala"}, "area": {"name": "Colombo"},
        "contactCard": {"name": "Seller Name", "phoneNumbers": [{"number": "0771234567"}]},
        "shop": {"name": "Shop"}, "account": {"id": "x"},
    }
    ad.update(overrides)
    return {"adDetail": {"data": {"ad": ad}}}


def test_search_url_and_pagination():
    assert si.search_url("toyota", "aqua", 1) == "https://ikman.lk/en/ads/sri-lanka/cars/toyota/aqua"
    assert si.search_url("toyota", "aqua", 3) == "https://ikman.lk/en/ads/sri-lanka/cars/toyota/aqua?page=3"


@pytest.mark.parametrize(
    "url",
    [
        "https://ikman.lk/en/ads/sri-lanka/cars/toyota/aqua?sort=date",
        "https://ikman.lk/en/ads/sri-lanka/cars/toyota/aqua?tree.brand=x",
        "https://ikman.lk/en/ad/some--thing",
        "https://ikman.lk/en/ads/sri-lanka/cars?page=2&filters=x",
    ],
)
def test_robots_disallowed(url):
    assert not si.allowed_by_robots(url)


def test_robots_allowed():
    assert si.allowed_by_robots("https://ikman.lk/en/ads/sri-lanka/cars/toyota/aqua?page=2")
    assert si.allowed_by_robots("https://ikman.lk/en/ad/toyota-aqua-2015-for-sale-colombo-1")


def test_parse_search_skips_brand_new_and_dedupes():
    html = _page({"serp": {"ads": {"data": {
        "ads": [_card("a-1", "10 km | Hatchback | Brand New"), _card("b-2", "90,000 km | Hatchback | Used"),
                _card("c-3", "5,000 km | Hatchback | Reconditioned")],
        "topAds": [_card("b-2", "90,000 km | Hatchback | Used")],
        "paginationData": {"total": 60, "pageSize": 25, "activePage": 1},
    }}}})
    total, slugs = si.parse_search_page(html)
    assert total == 60
    assert slugs == ["b-2", "c-3"]


def test_parse_search_failure_page():
    assert si.parse_search_page(_page({"serp": {"ads": {"type": "Failure"}}})) == (None, [])


def test_parse_detail_keeps_facts_and_drops_personal_data():
    url = "https://ikman.lk/en/ad/toyota-aqua-2015-for-sale-colombo-1"
    row = si.parse_detail_page(_page(_detail()), url)
    assert row["source"] == "ikman"
    assert row["make"] == "Toyota" and row["model_raw"] == "Aqua" and row["yom"] == 2015
    assert row["mileage_km"] == 138_500 and row["engine_cc"] == 1500 and row["price_lkr"] == 7_450_000
    assert row["fuel_type"] == "hybrid" and row["transmission"] == "automatic" and row["condition"] == "registered"
    assert row["town"] == "Kohuwala" and row["posted_at"] == "2026-12-05"
    assert "0771234567" not in row["description_clean"]
    flat = json.dumps(row)
    assert "Seller Name" not in flat and "Shop" not in flat and len(row["listing_id"]) == 64


def test_parse_detail_reconditioned_and_negotiable():
    row = si.parse_detail_page(
        _page(_detail(properties=[{"key": "brand", "value": "Honda"}, {"key": "model", "value": "Fit"},
                                  {"key": "condition", "value": "Reconditioned"}],
                      description="price negotiable")),
        "https://ikman.lk/en/ad/x",
    )
    assert row["condition"] == "unregistered" and row["is_negotiable"] and row["mileage_km"] is None


def test_parse_detail_not_an_ad():
    assert si.parse_detail_page("<html>nothing</html>", "https://ikman.lk/en/ad/x") is None


def test_fetch_refuses_disallowed_url(tmp_path):
    with pytest.raises(ValueError):
        si.fetch_cached("https://ikman.lk/en/ads/sri-lanka/cars?sort=date", tmp_path, session=None)


def test_fetch_blocks_on_429(tmp_path, monkeypatch):
    class Resp:
        status_code = 429
        content = b""
        text = ""

    class Session:
        def get(self, url, timeout):
            return Resp()

    monkeypatch.setattr(si.time, "sleep", lambda s: None)
    with pytest.raises(si.ScrapeBlocked):
        si.fetch_cached("https://ikman.lk/en/ad/x", tmp_path, Session(), delay_s=5)


def test_fetch_waits_a_random_pause_between_min_and_max(tmp_path, monkeypatch):
    class Resp:
        status_code = 200
        content = b"<html>ok</html>"

    class Session:
        def get(self, url, timeout):
            return Resp()

    waits = []
    monkeypatch.setattr(si.time, "sleep", waits.append)
    monkeypatch.setattr(si, "_last_request", si.time.monotonic())
    si.fetch_cached("https://ikman.lk/en/ad/y", tmp_path, Session(), delay_s=15, max_delay_s=20)
    assert len(waits) == 1 and 14 < waits[0] <= 20
