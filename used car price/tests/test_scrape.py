from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.data import scrape_riyasewana as sr

FIXTURES = Path(__file__).parent / "fixtures"


def _session(status: int = 200, text: str = "<html>ok</html>") -> MagicMock:
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=status, text=text)
    return session


def test_search_url():
    assert sr.search_url("suvs", "honda", "vezel", 2) == "https://riyasewana.com/search/suvs/honda/vezel?page=2"
    assert sr.search_url("cars", "toyota", "aqua", 1) == "https://riyasewana.com/search/cars/toyota/aqua"


def test_parse_search_page():
    total, urls = sr.parse_search_page((FIXTURES / "search_page.html").read_text(encoding="utf-8"))
    assert total == 549
    assert urls == [
        "https://riyasewana.com/buy/toyota-aqua-sale-colombo-11111111",
        "https://riyasewana.com/buy/toyota-aqua-g-sale-kandy-22222222",
        "https://riyasewana.com/buy/toyota-aqua-s-sale-galle-33333333",
    ]


def test_parse_search_page_without_results():
    assert sr.parse_search_page("<html><body>No results</body></html>") == (None, [])


def test_fetch_cached_uses_cache(tmp_path):
    url = "https://riyasewana.com/search/cars/toyota/aqua"
    sr.cache_path(url, tmp_path).write_text("<html>cached</html>", encoding="utf-8")
    session = _session()
    assert sr.fetch_cached(url, tmp_path, session, delay_s=0) == "<html>cached</html>"
    session.get.assert_not_called()


def test_fetch_cached_writes_cache(tmp_path):
    url = "https://riyasewana.com/buy/x-1"
    session = _session(text="<html>fresh</html>")
    assert sr.fetch_cached(url, tmp_path, session, delay_s=0) == "<html>fresh</html>"
    assert sr.cache_path(url, tmp_path).read_text(encoding="utf-8") == "<html>fresh</html>"
    session.get.assert_called_once()


def test_fetch_blocked_on_captcha(tmp_path):
    with pytest.raises(sr.ScrapeBlocked):
        sr.fetch_cached("https://riyasewana.com/a", tmp_path, _session(text="Please solve this CAPTCHA"), delay_s=0)
    assert not any(tmp_path.iterdir())  # a block page is never cached


def test_fetch_blocked_on_403(tmp_path):
    with pytest.raises(sr.ScrapeBlocked):
        sr.fetch_cached("https://riyasewana.com/a", tmp_path, _session(status=403), delay_s=0)


@pytest.mark.parametrize("status", [404, 410])
def test_removed_listing_is_gone_not_blocked(tmp_path, status):
    with pytest.raises(sr.ListingGone):
        sr.fetch_cached("https://riyasewana.com/buy/x-1", tmp_path, _session(status=status), delay_s=0)


def test_many_gone_in_a_row_counts_as_blocked():
    tracker = sr.GoneTracker(limit=3)
    tracker.gone()
    tracker.ok()  # a normal page resets the streak
    tracker.gone()
    tracker.gone()
    with pytest.raises(sr.ScrapeBlocked):
        tracker.gone()


def test_never_requests_disallowed_paths(tmp_path):
    with pytest.raises(ValueError):
        sr.fetch_cached("https://riyasewana.com/get-phone.php?id=1", tmp_path, _session(), delay_s=0)


def test_crawl_passes_the_delay_to_every_fetch(monkeypatch, tmp_path):
    seen = []

    def fake_fetch(url, cache_dir, session, delay_s=0.0):
        seen.append(delay_s)
        return "<html></html>"

    monkeypatch.setattr(sr, "fetch_cached", fake_fetch)
    monkeypatch.setattr(sr, "RAW_DIR", tmp_path)
    sr.crawl([("cars", "toyota", "aqua")], cap=5, delay_s=7.5)
    assert seen and set(seen) == {7.5}
