"""Offline tests for src/data/fetch_weather.py. Nothing here touches the network.

The fake API responses below copy the structure of a real NASA POWER monthly response (header, parameters
metadata, "YYYYMM" keys, month 13 = annual value, -999 = no data) but hold only a few made-up months, so every
expected value can be worked out by hand. They are test fixtures, not dataset data.
"""

import json
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
import requests

from src.config import HTTP_USER_AGENT, NASA_POWER_COMMUNITY, NASA_POWER_MONTHLY_URL, NASA_POWER_PARAMETERS
from src.data import fetch_weather

FILL = -999.0  # NASA POWER's "no data" value (header.fill_value)

# Units exactly as the real API writes them in the `parameters` metadata.
API_UNITS = {
    "PRECTOTCORR": "mm/day",
    "T2M": "C",
    "T2M_MAX": "C",
    "T2M_MIN": "C",
    "RH2M": "%",
    "ALLSKY_SFC_SW_DWN": "MJ/m^2/day",
    "WS2M": "m/s",
}


def make_response(rain: dict, other: dict | None = None, units: dict | None = None) -> dict:
    """A tiny NASA POWER monthly response with the same structure as the real one.

    rain: {"YYYYMM": PRECTOTCORR value}. Every other parameter is 20.0 for the same months, unless `other` gives
    its series. `units` replaces some of the units in the metadata.
    """
    parameter = {"PRECTOTCORR": rain}
    for name in API_UNITS:
        if name != "PRECTOTCORR":
            parameter[name] = (other or {}).get(name, {key: 20.0 for key in rain})
    metadata_units = {**API_UNITS, **(units or {})}
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [80.05, 6.9, 123.66]},
        "properties": {"parameter": parameter},
        "header": {
            "title": "NASA/POWER Source Native Resolution Monthly and Annual",
            "api": {"version": "v2.10.1", "name": "POWER Monthly and Annual API"},
            "sources": ["MERRA2", "SRB", "SYN1DEG", "POWER"],
            "fill_value": FILL,
            "time_standard": "LST",
            "start": "20190101",
            "end": "20201231",
        },
        "messages": [],
        "parameters": {name: {"units": unit, "longname": name} for name, unit in metadata_units.items()},
        "times": {"data": 0.5, "process": 0.01},
    }


def parse(payload: dict) -> pd.DataFrame:
    return fetch_weather.parse_power_response(payload, district="Colombo")


# ---------------------------------------------------------------------------------------------------------------
# Parsing one response into monthly rows
# ---------------------------------------------------------------------------------------------------------------
def test_each_parameter_lands_in_its_named_column():
    month = "202001"
    payload = make_response(
        {month: 1.0},
        other={
            "T2M": {month: 27.0},
            "T2M_MAX": {month: 33.0},
            "T2M_MIN": {month: 21.0},
            "RH2M": {month: 80.0},
            "ALLSKY_SFC_SW_DWN": {month: 18.0},
            "WS2M": {month: 3.0},
        },
    )
    monthly = parse(payload)
    assert list(monthly.columns) == [
        "district", "year", "month", "rain_mm", "t2m_c", "t2m_max_c", "t2m_min_c", "rh2m_pct",
        "solar_mj_m2_day", "ws2m_m_s",
    ]  # fmt: skip
    assert monthly.to_dict("records") == [
        {
            "district": "Colombo", "year": 2020, "month": 1,
            "rain_mm": 31.0,  # 1 mm/day for the 31 days of January
            "t2m_c": 27.0, "t2m_max_c": 33.0, "t2m_min_c": 21.0, "rh2m_pct": 80.0,
            "solar_mj_m2_day": 18.0, "ws2m_m_s": 3.0,
        }
    ]  # fmt: skip


def test_month_13_annual_value_is_dropped():
    monthly = parse(make_response({"201911": 1.0, "201912": 1.0, "201913": 1.0, "202001": 1.0}))
    assert list(zip(monthly["year"], monthly["month"], strict=True)) == [(2019, 11), (2019, 12), (2020, 1)]


def test_fill_value_becomes_nan():
    payload = make_response(
        {"202001": FILL, "202002": 2.0},
        other={"ALLSKY_SFC_SW_DWN": {"202001": 18.5, "202002": FILL}},
    )
    monthly = parse(payload)
    # NaN, not -999 and not -999 x 31 days: the fill value must be removed before the unit conversion.
    assert monthly["rain_mm"].isna().tolist() == [True, False]
    assert monthly["solar_mj_m2_day"].isna().tolist() == [False, True]


def test_rain_rate_is_converted_to_a_monthly_total():
    # 2 mm/day in every month, so the total only depends on the number of days in the month.
    monthly = parse(make_response({"201902": 2.0, "202002": 2.0, "202004": 2.0, "202012": 2.0}))
    assert monthly["rain_mm"].tolist() == [56.0, 58.0, 60.0, 62.0]  # 28 days, 29 (leap year 2020), 30, 31


def test_rain_that_is_already_a_monthly_total_is_kept():
    monthly = parse(make_response({"202001": 150.5}, units={"PRECTOTCORR": "mm"}))
    assert monthly["rain_mm"].tolist() == [150.5]


@pytest.mark.parametrize(
    ("parameter", "unit"),
    [("PRECTOTCORR", "in/day"), ("ALLSKY_SFC_SW_DWN", "kW-hr/m^2/day"), ("T2M", "F")],
)
def test_unexpected_unit_stops_the_parse(parameter, unit):
    # The column names (rain_mm, solar_mj_m2_day, t2m_c, ...) promise a unit, so a different unit must not pass.
    with pytest.raises(ValueError, match=parameter):
        parse(make_response({"202001": 2.0}, units={parameter: unit}))


# ---------------------------------------------------------------------------------------------------------------
# Aggregating monthly rows to seasons
# ---------------------------------------------------------------------------------------------------------------
MONTHLY_DEFAULTS = {
    "rain_mm": 100.0,
    "t2m_c": 27.0,
    "t2m_max_c": 33.0,
    "t2m_min_c": 21.0,
    "rh2m_pct": 80.0,
    "solar_mj_m2_day": 18.0,
    "ws2m_m_s": 3.0,
}


def make_monthly(first: tuple[int, int], last: tuple[int, int], **columns: list) -> pd.DataFrame:
    """A table like weather_monthly.csv for one district, one row per month from `first` to `last` (year, month).

    Columns not passed in `columns` (as one value per month) get the constant from MONTHLY_DEFAULTS.
    """
    months = []
    year, month = first
    while (year, month) <= last:
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    table = pd.DataFrame({"district": "Colombo", "year": [y for y, _ in months], "month": [m for _, m in months]})
    for column, default in MONTHLY_DEFAULTS.items():
        table[column] = columns.get(column, default)
    return table


def season_row(seasonal: pd.DataFrame, season: str, season_year: int) -> pd.Series:
    """The one row of a season (the assert fails if the season is missing or appears twice)."""
    rows = seasonal[(seasonal["season"] == season) & (seasonal["season_year"] == season_year)]
    assert len(rows) == 1
    return rows.iloc[0]


def numbered_rain_2019_2020() -> pd.DataFrame:
    """Jan 2019 - Dec 2020 where rain = month number in 2019 (1..12 mm) and 100 + month number in 2020
    (101..112 mm), so every seasonal total shows exactly which months were used."""
    rain = [float(m) for m in range(1, 13)] + [100.0 + m for m in range(1, 13)]
    return make_monthly((2019, 1), (2020, 12), rain_mm=rain)


def test_maha_window_crosses_the_calendar_year():
    maha = season_row(fetch_weather.aggregate_seasons(numbered_rain_2019_2020()), "Maha", 2020)
    assert maha["rain_total_mm"] == 10 + 11 + 12 + 101 + 102 + 103  # Oct-Dec 2019 + Jan-Mar 2020
    assert maha["rain_early_mm"] == 10 + 11  # Oct + Nov 2019
    assert maha["rain_mid_mm"] == 12 + 101  # Dec 2019 + Jan 2020
    assert maha["rain_late_mm"] == 102 + 103  # Feb + Mar 2020
    assert maha["weather_months"] == 6


def test_yala_window_is_april_to_september_of_the_same_year():
    yala = season_row(fetch_weather.aggregate_seasons(numbered_rain_2019_2020()), "Yala", 2020)
    assert yala["rain_total_mm"] == 104 + 105 + 106 + 107 + 108 + 109
    assert yala["rain_early_mm"] == 104 + 105  # Apr + May
    assert yala["rain_mid_mm"] == 106 + 107  # Jun + Jul
    assert yala["rain_late_mm"] == 108 + 109  # Aug + Sep


def test_dry_months_counts_months_with_less_than_50_mm():
    # Yala 2020 window. Exactly 50 mm is not dry: the rule is "less than DRY_MONTH_THRESHOLD_MM (50 mm)".
    monthly = make_monthly((2020, 4), (2020, 9), rain_mm=[10.0, 49.9, 50.0, 120.0, 0.0, 300.0])
    yala = season_row(fetch_weather.aggregate_seasons(monthly), "Yala", 2020)
    assert yala["dry_months"] == 3  # 10, 49.9 and 0 mm


def test_temperature_humidity_solar_and_wind_are_six_month_means():
    monthly = make_monthly(
        (2020, 4),
        (2020, 9),
        t2m_c=[26.0, 27.0, 28.0, 29.0, 30.0, 31.0],
        t2m_max_c=[30.0, 31.0, 32.0, 33.0, 34.0, 35.0],
        t2m_min_c=[20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
        rh2m_pct=[70.0, 71.0, 72.0, 73.0, 74.0, 75.0],
        solar_mj_m2_day=[15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
        ws2m_m_s=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    yala = season_row(fetch_weather.aggregate_seasons(monthly), "Yala", 2020)
    assert yala["t2m_mean_c"] == pytest.approx(28.5)
    assert yala["t2m_max_mean_c"] == pytest.approx(32.5)
    assert yala["t2m_min_mean_c"] == pytest.approx(22.5)
    assert yala["rh2m_mean_pct"] == pytest.approx(72.5)
    assert yala["solar_mean_mj_m2_day"] == pytest.approx(17.5)
    assert yala["ws2m_mean_m_s"] == pytest.approx(3.5)


def test_seasonal_table_has_the_documented_columns():
    seasonal = fetch_weather.aggregate_seasons(make_monthly((2020, 4), (2020, 9)))
    assert list(seasonal.columns) == [
        "district", "season", "season_year", "rain_total_mm", "rain_early_mm", "rain_mid_mm", "rain_late_mm",
        "dry_months", "t2m_mean_c", "t2m_max_mean_c", "t2m_min_mean_c", "rh2m_mean_pct", "solar_mean_mj_m2_day",
        "ws2m_mean_m_s", "weather_months",
    ]  # fmt: skip


@pytest.mark.parametrize("gap", ["rain is NaN", "month row is missing"])
def test_incomplete_window_keeps_its_row_but_every_aggregate_is_nan(gap):
    monthly = make_monthly((2020, 4), (2020, 9))
    if gap == "rain is NaN":
        monthly.loc[monthly["month"] == 6, "rain_mm"] = np.nan
    else:
        monthly = monthly[monthly["month"] != 6]
    yala = season_row(fetch_weather.aggregate_seasons(monthly), "Yala", 2020)
    assert yala["weather_months"] == 5
    aggregates = yala.drop(["district", "season", "season_year", "weather_months"])
    assert aggregates.isna().all()  # nothing is filled in or averaged over the 5 months that exist


def test_a_mean_is_nan_when_its_own_variable_misses_a_month():
    # Rain is complete, but solar radiation is missing for one month (as in 1981-1983 in the real data). The solar
    # mean must not be an average of only 5 months; the other aggregates are still computed.
    monthly = make_monthly((2020, 4), (2020, 9), solar_mj_m2_day=[15.0, 16.0, np.nan, 18.0, 19.0, 20.0])
    yala = season_row(fetch_weather.aggregate_seasons(monthly), "Yala", 2020)
    assert pd.isna(yala["solar_mean_mj_m2_day"])
    assert yala["rain_total_mm"] == 600.0
    assert yala["t2m_mean_c"] == pytest.approx(27.0)
    assert yala["weather_months"] == 6


def test_only_seasons_whose_window_lies_inside_the_data_are_produced():
    # Data from Jan 1981 to Dec 1982. Maha 1981 would need Oct-Dec 1980 and Maha 1983 would need Jan-Mar 1983.
    seasonal = fetch_weather.aggregate_seasons(make_monthly((1981, 1), (1982, 12)))
    produced = sorted(zip(seasonal["season"], seasonal["season_year"], strict=True))
    assert produced == [("Maha", 1982), ("Yala", 1981), ("Yala", 1982)]


# ---------------------------------------------------------------------------------------------------------------
# Download helpers (requests.get and time.sleep are replaced, so no request leaves the machine)
# ---------------------------------------------------------------------------------------------------------------
class FakeResponse:
    """Stands in for requests.Response, with the attributes fetch_weather reads."""

    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self.content = json.dumps(body).encode("utf-8")
        self.text = self.content.decode("utf-8")

    def json(self) -> dict:
        return json.loads(self.content)


# The body NASA POWER really sends (HTTP 422) when the end year is later than its data.
END_YEAR_REJECTED = {
    "header": "The POWER Monthly and Annual API failed to complete your request; please review the errors below "
    "and the POWER Docs (https://power.larc.nasa.gov/docs/).",
    "messages": ["Please provide a correct end date. Your end date out of range. The data is available to 2025/12/31."],
}


def test_cache_file_is_named_after_the_district_slug():
    assert fetch_weather.raw_path("Nuwara Eliya").name == "nuwara_eliya.json"


def test_url_asks_for_the_district_point_and_year_range():
    url = fetch_weather.build_url(lat=6.9, lon=80.05, start_year=1981, end_year=2026)
    assert url.startswith(NASA_POWER_MONTHLY_URL + "?")
    assert parse_qs(urlparse(url).query) == {
        "parameters": [",".join(NASA_POWER_PARAMETERS)],
        "community": [NASA_POWER_COMMUNITY],
        "longitude": ["80.05"],
        "latitude": ["6.9"],
        "start": ["1981"],
        "end": ["2026"],
        "format": ["JSON"],
    }


def test_temporary_failures_are_retried_with_growing_waits(monkeypatch):
    answers = [
        requests.ConnectionError("connection reset"),
        FakeResponse(503, {}),
        FakeResponse(200, make_response({"202001": 2.0})),
    ]
    user_agents, waits = [], []

    def fake_get(url, headers, timeout):
        user_agents.append(headers["User-Agent"])
        answer = answers[len(user_agents) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fetch_weather.requests, "get", fake_get)
    monkeypatch.setattr(fetch_weather.time, "sleep", waits.append)
    response = fetch_weather.get_with_retries(NASA_POWER_MONTHLY_URL + "?start=1981")
    assert response.status_code == 200
    assert user_agents == [HTTP_USER_AGENT] * 3  # every attempt identifies the project politely
    assert len(waits) == 2
    assert waits[1] == 2 * waits[0]  # exponential backoff: each wait is double the previous one


def test_retrying_stops_after_max_attempts(monkeypatch):
    calls = []

    def fake_get(url, headers, timeout):
        calls.append(url)
        return FakeResponse(503, {})

    monkeypatch.setattr(fetch_weather.requests, "get", fake_get)
    monkeypatch.setattr(fetch_weather.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="503"):
        fetch_weather.get_with_retries(NASA_POWER_MONTHLY_URL + "?start=1981")
    assert len(calls) == fetch_weather.MAX_ATTEMPTS


def test_rejected_end_year_falls_back_to_the_previous_year(monkeypatch):
    requested = []

    def fake_get(url, headers, timeout):
        requested.append(url)
        if parse_qs(urlparse(url).query)["end"] == ["2026"]:
            return FakeResponse(422, END_YEAR_REJECTED)
        return FakeResponse(200, make_response({"202501": 2.0}))

    monkeypatch.setattr(fetch_weather.requests, "get", fake_get)
    monkeypatch.setattr(fetch_weather.time, "sleep", lambda seconds: None)
    response, url, end_year = fetch_weather.download_district(lat=6.9, lon=80.05, end_year=2026)
    assert response.status_code == 200
    assert end_year == 2025
    assert parse_qs(urlparse(url).query)["end"] == ["2025"]
    assert len(requested) == 2  # the 422 is not retried as if it were temporary: one request per end year
