"""Download NASA POWER monthly weather for every district and aggregate it to Maha / Yala seasons.

NASA POWER (https://power.larc.nasa.gov) gives free monthly weather for any point on Earth, built from reanalysis
(MERRA-2: rain, temperature, humidity, wind) and satellite data (CERES: solar radiation). Each district is
represented by one point (DISTRICTS in src/config.py).

Run from the project root:   python -m src.data.fetch_weather [--force]

1. Download   One request per district, for 1981 to the current year (or the year before, if the API does not
              accept the current year). The raw JSON response is cached unchanged in
              data/raw/weather/<district_slug>.json and is not downloaded again unless --force is given.
              data/raw/weather/manifest.json records the URL, time, HTTP status and size of every download.
2. Parse      Every cached response -> data/interim/weather_monthly.csv, one row per district and month.
3. Aggregate  Monthly rows -> data/interim/weather_seasonal.csv, one row per district, season and season_year.

Columns and units
-----------------
The units are the ones the API reports in the `parameters` metadata of every response. The code checks them on
every run and stops if one changes, because the column names below promise these units.

weather_monthly.csv
    district, year, month  month is 1-12 (the API's "month 13", the annual value, is dropped)
    rain_mm                total rain in the month, mm. The API gives PRECTOTCORR (bias-corrected precipitation)
                           as the month's average rate in "mm/day", so it is multiplied by the days in the month.
    t2m_c                  mean air temperature at 2 m, degrees C (API unit "C")
    t2m_max_c              highest hourly air temperature at 2 m during the month, degrees C (API unit "C").
                           For monthly data POWER defines T2M_MAX as the maximum hourly value in the period,
                           so this is the month's hottest hour, not the average daily maximum.
    t2m_min_c              lowest hourly air temperature at 2 m during the month, degrees C (T2M_MIN, same idea)
    rh2m_pct               mean relative humidity at 2 m, % (API unit "%")
    solar_mj_m2_day        all-sky solar radiation reaching a horizontal surface, MJ/m^2/day, i.e. the average
                           daily amount in the month (API unit "MJ/m^2/day")
    ws2m_m_s               mean wind speed at 2 m, m/s (API unit "m/s")

weather_seasonal.csv   (windows from SEASON_WINDOWS in src/config.py; season_year is the harvest year:
                        Maha = October of the previous year to March, Yala = April to September)
    district, season, season_year
    rain_total_mm          rain over the 6 window months, mm
    rain_early_mm          rain in window months 1-2, mm (Maha: Oct-Nov, Yala: Apr-May)
    rain_mid_mm            rain in window months 3-4, mm (Maha: Dec-Jan, Yala: Jun-Jul)
    rain_late_mm           rain in window months 5-6, mm (Maha: Feb-Mar, Yala: Aug-Sep)
    dry_months             number of window months with less than DRY_MONTH_THRESHOLD_MM (50 mm) of rain, 0-6
    t2m_mean_c             mean of the 6 monthly t2m_c values, degrees C
    t2m_max_mean_c         mean of the 6 monthly t2m_max_c values, degrees C
    t2m_min_mean_c         mean of the 6 monthly t2m_min_c values, degrees C
    rh2m_mean_pct          mean of the 6 monthly rh2m_pct values, %
    solar_mean_mj_m2_day   mean of the 6 monthly solar_mj_m2_day values, MJ/m^2/day
    ws2m_mean_m_s          mean of the 6 monthly ws2m_m_s values, m/s
    weather_months         how many of the 6 window months have rain data (6 = complete window)

Missing data is never filled in or guessed
------------------------------------------
* The API's fill value (-999, read from header.fill_value) becomes NaN. The API answers with every month of the
  requested years, so months it has not processed yet (the last weeks before the download) stay in
  weather_monthly.csv as rows with empty values.
* A season with fewer than 6 months of rain data keeps its row (weather_months says how many months it has),
  but every aggregate is NaN.
* A seasonal mean is also NaN when its own variable misses a month, even if rain is complete. Solar radiation,
  for example, starts in 1984 and its newest months arrive later than rain; an average of only the months that
  exist would describe a different part of the season.
"""

import argparse
import calendar
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from src.config import (
    DISTRICTS,
    DRY_MONTH_THRESHOLD_MM,
    HTTP_USER_AGENT,
    INTERIM_DIR,
    NASA_POWER_COMMUNITY,
    NASA_POWER_MONTHLY_URL,
    NASA_POWER_PARAMETERS,
    NASA_POWER_START_YEAR,
    RAW_WEATHER_DIR,
    SEASON_WINDOWS,
)

MANIFEST_PATH = RAW_WEATHER_DIR / "manifest.json"
MONTHLY_CSV = INTERIM_DIR / "weather_monthly.csv"
SEASONAL_CSV = INTERIM_DIR / "weather_seasonal.csv"

# Settings that keep the downloader polite to a free public API and robust to short outages.
REQUEST_TIMEOUT_S = 120  # the API builds a 45-year response on the fly, which can take a while
PAUSE_BETWEEN_DISTRICTS_S = 1.5  # never send the 25 requests back to back
MAX_ATTEMPTS = 4  # the first try plus up to 3 retries of a temporary failure
FIRST_RETRY_WAIT_S = 5  # exponential backoff: wait 5 s, then 10 s, then 20 s

# Our column for each NASA POWER parameter. Each name carries a unit, which check_units() verifies.
COLUMN_FOR_PARAMETER = {
    "PRECTOTCORR": "rain_mm",
    "T2M": "t2m_c",
    "T2M_MAX": "t2m_max_c",
    "T2M_MIN": "t2m_min_c",
    "RH2M": "rh2m_pct",
    "ALLSKY_SFC_SW_DWN": "solar_mj_m2_day",
    "WS2M": "ws2m_m_s",
}
MONTHLY_VALUE_COLUMNS = list(COLUMN_FOR_PARAMETER.values())

# Units (spelled as the API spells them) that the column names above assume. Rain is checked separately because
# it may need converting from a daily rate to a monthly total.
EXPECTED_UNITS = {
    "T2M": "C",
    "T2M_MAX": "C",
    "T2M_MIN": "C",
    "RH2M": "%",
    "ALLSKY_SFC_SW_DWN": "MJ/m^2/day",
    "WS2M": "m/s",
}
RAIN_RATE_UNIT = "mm/day"  # average per day over the month -> multiply by the number of days in the month
RAIN_TOTAL_UNITS = ("mm", "mm/month")  # already a monthly total -> keep as it is

# Seasonal mean column for each monthly column (temperature, humidity, solar radiation and wind are averaged).
SEASONAL_MEAN_COLUMNS = {
    "t2m_c": "t2m_mean_c",
    "t2m_max_c": "t2m_max_mean_c",
    "t2m_min_c": "t2m_min_mean_c",
    "rh2m_pct": "rh2m_mean_pct",
    "solar_mj_m2_day": "solar_mean_mj_m2_day",
    "ws2m_m_s": "ws2m_mean_m_s",
}
AGGREGATE_COLUMNS = [
    "rain_total_mm",
    "rain_early_mm",
    "rain_mid_mm",
    "rain_late_mm",
    "dry_months",
    *SEASONAL_MEAN_COLUMNS.values(),
]
SEASONAL_COLUMNS = ["district", "season", "season_year", *AGGREGATE_COLUMNS, "weather_months"]


# --------------------------------------------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------------------------------------------
def district_slug(district: str) -> str:
    """File-name form of a district name: lower case, spaces -> underscores ("Nuwara Eliya" -> "nuwara_eliya")."""
    return district.lower().replace(" ", "_")


def raw_path(district: str) -> Path:
    """Where the raw API response of a district is cached."""
    return RAW_WEATHER_DIR / f"{district_slug(district)}.json"


def build_url(lat: float, lon: float, start_year: int, end_year: int) -> str:
    """Request URL for one point. The full URL goes into the manifest, so every download can be repeated."""
    query = {
        "parameters": ",".join(NASA_POWER_PARAMETERS),
        "community": NASA_POWER_COMMUNITY,
        "longitude": lon,
        "latitude": lat,
        "start": start_year,
        "end": end_year,
        "format": "JSON",
    }
    return NASA_POWER_MONTHLY_URL + "?" + urlencode(query, safe=",")  # safe="," keeps the parameter list readable


def get_with_retries(url: str) -> requests.Response:
    """GET a URL, retrying temporary failures with exponential backoff (5 s, 10 s, 20 s).

    Temporary failures are network errors (no connection, timeout, connection dropped), HTTP 429 (too many
    requests) and HTTP 5xx (server error). Any other answer is returned as it is: a success, or an error such as
    HTTP 422 that sending the same request again cannot fix.
    """
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            wait_s = FIRST_RETRY_WAIT_S * 2 ** (attempt - 2)  # doubles each time, giving the server time to recover
            print(f"    {problem}; retrying in {wait_s} s (attempt {attempt} of {MAX_ATTEMPTS})")
            time.sleep(wait_s)
        try:
            response = requests.get(url, headers={"User-Agent": HTTP_USER_AGENT}, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as error:
            problem = f"network error ({type(error).__name__})"
            continue
        if response.status_code == 429 or response.status_code >= 500:
            problem = f"HTTP {response.status_code}"
            continue
        return response
    raise RuntimeError(f"NASA POWER request failed {MAX_ATTEMPTS} times (last problem: {problem}): {url}")


def end_year_rejected(response: requests.Response) -> bool:
    """True if the API refused the requested date range.

    For an end year beyond its data, NASA POWER answers HTTP 422 with the message "Please provide a correct end
    date. Your end date out of range. The data is available to 2026/12/31."
    """
    if response.status_code == 422:
        return True
    return 400 <= response.status_code < 500 and "date" in response.text.lower()


def download_district(lat: float, lon: float, end_year: int) -> tuple[requests.Response, str, int]:
    """Download one point for NASA_POWER_START_YEAR to end_year; if the API rejects end_year, use the year before.

    Returns the successful response, the URL that produced it and the end year actually used.
    """
    url = build_url(lat, lon, NASA_POWER_START_YEAR, end_year)
    response = get_with_retries(url)
    if end_year_rejected(response):
        # Early in a new year the API may not accept that year yet; the previous year is the next best range.
        print(f"    API rejected end year {end_year} (HTTP {response.status_code}): {response.text[:300]}")
        end_year -= 1
        print(f"    retrying with end year {end_year}")
        time.sleep(PAUSE_BETWEEN_DISTRICTS_S)
        url = build_url(lat, lon, NASA_POWER_START_YEAR, end_year)
        response = get_with_retries(url)
    if response.status_code != 200:
        raise RuntimeError(f"NASA POWER returned HTTP {response.status_code} for {url}: {response.text[:300]}")
    return response, url, end_year


def download_all(force: bool = False) -> None:
    """Download the raw weather of every district (skipping cached files unless force) and update the manifest."""
    RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the manifest entries of cached files: they record when those files were really downloaded.
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    # Ask for data up to the current year first. download_district returns the end year that worked, so after one
    # fallback the remaining districts ask for the previous year straight away.
    end_year = datetime.now(UTC).year
    for number, (district, point) in enumerate(DISTRICTS.items(), start=1):
        label = f"[{number:2d}/{len(DISTRICTS)}] {district}"
        path = raw_path(district)
        if path.exists() and not force:
            print(f"{label}: using cached {path.name}")
            continue

        response, url, end_year = download_district(point["lat"], point["lon"], end_year)
        payload = response.json()  # raises if the body is not JSON, so a broken file is never cached
        if "properties" not in payload:
            raise RuntimeError(f"{district}: the response holds no weather data: {response.text[:300]}")
        for message in payload.get("messages", []):  # the API reports warnings here
            print(f"    API message: {message}")
        path.write_bytes(response.content)  # the raw response, byte for byte

        manifest[district] = {
            "file": path.name,
            "lat": point["lat"],
            "lon": point["lon"],
            "url": url,
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "start": NASA_POWER_START_YEAR,
            "end": end_year,
            "http_status": response.status_code,
            "bytes": len(response.content),
        }
        # Saved after every district, so an interrupted run still leaves a correct record of what it downloaded.
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"{label}: downloaded {len(response.content):,} bytes ({NASA_POWER_START_YEAR}-{end_year})")
        time.sleep(PAUSE_BETWEEN_DISTRICTS_S)  # be polite to the free API

    not_recorded = [district for district in DISTRICTS if district not in manifest]
    if not_recorded:
        print(f"Note: no manifest entry for {', '.join(not_recorded)}; run with --force to download and record them.")


# --------------------------------------------------------------------------------------------------------------
# 2. Parse
# --------------------------------------------------------------------------------------------------------------
def read_units(payload: dict) -> dict[str, str]:
    """Unit of every parameter in a response, e.g. {"PRECTOTCORR": "mm/day", "T2M": "C", ...}."""
    return {parameter: info["units"] for parameter, info in payload["parameters"].items()}


def check_units(units: dict[str, str]) -> None:
    """Stop with a clear message if a unit is not the one our column names and the rain conversion assume."""
    for parameter, expected in EXPECTED_UNITS.items():
        if units.get(parameter) != expected:
            raise ValueError(
                f"{parameter} is reported in {units.get(parameter)!r}, but its column assumes {expected!r}"
            )
    rain_unit = units.get("PRECTOTCORR")
    if rain_unit != RAIN_RATE_UNIT and rain_unit not in RAIN_TOTAL_UNITS:
        raise ValueError(
            f"PRECTOTCORR is reported in {rain_unit!r}; only {RAIN_RATE_UNIT!r} (converted) or "
            f"{' / '.join(RAIN_TOTAL_UNITS)} (kept) give rain_mm as mm per month"
        )


def parse_power_response(payload: dict, district: str) -> pd.DataFrame:
    """Turn one raw monthly response into tidy rows: one per month, with our column names and units.

    In the response, properties.parameter holds one series per parameter, keyed "YYYYMM", e.g.
    {"T2M": {"198101": 25.9, ..., "198112": 26.1, "198113": 26.8, "198201": ...}, "PRECTOTCORR": {...}, ...}
    where month "13" is the annual value.
    """
    units = read_units(payload)
    check_units(units)

    # One column per parameter and one row per "YYYYMM" key (pandas lines the series up by their keys).
    table = pd.DataFrame(payload["properties"]["parameter"])
    table = table[list(COLUMN_FOR_PARAMETER)].rename(columns=COLUMN_FOR_PARAMETER)
    # The fill value (-999) means "no data". It must become NaN before any arithmetic touches it.
    table = table.replace(payload["header"]["fill_value"], np.nan)

    keys = list(table.index)  # "YYYYMM" strings
    table.insert(0, "district", district)
    table.insert(1, "year", [int(key[:4]) for key in keys])
    table.insert(2, "month", [int(key[4:]) for key in keys])
    table = table[table["month"] != 13]  # month 13 is the whole year, not a month
    table = table.sort_values(["year", "month"]).reset_index(drop=True)

    if units["PRECTOTCORR"] == RAIN_RATE_UNIT:
        # The value is the month's average rain per day, so the month's total is that rate x the number of days.
        # calendar.monthrange(year, month)[1] is the number of days, so a leap-year February gets 29.
        days = [calendar.monthrange(year, month)[1] for year, month in zip(table["year"], table["month"], strict=True)]
        # The API gives 2 decimals; rounding to 2 only removes floating-point noise such as 283.79999999999995.
        table["rain_mm"] = (table["rain_mm"] * days).round(2)
    return table


def load_raw_responses() -> dict[str, dict]:
    """The cached raw response of every district, in the order of DISTRICTS."""
    return {district: json.loads(raw_path(district).read_text(encoding="utf-8")) for district in DISTRICTS}


# --------------------------------------------------------------------------------------------------------------
# 3. Aggregate to seasons
# --------------------------------------------------------------------------------------------------------------
def summarise_window(window: pd.DataFrame) -> dict:
    """Aggregates of one season window: 6 monthly rows in calendar order, NaN where a month has no data.

    The columns are taken out as plain numpy arrays: for only 6 numbers numpy is much faster than pandas, and this
    function runs once for each of the ~2,300 district-seasons.
    """
    rain = window["rain_mm"].to_numpy()
    months_with_rain = int((~np.isnan(rain)).sum())  # ~ means "not": count the months whose rain is not NaN
    summary = {"weather_months": months_with_rain}
    if months_with_rain < len(rain):
        # Incomplete window: a total or mean over fewer months would be a guess, so every aggregate stays NaN.
        for column in AGGREGATE_COLUMNS:
            summary[column] = np.nan
        return summary

    summary["rain_total_mm"] = rain.sum()
    summary["rain_early_mm"] = rain[0:2].sum()  # window months 1-2
    summary["rain_mid_mm"] = rain[2:4].sum()  # window months 3-4
    summary["rain_late_mm"] = rain[4:6].sum()  # window months 5-6
    summary["dry_months"] = int((rain < DRY_MONTH_THRESHOLD_MM).sum())
    for monthly_column, seasonal_column in SEASONAL_MEAN_COLUMNS.items():
        values = window[monthly_column].to_numpy()
        # Each mean also needs all 6 of its own months (solar radiation can be missing while rain is complete).
        summary[seasonal_column] = np.nan if np.isnan(values).any() else values.mean()
    return summary


def aggregate_seasons(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per district, season and season_year with the seasonal weather described in the module docstring.

    A season is produced only if its whole window lies inside the months that `monthly` covers for the district.
    With data from January 1981, for example, the first Maha is season_year 1982, because Maha 1981 would need
    October-December 1980. Within a district the rows are in time order (Maha Y comes before Yala Y).
    """
    for season, window in SEASON_WINDOWS.items():
        if len(window) != 6:
            raise ValueError(f"The {season} window has {len(window)} months; the early/mid/late split assumes 6")

    rows = []
    for district, district_months in monthly.groupby("district", sort=False):
        # Label every month with one number, year * 100 + month (March 2020 -> 202003, like the API's keys). These
        # numbers sort in time order, so a window is a list of 6 of them and the data range is min() to max().
        by_month = district_months.set_index(district_months["year"] * 100 + district_months["month"])
        first_month, last_month = int(by_month.index.min()), int(by_month.index.max())
        for season_year in range(first_month // 100, last_month // 100 + 1):
            for season, window in SEASON_WINDOWS.items():
                # e.g. Maha 2020 -> [201910, 201911, 201912, 202001, 202002, 202003]
                window_months = [(season_year + year_offset) * 100 + month for year_offset, month in window]
                # Windows are listed in calendar order, so checking the first and the last month is enough.
                if window_months[0] < first_month or window_months[-1] > last_month:
                    continue
                # reindex returns the 6 window months in order; a month missing from the table becomes a NaN row.
                window_data = by_month.reindex(window_months)
                row = {"district": district, "season": season, "season_year": season_year}
                row.update(summarise_window(window_data))
                rows.append(row)

    seasonal = pd.DataFrame(rows, columns=SEASONAL_COLUMNS)
    # 3 decimals is far finer than the source data; rounding only removes floating-point noise.
    seasonal[AGGREGATE_COLUMNS] = seasonal[AGGREGATE_COLUMNS].round(3)
    # dry_months is a count: store it as a whole number that can still be missing (pandas' nullable Int64).
    seasonal["dry_months"] = seasonal["dry_months"].astype("Int64")
    return seasonal


# --------------------------------------------------------------------------------------------------------------
# Summary and command line
# --------------------------------------------------------------------------------------------------------------
def units_found(payloads: dict[str, dict]) -> dict[str, set[str]]:
    """Every unit reported for each parameter across all responses (one per parameter if the API is consistent)."""
    found: dict[str, set[str]] = {}
    for payload in payloads.values():
        for parameter, unit in read_units(payload).items():
            found.setdefault(parameter, set()).add(unit)
    return found


def format_year_month(year_month: int) -> str:
    """202610 -> "2026-10"."""
    return f"{year_month // 100}-{year_month % 100:02d}"


def print_summary(monthly: pd.DataFrame, seasonal: pd.DataFrame, units: dict[str, set[str]]) -> None:
    """Print what was built, so gaps in the data or a changed unit are noticed straight away."""
    print("\nUnits reported by NASA POWER:")
    for parameter, column in COLUMN_FOR_PARAMETER.items():
        print(f"  {parameter:18} {', '.join(sorted(units[parameter])):12} -> {column}")

    years = f"{monthly['year'].min()}-{monthly['year'].max()}"
    print(f"\n{MONTHLY_CSV.name}: {len(monthly):,} rows, {monthly['district'].nunique()} districts, years {years}")
    year_month = monthly["year"] * 100 + monthly["month"]  # e.g. 202610, so min / max give the first / last month
    print(f"  {'column':18} {'missing':>8}   months with data")
    for column in MONTHLY_VALUE_COLUMNS:
        has_data = monthly[column].notna()
        span = "none"
        if has_data.any():
            first, last = int(year_month[has_data].min()), int(year_month[has_data].max())
            span = f"{format_year_month(first)} to {format_year_month(last)}"
        print(f"  {column:18} {int((~has_data).sum()):8,}   {span}")

    print(f"\n{SEASONAL_CSV.name}: {len(seasonal):,} rows")
    for season in SEASON_WINDOWS:
        rows = seasonal[seasonal["season"] == season]
        complete = rows.loc[rows["weather_months"] == 6, "season_year"]
        print(
            f"  {season}: season_year {rows['season_year'].min()}-{rows['season_year'].max()}, "
            f"complete weather {complete.min()}-{complete.max()}, incomplete windows {len(rows) - len(complete)}"
        )
    print(f"  {'column':22} {'missing':>8}")
    for column in AGGREGATE_COLUMNS:
        print(f"  {column:22} {int(seasonal[column].isna().sum()):8,}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download NASA POWER monthly weather per district and aggregate it to Maha / Yala seasons."
    )
    parser.add_argument("--force", action="store_true", help="download again even if a cached file exists")
    args = parser.parse_args(argv)

    download_all(force=args.force)
    payloads = load_raw_responses()
    monthly = pd.concat(
        [parse_power_response(payload, district) for district, payload in payloads.items()], ignore_index=True
    )
    seasonal = aggregate_seasons(monthly)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    # "\n" line endings, so the CSVs come out byte-identical on Windows and Linux.
    monthly.to_csv(MONTHLY_CSV, index=False, lineterminator="\n")
    seasonal.to_csv(SEASONAL_CSV, index=False, lineterminator="\n")
    print(f"\nWrote {MONTHLY_CSV} and {SEASONAL_CSV}")
    print_summary(monthly, seasonal, units_found(payloads))


if __name__ == "__main__":
    main()
