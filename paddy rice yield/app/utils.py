"""Helpers for the Streamlit app: load the model and data, build one feature row, predict and explain.

The model is an sklearn pipeline / ensemble that takes the same columns as the dataset, so the app's job is to
build ONE row that looks exactly like a dataset row:
    - past yields and sown extent come from the dataset (the same rules as src/data/build_dataset.py),
    - this season's sown extent and weather come from the user (pre-filled with real or typical values),
    - rain_anomaly_pct is added by the model pipeline itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    DISTRICTS,
    INTERIM_DIR,
    MODELS_DIR,
    SEASON_WINDOWS,
    TARGET,
    VAL_END_YEAR,
)

WEATHER_COLUMNS = [
    "rain_total_mm",
    "rain_early_mm",
    "rain_mid_mm",
    "rain_late_mm",
    "dry_months",
    "t2m_mean_c",
    "t2m_max_mean_c",
    "t2m_min_mean_c",
    "rh2m_mean_pct",
    "solar_mean_mj_m2_day",
    "ws2m_mean_m_s",
]
DRY_MONTH_MM = 50.0
CLIMATE_YEARS = (1984, VAL_END_YEAR)  # "typical season" = average over the years the final model was trained on


# ----------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------
def load_model(path=MODELS_DIR / "final_model.joblib"):
    return joblib.load(path)


def load_metrics(path=MODELS_DIR / "metrics.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference() -> dict[str, pd.DataFrame]:
    """Dataset + seasonal and monthly weather (the weather tables also hold seasons DCS has not published yet)."""
    return {
        "data": pd.read_csv(DATASET_PATH),
        "weather": pd.read_csv(INTERIM_DIR / "weather_seasonal.csv"),
        "monthly": pd.read_csv(INTERIM_DIR / "weather_monthly.csv"),
    }


# ----------------------------------------------------------------------------------------------------------------
# Seasons
# ----------------------------------------------------------------------------------------------------------------
def season_label(season: str, year: int) -> str:
    return f"Maha {year - 1}/{str(year)[-2:]}" if season == "Maha" else f"Yala {year}"


def previous_season(season: str, year: int) -> tuple[str, int]:
    """Season just before on the time line: Maha Y -> Yala Y-1; Yala Y -> Maha Y."""
    return ("Yala", year - 1) if season == "Maha" else ("Maha", year)


def latest_unpublished_season(data: pd.DataFrame, weather: pd.DataFrame) -> tuple[str, int]:
    """The newest season with complete weather but no official yield yet: the natural one to predict."""
    known = set(
        zip(data.loc[data[TARGET].notna(), "season"], data.loc[data[TARGET].notna(), "season_year"], strict=True)
    )
    complete = weather[weather["weather_months"] == 6]
    candidates = sorted(
        {(s, y) for s, y in zip(complete["season"], complete["season_year"], strict=True)} - known,
        key=lambda k: 2 * k[1] + (k[0] == "Yala"),
    )
    return candidates[-1] if candidates else ("Yala", int(data["season_year"].max()))


def window_months(season: str, year: int) -> list[tuple[int, int]]:
    """(calendar year, month) of the six months in the season's weather window."""
    return [(year + offset, month) for offset, month in SEASON_WINDOWS[season]]


# ----------------------------------------------------------------------------------------------------------------
# Building one feature row
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class SeasonDefaults:
    """Values used to pre-fill the inputs, and where they came from."""

    sown_extent_ha: float
    weather: dict[str, float]
    monthly_rain: list[float]
    weather_source: str  # "observed" or "typical"
    actual_yield: float | None


def _value(data: pd.DataFrame, district: str, season: str, year: int, column: str) -> float:
    row = data[(data["district"] == district) & (data["season"] == season) & (data["season_year"] == year)]
    return float(row[column].iloc[0]) if len(row) and pd.notna(row[column].iloc[0]) else np.nan


def history_features(data: pd.DataFrame, district: str, season: str, year: int) -> dict[str, float]:
    """Past-yield features for any season, computed from the dataset exactly as build_dataset does."""
    same = [_value(data, district, season, year - k, TARGET) for k in (1, 2, 3)]
    prev_s, prev_y = previous_season(season, year)
    recent = [v for v in same if not np.isnan(v)]
    return {
        "prev_same_season_yield": same[0],
        "prev_season_yield": _value(data, district, prev_s, prev_y, TARGET),
        "rolling3_same_season_yield": float(np.mean(recent)) if recent else np.nan,
        "prev_same_season_sown_ha": _value(data, district, season, year - 1, "sown_extent_ha"),
    }


def season_defaults(ref: dict[str, pd.DataFrame], district: str, season: str, year: int) -> SeasonDefaults:
    """Real values when the season exists, otherwise last year's sown extent and the district's typical weather."""
    data, weather, monthly = ref["data"], ref["weather"], ref["monthly"]
    sown = _value(data, district, season, year, "sown_extent_ha")
    if np.isnan(sown):  # season not published: assume the same extent as the latest same season
        past = data[(data["district"] == district) & (data["season"] == season) & (data["season_year"] < year)]
        past = past.dropna(subset=["sown_extent_ha"])
        sown = float(past["sown_extent_ha"].iloc[-1]) if len(past) else 1000.0

    w = weather[(weather["district"] == district) & (weather["season"] == season) & (weather["season_year"] == year)]
    months = window_months(season, year)
    md = monthly[monthly["district"] == district]
    if len(w) and int(w["weather_months"].iloc[0]) == 6:
        values = {c: float(w[c].iloc[0]) for c in WEATHER_COLUMNS}
        rain = [float(md[(md["year"] == y) & (md["month"] == m)]["rain_mm"].iloc[0]) for y, m in months]
        source = "observed"
    else:
        lo, hi = CLIMATE_YEARS
        clim = weather[
            (weather["district"] == district) & (weather["season"] == season) & weather["season_year"].between(lo, hi)
        ]
        values = {c: float(clim[c].mean()) for c in WEATHER_COLUMNS}
        md_clim = md[md["year"].between(lo - 1, hi)]
        rain = [float(md_clim[md_clim["month"] == m]["rain_mm"].mean()) for _, m in months]
        source = "typical"
    actual = _value(data, district, season, year, TARGET)
    return SeasonDefaults(sown, values, rain, source, None if np.isnan(actual) else actual)


def apply_weather_inputs(
    defaults: SeasonDefaults, rain_total_mm: float, t2m_mean_c: float, rh2m_mean_pct: float, solar_mean: float
) -> dict[str, float]:
    """Turn the four user weather inputs into all eleven weather features.

    Rainfall: every month of the season is scaled by the same factor, so the early / mid / late split and the dry-
    month count follow the season's real (or typical) monthly pattern. Temperature: the hottest- and coldest-hour
    averages move by the same amount as the mean. Wind keeps its pre-filled value.
    """
    base = defaults.weather
    factor = rain_total_mm / base["rain_total_mm"] if base["rain_total_mm"] > 0 else 1.0
    months = [m * factor for m in defaults.monthly_rain]
    shift = t2m_mean_c - base["t2m_mean_c"]
    out = dict(base)
    out.update(
        rain_total_mm=float(sum(months)),
        rain_early_mm=float(sum(months[:2])),
        rain_mid_mm=float(sum(months[2:4])),
        rain_late_mm=float(sum(months[4:])),
        dry_months=float(sum(m < DRY_MONTH_MM for m in months)),
        t2m_mean_c=t2m_mean_c,
        t2m_max_mean_c=base["t2m_max_mean_c"] + shift,
        t2m_min_mean_c=base["t2m_min_mean_c"] + shift,
        rh2m_mean_pct=rh2m_mean_pct,
        solar_mean_mj_m2_day=solar_mean,
    )
    return out


def build_feature_row(
    ref: dict[str, pd.DataFrame],
    district: str,
    season: str,
    year: int,
    sown_extent_ha: float,
    weather: dict[str, float],
) -> pd.DataFrame:
    """One model-ready row (same columns as the dataset). Raises ValueError for impossible inputs."""
    if district not in DISTRICTS:
        raise ValueError(f"Unknown district: {district}")
    if season not in SEASON_WINDOWS:
        raise ValueError(f"Unknown season: {season}")
    if not sown_extent_ha or sown_extent_ha <= 0:
        raise ValueError("Sown extent must be more than 0 hectares.")
    if weather["rain_total_mm"] < 0:
        raise ValueError("Rainfall cannot be negative.")

    data = ref["data"]
    hist = history_features(data, district, season, year)
    existing = data[(data["district"] == district) & (data["season"] == season) & (data["season_year"] == year)]
    if len(existing) and pd.notna(existing["share_major_irrigation"].iloc[0]):
        src = existing.iloc[0]  # a published season: use its real irrigation mix and reporting flag
    else:  # a new season: assume the irrigation mix of the latest same season with a breakdown
        past = data[(data["district"] == district) & (data["season"] == season) & (data["season_year"] < year)]
        past = past.dropna(subset=["share_major_irrigation"])
        src = past.iloc[-1] if len(past) else data[data["district"] == district].iloc[-1]
    scheme_flag = int(src["scheme_areas_in_district"]) if len(existing) else 1  # new seasons use today's reporting

    row = {
        "district": district,
        "season": season,
        "season_year": year,
        "agro_zone": DISTRICTS[district]["agro_zone"],
        "province": DISTRICTS[district]["province"],
        "sown_extent_ha": sown_extent_ha,
        "log_sown_extent": float(np.log1p(sown_extent_ha)),
        "sown_change_ratio": sown_extent_ha / hist["prev_same_season_sown_ha"],
        "share_major_irrigation": float(src["share_major_irrigation"]),
        "share_minor_irrigation": float(src["share_minor_irrigation"]),
        "scheme_areas_in_district": scheme_flag,
        "prev_same_season_yield": hist["prev_same_season_yield"],
        "prev_season_yield": hist["prev_season_yield"],
        "rolling3_same_season_yield": hist["rolling3_same_season_yield"],
        **{c: float(weather[c]) for c in WEATHER_COLUMNS},
    }
    return pd.DataFrame([row])


def predict(model, row: pd.DataFrame) -> float:
    return float(np.asarray(model.predict(row))[0])


def recent_average(data: pd.DataFrame, district: str, season: str, year: int, n: int = 5, window: int = 10) -> float:
    """Average official yield of the last n same seasons within the `window` years before `year` (NaN if none).

    The window stops very old seasons from posing as "recent" (Jaffna Yala, for example, was last reported in 1983).
    """
    past = data[
        (data["district"] == district)
        & (data["season"] == season)
        & data["season_year"].between(year - window, year - 1)
    ]
    return float(past.dropna(subset=[TARGET]).tail(n)[TARGET].mean())
