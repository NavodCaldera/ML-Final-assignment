"""Project-wide settings: paths, districts, season windows, data sources and the time split.

Every script imports from here, so a setting (for example the season months or the split years) is defined once
and cannot drift between data preparation, training and the app.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------------------------------------------
# Paths (relative to the repository root, so the code runs the same locally and on the deployment server)
# --------------------------------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DCS_DIR = DATA_DIR / "raw" / "dcs"
RAW_WEATHER_DIR = DATA_DIR / "raw" / "weather"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DATASET_PATH = PROCESSED_DIR / "paddy_district_season.csv"

RANDOM_STATE = 42  # same seed as the course labs, used everywhere randomness appears

# --------------------------------------------------------------------------------------------------------------
# Districts
# --------------------------------------------------------------------------------------------------------------
# One representative point per district, used to download weather from NASA POWER. Each point is the approximate
# centre of the district, moved towards the main paddy-growing area for large districts (e.g. Hambantota ->
# Tissamaharama / Ambalantota side, Badulla -> Mahiyanganaya side). Coordinates are rounded to 0.05 degrees:
# NASA POWER weather is on a ~0.5 x 0.625 degree grid, so more precision would not change the data.
#
# agro_zone is the approximate dominant agro-climatic zone of the district's paddy land (Wet / Intermediate / Dry).
# Many districts span two zones, so this is a simplification; it is documented as a limitation in DATA_CARD.md.
DISTRICTS: dict[str, dict] = {
    # name            latitude, longitude, agro-zone,      province
    "Colombo":       {"lat": 6.90, "lon": 80.05, "agro_zone": "Wet", "province": "Western"},
    "Gampaha":       {"lat": 7.10, "lon": 80.05, "agro_zone": "Wet", "province": "Western"},
    "Kalutara":      {"lat": 6.60, "lon": 80.15, "agro_zone": "Wet", "province": "Western"},
    "Kandy":         {"lat": 7.30, "lon": 80.70, "agro_zone": "Wet", "province": "Central"},
    "Matale":        {"lat": 7.65, "lon": 80.65, "agro_zone": "Intermediate", "province": "Central"},
    "Nuwara Eliya":  {"lat": 7.05, "lon": 80.80, "agro_zone": "Intermediate", "province": "Central"},
    "Galle":         {"lat": 6.20, "lon": 80.25, "agro_zone": "Wet", "province": "Southern"},
    "Matara":        {"lat": 6.10, "lon": 80.55, "agro_zone": "Wet", "province": "Southern"},
    "Hambantota":    {"lat": 6.25, "lon": 81.15, "agro_zone": "Dry", "province": "Southern"},
    "Jaffna":        {"lat": 9.70, "lon": 80.10, "agro_zone": "Dry", "province": "Northern"},
    "Mannar":        {"lat": 8.90, "lon": 80.05, "agro_zone": "Dry", "province": "Northern"},
    "Vavuniya":      {"lat": 8.80, "lon": 80.50, "agro_zone": "Dry", "province": "Northern"},
    "Mullaitivu":    {"lat": 9.20, "lon": 80.70, "agro_zone": "Dry", "province": "Northern"},
    "Kilinochchi":   {"lat": 9.40, "lon": 80.40, "agro_zone": "Dry", "province": "Northern"},
    "Batticaloa":    {"lat": 7.75, "lon": 81.55, "agro_zone": "Dry", "province": "Eastern"},
    "Ampara":        {"lat": 7.25, "lon": 81.65, "agro_zone": "Dry", "province": "Eastern"},
    "Trincomalee":   {"lat": 8.40, "lon": 81.10, "agro_zone": "Dry", "province": "Eastern"},
    "Kurunegala":    {"lat": 7.65, "lon": 80.25, "agro_zone": "Intermediate", "province": "North Western"},
    "Puttalam":      {"lat": 7.95, "lon": 79.95, "agro_zone": "Dry", "province": "North Western"},
    "Anuradhapura":  {"lat": 8.30, "lon": 80.50, "agro_zone": "Dry", "province": "North Central"},
    "Polonnaruwa":   {"lat": 7.95, "lon": 81.05, "agro_zone": "Dry", "province": "North Central"},
    "Badulla":       {"lat": 7.15, "lon": 81.05, "agro_zone": "Intermediate", "province": "Uva"},
    "Monaragala":    {"lat": 6.80, "lon": 81.35, "agro_zone": "Dry", "province": "Uva"},
    "Ratnapura":     {"lat": 6.65, "lon": 80.50, "agro_zone": "Wet", "province": "Sabaragamuwa"},
    "Kegalle":       {"lat": 7.20, "lon": 80.35, "agro_zone": "Wet", "province": "Sabaragamuwa"},
}  # fmt: skip

DISTRICT_NAMES: list[str] = list(DISTRICTS)

# Spellings found in the DCS tables -> canonical district name. Keys are upper-case with spaces and quotes removed
# (see src.data.fetch_dcs.normalise_label), so "KILLINOCHCHI", "KILINOCHCHIYA" etc. all map to one district.
DISTRICT_ALIASES: dict[str, str] = {
    "MULLATIVU": "Mullaitivu",
    "MULLAITIVU": "Mullaitivu",
    "KILLINOCHCHI": "Kilinochchi",
    "KILINOCHCHI": "Kilinochchi",
    "KILINOCHCHIYA": "Kilinochchi",
    "MONERAGALA": "Monaragala",
    "MONARAGALA": "Monaragala",
    "NUWARAELIYA": "Nuwara Eliya",
}

# Rows in the DCS tables that are not districts. Udawalawe and Mahaweli System H are irrigation-scheme areas that
# DCS reported separately in older years; "Sri Lanka" is the national total. They are kept in the interim table
# for checking totals but are not part of the modelling dataset.
NON_DISTRICT_UNITS: dict[str, str] = {
    "UDAWALAWE": "Udawalawe",
    "MAHAWELIH": "Mahaweli H",
    "SRILANKA": "Sri Lanka",
    "HIGHLANDPADDY": "Highland paddy",
}

# --------------------------------------------------------------------------------------------------------------
# Seasons
# --------------------------------------------------------------------------------------------------------------
# season_year is the HARVEST year: Maha 2019/20 is planted around October 2019 and harvested in early 2020, so it
# gets season_year = 2020. Yala 2020 is planted and harvested within 2020.
#
# Weather window of each season, as (year offset from season_year, month). These are simplifying assumptions:
# real planting dates vary by district and year.
SEASON_WINDOWS: dict[str, list[tuple[int, int]]] = {
    "Maha": [(-1, 10), (-1, 11), (-1, 12), (0, 1), (0, 2), (0, 3)],  # October (previous year) to March
    "Yala": [(0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9)],  # April to September
}
SEASONS = list(SEASON_WINDOWS)
DRY_MONTH_THRESHOLD_MM = 50.0  # a month with less rain than this counts as a dry month (dry-spell proxy)

# --------------------------------------------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------------------------------------------
# Department of Census and Statistics (DCS), Sri Lanka: paddy statistics by district and season. Each link below
# downloads one Excel workbook (one row per district, one block of columns per season).
DCS_BASE_URL = "https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics/"
DCS_PAGE_URL = "https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics"
DCS_FILES: dict[tuple[str, str], str] = {
    # (variable, season): file name on the DCS site (the spelling "Yeild" is DCS's own)
    ("yield_kg_per_ha", "Maha"): "Average_Yeild-Maha_Season-1979-2025",
    ("yield_kg_per_ha", "Yala"): "Average_Yeild-Yala_Season-1979-2025",
    ("sown_extent_ha", "Maha"): "Sown_Extent-Maha_Seasons-1979-2025",
    ("sown_extent_ha", "Yala"): "Sown_Extent-Yala_Seasons-1979-2025",
    ("harvested_extent_ha", "Maha"): "Harvested_Extent-Maha_Seasons-1979-2025",
    ("harvested_extent_ha", "Yala"): "Harvested_Extent-Yala_Seasons-1979-2025",
    ("production_mt", "Maha"): "Production-Maha_Season-1979-2025",
    ("production_mt", "Yala"): "Production-Yala_Season-1979-2025",
}

# NASA POWER (Prediction Of Worldwide Energy Resources), monthly point data, agroclimatology community. Free, no key.
NASA_POWER_MONTHLY_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
NASA_POWER_COMMUNITY = "AG"
NASA_POWER_PARAMETERS = [
    "PRECTOTCORR",  # precipitation (bias-corrected)
    "T2M",  # mean air temperature at 2 m
    "T2M_MAX",  # maximum air temperature at 2 m
    "T2M_MIN",  # minimum air temperature at 2 m
    "RH2M",  # relative humidity at 2 m
    "ALLSKY_SFC_SW_DWN",  # solar radiation reaching the surface
    "WS2M",  # wind speed at 2 m
]
NASA_POWER_START_YEAR = 1981  # first year POWER meteorology is available
HTTP_USER_AGENT = "PaddyCast-LK student project (python-requests)"

# --------------------------------------------------------------------------------------------------------------
# Modelling columns
# --------------------------------------------------------------------------------------------------------------
TARGET = "yield_kg_per_ha"
ID_COLUMNS = ["district", "season", "season_year"]

# Known only AFTER the harvest, so using them to predict yield would be leakage (production = area x yield;
# production_reliable is a quality flag computed from production, harvested extent and yield).
# They are kept in the published CSV for transparency but must never appear in the feature lists below.
POST_HARVEST_COLUMNS = ["harvested_extent_ha", "production_mt", "production_reliable"]

CATEGORICAL_FEATURES = ["district", "season", "agro_zone"]
NUMERIC_FEATURES = [
    # trend
    "season_year",
    # planting-time information from DCS (known when the crop is sown)
    "log_sown_extent",
    "sown_change_ratio",
    "share_major_irrigation",
    "share_minor_irrigation",
    "scheme_areas_in_district",
    # yields of EARLIER seasons
    "prev_same_season_yield",
    "prev_season_yield",
    "rolling3_same_season_yield",
    # weather during the season (NASA POWER)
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
# Added inside the model pipeline (fitted on training years only, see src/models/features.py).
PIPELINE_FEATURES = ["rain_anomaly_pct"]

# First season_year used for modelling: the irrigation breakdown starts in 1983/84 and weather in 1981, so from
# 1984 every feature group exists. Earlier rows stay in the published dataset.
MODEL_START_YEAR = 1984

# Time-based split by season_year (no shuffling): about 70 / 15 / 15 percent of the modelling rows.
TRAIN_END_YEAR = 2013  # train:      1984-2013
VAL_END_YEAR = 2019  # validation: 2014-2019 (model selection and tuning checks); test: 2020 onwards
