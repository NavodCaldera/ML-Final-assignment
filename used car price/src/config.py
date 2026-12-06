"""Paths, scraping settings, data bounds and feature lists shared by every script (see docs/DECISIONS.md)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "riyasewana"  # cached HTML, never committed (site terms; see D10)
INTERIM_DIR = DATA_DIR / "interim"  # parsed rows incl. descriptions, never committed
PROCESSED_DIR = DATA_DIR / "processed"  # facts-only dataset that gets published
REFERENCE_DIR = DATA_DIR / "reference"  # hand-built tables with sources (tax, model specs)
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
SCRAPE_YEAR = 2026

# --- Scraping (CLAUDE.md hard rule 2) ---
BASE_URL = "https://riyasewana.com"
USER_AGENT = "CM3720-student-project/0.1 (university coursework)"
DELAY_S = 3.0  # minimum pause between two real requests
DETAIL_CAP = 200  # newest listings fetched per model (D13)

# (site category, make slug, model slug). SUV models only appear under the "suvs" category (D11, D12).
MODELS: list[tuple[str, str, str]] = [
    ("cars", "toyota", "vitz"),
    ("cars", "toyota", "aqua"),
    ("cars", "toyota", "axio"),
    ("cars", "toyota", "premio"),
    ("cars", "toyota", "allion"),
    ("cars", "toyota", "prius"),
    ("cars", "toyota", "corolla"),
    ("cars", "toyota", "yaris"),
    ("cars", "honda", "fit"),
    ("cars", "honda", "grace"),
    ("cars", "honda", "civic"),
    ("cars", "suzuki", "wagon-r"),
    ("cars", "suzuki", "alto"),
    ("cars", "suzuki", "swift"),
    ("suvs", "honda", "vezel"),
    ("suvs", "toyota", "raize"),
    ("suvs", "toyota", "c-hr"),
    ("suvs", "nissan", "x-trail"),
    # D35: models with 100+ used listings on ikman, added at the user's request
    ("cars", "nissan", "sunny"),
    ("cars", "nissan", "dayz"),
    ("cars", "toyota", "roomy"),
    ("cars", "daihatsu", "mira"),
    ("suvs", "toyota", "taisor"),
    ("suvs", "toyota", "prado"),
    ("suvs", "land-rover", "defender"),
    ("cars", "mitsubishi", "lancer"),  # D39
]

# D54: still scraped, but left out of the dataset and the models: too few listings (88-161 each, about 20 per
# test split) for a reliable price or a per-model check.
EXCLUDED_MODELS = ["Mira", "Yaris", "Roomy", "Sunny", "Dayz"]

# D58: project scope = cars made in MIN_YOM or later. Older cars (mostly 1980s-90s Corollas and Lancers) are priced
# mainly on condition, which ads do not show, and are not what most buyers are choosing between.
MIN_YOM = 2000

# --- Cleaning bounds (PLAN section 7) ---
PRICE_MIN = 500_000
PRICE_MAX = 150_000_000
MILEAGE_MAX = 500_000

# --- Features (PLAN section 6; the tiers drive the ablation study) ---
TIER1 = [
    # town is not a model input (D62): 201 towns, most with a handful of cars; dropping it lowered LightGBM's grouped-CV
    # error significantly and left CatBoost unchanged. The column stays in the published dataset.
    "make", "model", "generation", "body_type", "fuel_type", "transmission", "condition",
    "age", "mileage_km", "km_per_year", "engine_cc",
]
TIER2 = [
    "one_owner", "owners_n", "agent_maintained", "accident_free_claim", "leased", "modified", "good_condition_claim",
]
TIER3 = ["excise_estimate_lkr"]

CAT_FEATURES = ["make", "model", "generation", "body_type", "fuel_type", "transmission", "condition"]
NUM_FEATURES = ["age", "mileage_km", "km_per_year", "engine_cc", *TIER2, *TIER3]

TARGET = "log_price"
