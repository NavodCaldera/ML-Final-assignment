"""Validate parsed listings: canonical model names, fuel fixes, and removal of impossible rows (PLAN section 7).

Every removed row is counted under a reason, and the counts go into reports/cleaning_summary.json. Values are never
silently capped. A single impossible value (engine cc typo, "1 km" placeholder mileage) is set to missing and
counted, because the rest of the row is still good. Missing values stay missing (the tree models handle NaN); they
are never filled with a guess.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MILEAGE_MAX, PRICE_MAX, PRICE_MIN, REFERENCE_DIR, SCRAPE_YEAR

SPECS_PATH = REFERENCE_DIR / "model_specs.csv"
OLDEST_YOM = 1980
CC_MIN, CC_MAX = 600, 4_000
PLACEHOLDER_KM = 1_000


def load_specs(path=SPECS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", dtype=str).fillna("")


def clean(df: pd.DataFrame, specs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (rows that pass every check, {reason: rows removed})."""
    df = df.copy()
    spec = specs.set_index("model_key")
    df["make"] = df["model_key"].map(spec["make"])
    df["model"] = df["model_key"].map(spec["model"])
    df["body_type"] = df["model_key"].map(spec["body_type"])
    override = df["model_key"].map(spec["fuel_override"]).fillna("")
    df["fuel_type"] = override.where(override != "", df["fuel_type"])

    # Checked in this order; a row is counted under the first rule it fails.
    rules = [
        ("brand_new", df["condition"] == "brand_new"),
        ("price_missing", df["price_lkr"].isna()),
        ("price_below_min", df["price_lkr"] < PRICE_MIN),
        ("price_above_max", df["price_lkr"] > PRICE_MAX),
        ("yom_invalid", df["yom"].isna() | (df["yom"] > SCRAPE_YEAR) | (df["yom"] < OLDEST_YOM)),
        ("mileage_impossible", df["mileage_km"] > MILEAGE_MAX),
        ("model_unknown", df["model"].isna()),
    ]
    reasons: dict[str, int] = {}

    # Single impossible values: blank the value (the models handle missing values), keep the row, count it.
    # Every model in the scope has a 600-4,000 cc engine (kei cars 658 cc, X-Trail up to 2.5 l); 9900 is a typo.
    blank_rules = [
        ("engine_cc_set_missing", "engine_cc", (df["engine_cc"] < CC_MIN) | (df["engine_cc"] > CC_MAX)),
        # "1 km" on a car older than 2 years is a placeholder, not a real reading.
        ("mileage_set_missing", "mileage_km", (df["mileage_km"] < PLACEHOLDER_KM) & (df["yom"] < SCRAPE_YEAR - 1)),
    ]
    for reason, column, bad in blank_rules:
        bad = bad.fillna(False)
        if bad.any():
            reasons[reason] = int(bad.sum())
            df.loc[bad, column] = np.nan

    keep = pd.Series(True, index=df.index)
    for reason, failed in rules:
        hit = failed.fillna(False) & keep
        if hit.any():
            reasons[reason] = int(hit.sum())
        keep &= ~hit
    return df[keep].reset_index(drop=True), reasons
