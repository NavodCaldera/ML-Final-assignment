"""Add the model features (tiers 1-3, PLAN section 6) and the target to cleaned listings.

Only row-by-row transformations happen here (nothing is learned from the data), so this can run before the split
without leaking test information. Anything learned (e.g. grouping rare towns) happens inside the model pipelines,
fitted on training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SCRAPE_YEAR
from src.features.generation import add_generation
from src.features.tax import REFERENCE_AGE_YEARS, excise_estimate
from src.features.text_flags import text_flags


def add_features(df: pd.DataFrame, tax_table: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age"] = SCRAPE_YEAR - df["yom"]
    df["generation"] = add_generation(df)
    df["km_per_year"] = df["mileage_km"] / df["age"].clip(lower=1)
    flags = pd.DataFrame([text_flags(t) for t in df["description_clean"].fillna("")], index=df.index)
    df = pd.concat([df, flags], axis=1)
    df["excise_estimate_lkr"] = [
        excise_estimate(fuel, REFERENCE_AGE_YEARS, cc, None, tax_table)
        for fuel, cc in zip(df["fuel_type"], df["engine_cc"], strict=True)
    ]
    df["excise_estimate_lkr"] = df["excise_estimate_lkr"].astype(float)  # None -> NaN, never 0
    df["log_price"] = np.log(df["price_lkr"])
    return df
