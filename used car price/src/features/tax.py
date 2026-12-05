"""Excise estimate from the 2025 gazette schedule (data/reference/tax_table.csv), the project's tier 3 feature.

Meaning of the feature: the excise duty that a car with the same fuel type and engine size would pay if it were
imported now as a typical recent used import (REFERENCE_AGE_YEARS old). It measures how heavily the tax system
loads a car of this kind, which pushes up the price of every car of that kind already in the country. It is not the
tax this particular car paid when it was imported (DECISIONS D16).

Table rules (CLAUDE.md hard rule 1): every row comes from a gazette, with its number and page. A row that could not
be read with confidence has status "needs_check" and is never used.

Bands follow the gazette wording "exceeding X but not exceeding Y": band_min is exclusive, band_max is inclusive.
Age bands work the same way ("more than one year but not more than three years" -> age_min 1, age_max 3).
"""

from __future__ import annotations

import pandas as pd

from src.config import REFERENCE_DIR

TAX_TABLE_PATH = REFERENCE_DIR / "tax_table.csv"
TABLE_COLUMNS = [
    "fuel_type", "age_min", "age_max", "capacity_unit", "band_min", "band_max",
    "rate_lkr_per_unit", "gazette_no", "page", "status",
]
REFERENCE_AGE_YEARS = 2  # a typical recent used import: "more than one year but not more than three years"


def load_tax_table(path=TAX_TABLE_PATH) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")[TABLE_COLUMNS]


def excise_estimate(
    fuel_type: str,
    age_years: float,
    engine_cc: float | None,
    motor_kw: float | None,
    table: pd.DataFrame,
    rate_factor: float = 1.0,
) -> float | None:
    """Excise in LKR for one car, or None when it cannot be computed from verified gazette rows."""
    usable = table[(table["status"] == "verified") & table["rate_lkr_per_unit"].notna()]
    rows = usable[(usable["fuel_type"] == fuel_type) & (usable["age_min"] < age_years) & (age_years <= usable["age_max"])]
    # "not more than one year old" has age_min 0, and a car of age 0 belongs there too.
    if age_years == 0:
        rows = usable[(usable["fuel_type"] == fuel_type) & (usable["age_min"] == 0) & (usable["age_max"] >= 0)]

    amounts = []
    for row in rows.itertuples():
        capacity = engine_cc if row.capacity_unit == "cc" else motor_kw
        if capacity is None or pd.isna(capacity):
            continue
        if row.band_min < capacity <= row.band_max:
            amounts.append(row.rate_lkr_per_unit * capacity)
    if not amounts:
        return None
    # Where the gazette gives two rules for the same car, the higher resulting amount applies.
    return max(amounts) * rate_factor
