"""Tax what-if: scale the gazette excise rate for the car's band, recompute the excise feature, predict again.

The curve is a scenario estimate: the model learned how prices relate to the excise burden ACROSS cars in one
snapshot, which is not a proven causal effect of a tax change (DECISIONS D8). When the car's excise cannot be
computed from verified gazette rows (excise_estimate returns None), there is no curve: the app says the rate is not
verified instead of pretending the tax is 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.tax import REFERENCE_AGE_YEARS, excise_estimate
from src.models.intervals import predict_range

DEFAULT_FACTORS = np.linspace(0.7, 1.5, 9)  # -30 % to +50 % of the excise rate, in 10 % steps


def _value(row: pd.DataFrame, column: str) -> float | None:
    if column not in row.columns:
        return None
    value = row[column].iloc[0]
    return None if pd.isna(value) else float(value)


def what_if_curve(models: dict, row: pd.DataFrame, table: pd.DataFrame, factors=DEFAULT_FACTORS) -> pd.DataFrame | None:
    """One row per rate factor: factor, excise_estimate_lkr, q10, q50, q90 (LKR); None when excise is unknown.

    `row` is the one-car model input frame (raw feature columns). Only excise_estimate_lkr changes between scenarios;
    it is computed exactly as in the dataset (src/features/build_features.py): the car's fuel and engine size at the
    reference import age.
    """
    fuel = row["fuel_type"].iloc[0]
    engine_cc, motor_kw = _value(row, "engine_cc"), _value(row, "motor_kw")

    def excise(factor: float) -> float | None:
        return excise_estimate(fuel, REFERENCE_AGE_YEARS, engine_cc, motor_kw, table, rate_factor=factor)

    base = excise(1.0)
    if base is None or pd.isna(base):
        return None

    factors = [float(f) for f in factors]
    scenarios = pd.concat([row.iloc[[0]]] * len(factors), ignore_index=True)
    scenarios["excise_estimate_lkr"] = [float(excise(f)) for f in factors]
    ranges = predict_range(models, scenarios)
    out = pd.DataFrame({"factor": factors, "excise_estimate_lkr": scenarios["excise_estimate_lkr"]})
    return pd.concat([out, ranges.reset_index(drop=True)], axis=1)
