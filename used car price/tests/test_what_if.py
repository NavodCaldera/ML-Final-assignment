"""Tests for the tax what-if (src/app_logic/what_if.py).

The tax table here is SYNTHETIC (made-up rate, not from a gazette) and the models are tiny monotonic LightGBM models
fitted on synthetic rows, so the test checks the mechanics only. LightGBM refuses monotone_constraints together with
objective="quantile", so the fixture uses the L2 objective (still monotone in excise) and gets its spread from
cqr_offset; what_if_curve only relies on the artifact contract (pipelines with .predict), not on the objective.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.app_logic.what_if import what_if_curve
from src.features.tax import REFERENCE_AGE_YEARS, TABLE_COLUMNS

NUMERIC = ["engine_cc", "excise_estimate_lkr"]
FAKE_RATE = 2_000.0  # made up for the test


def fake_tax_table(status: str = "verified") -> pd.DataFrame:
    row = ["petrol", 1, 3, "cc", 0, 5_000, FAKE_RATE if status == "verified" else np.nan, "TEST", 0, status]
    return pd.DataFrame([row], columns=TABLE_COLUMNS)


def monotone_pipe(shift: float, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    prep = ColumnTransformer([("num", "passthrough", NUMERIC)], verbose_feature_names_out=False)
    prep.set_output(transform="pandas")
    model = lgb.LGBMRegressor(
        n_estimators=60,
        min_child_samples=5,
        monotone_constraints=[0, 1],
        random_state=42,
        verbose=-1,
    )
    return Pipeline([("prep", prep), ("model", model)]).fit(X, y + shift)


@pytest.fixture(scope="module")
def models():
    rng = np.random.default_rng(42)
    n = 300
    cc = rng.uniform(1_000, 2_000, n)
    excise = FAKE_RATE * cc * rng.uniform(0.5, 2.0, n)
    X = pd.DataFrame({"fuel_type": "petrol", "engine_cc": cc, "excise_estimate_lkr": excise})
    y = 14.5 + 1e-7 * excise + rng.normal(0, 0.05, n)
    return {name: monotone_pipe(shift, X, y) for name, shift in [("q10", -0.1), ("q50", 0.0), ("q90", 0.1)]} | {
        "cqr_offset": 0.02
    }


def car_row(excise: float) -> pd.DataFrame:
    return pd.DataFrame({"fuel_type": ["petrol"], "engine_cc": [1_500.0], "excise_estimate_lkr": [excise]})


def test_what_if_disabled_without_excise(models):
    """Excise unknown (empty / needs_check table) -> no curve, never a curve built on 0."""
    assert what_if_curve(models, car_row(np.nan), fake_tax_table("needs_check")) is None
    assert what_if_curve(models, car_row(np.nan), fake_tax_table().iloc[0:0]) is None


def test_what_if_q50_monotone(models):
    table = fake_tax_table()
    curve = what_if_curve(models, car_row(FAKE_RATE * 1_500), table)
    assert list(curve.columns) == ["factor", "excise_estimate_lkr", "q10", "q50", "q90"]
    assert len(curve) == 9 and curve["factor"].iloc[0] == pytest.approx(0.7) and curve["factor"].iloc[-1] == 1.5
    assert curve["excise_estimate_lkr"].tolist() == pytest.approx([FAKE_RATE * 1_500 * f for f in curve["factor"]])
    assert (np.diff(curve["q50"]) >= 0).all()
    assert curve["q50"].iloc[-1] > curve["q50"].iloc[0]  # the fixture learned a real tax effect
    assert (curve["q10"] <= curve["q50"]).all() and (curve["q50"] <= curve["q90"]).all()


def test_what_if_recomputes_excise_from_table(models):
    """The base excise comes from the table at the reference age, not from whatever value the row carries."""
    curve = what_if_curve(models, car_row(123.0), fake_tax_table(), factors=[1.0])
    assert curve["excise_estimate_lkr"].iloc[0] == pytest.approx(FAKE_RATE * 1_500)
    assert REFERENCE_AGE_YEARS == 2  # the fake band (1, 3] covers the reference age
