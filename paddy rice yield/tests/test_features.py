"""Tests for the leakage-sensitive parts of the modelling code (src/models/features.py, baselines, ensembles)."""

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import NaiveLastSeason
from src.models.ensembles import inverse_mse_weights
from src.models.features import ALL_FEATURES, CategoryEncoder, RainAnomaly, year_folds


def test_year_folds_only_train_on_earlier_years():
    years = np.array([2001, 2001, 2002, 2003, 2003, 2004, 2005, 2006])
    folds = year_folds(years, n_folds=3)
    assert [int(years[val][0]) for _, val in folds] == [2004, 2005, 2006]
    for train_idx, val_idx in folds:
        assert years[train_idx].max() < years[val_idx].min()  # never sees the future
        assert len(set(years[val_idx])) == 1  # one year per fold


def _frame(rain, district="A", season="Maha"):
    n = len(rain)
    data = {col: np.zeros(n) for col in ALL_FEATURES}
    data.update({"district": [district] * n, "season": [season] * n, "agro_zone": ["Dry"] * n,
                 "rain_total_mm": rain})  # fmt: skip
    return pd.DataFrame(data)


def test_rain_anomaly_uses_training_climatology_only():
    train = _frame([400.0, 600.0])  # district normal = 500 mm
    test = _frame([250.0])
    out = RainAnomaly().fit(train).transform(test)
    assert out.loc[0, "rain_anomaly_pct"] == pytest.approx(-50.0)  # 250 vs 500, not vs a mean that includes 250
    assert list(out.columns) == ALL_FEATURES


def test_rain_anomaly_falls_back_to_season_mean_for_unseen_district():
    train = _frame([500.0])
    test = _frame([750.0], district="B")
    out = RainAnomaly().fit(train).transform(test)
    assert out.loc[0, "rain_anomaly_pct"] == pytest.approx(50.0)


def test_category_codes_are_fixed():
    df = _frame([1.0, 1.0])
    df["district"] = ["Ampara", "Colombo"]
    a = CategoryEncoder("codes").fit(df).transform(df)
    b = CategoryEncoder("codes").fit(df.iloc[[1]]).transform(df.iloc[[1]])
    assert a.loc[1, "district"] == b.iloc[0]["district"]  # same code for one row as in a full table


def test_naive_baseline_and_fallbacks():
    X = pd.DataFrame({"district": ["A", "A", "A"], "season": ["Maha"] * 3,
                      "prev_same_season_yield": [3000.0, np.nan, np.nan],
                      "rolling3_same_season_yield": [np.nan, 3100.0, np.nan],
                      "prev_season_yield": [np.nan, np.nan, 2900.0]})  # fmt: skip
    model = NaiveLastSeason().fit(X, pd.Series([3000.0, 3200.0, 3400.0]))
    assert list(model.predict(X)) == [3000.0, 3100.0, 2900.0]


def test_inverse_mse_weights_favour_the_better_model():
    w = inverse_mse_weights({"a": 100.0, "b": 200.0})
    assert w[0] == pytest.approx(0.8) and w[1] == pytest.approx(0.2) and sum(w) == pytest.approx(1.0)
