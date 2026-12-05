import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import VotingRegressor

from src.explain.shap_analysis import shap_values_for
from src.models.preprocess import GroupStackingRegressor, make_model


def _data(n=120, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "model": rng.choice(["Vitz", "Aqua", "Axio"], n),
        "town": rng.choice(["Colombo", "Kandy"], n),
        "age": rng.integers(1, 15, n).astype(float),
        "mileage_km": rng.uniform(1e4, 2e5, n),
        "excise_estimate_lkr": np.nan,
    })
    y = pd.Series(16 - 0.05 * X["age"] - 1e-6 * X["mileage_km"] + rng.normal(0, 0.05, n))
    return X, y


LGB = {"n_estimators": 40, "min_child_samples": 5}
CAT = {"iterations": 40, "depth": 3}


@pytest.mark.parametrize("name,params", [("lightgbm", LGB), ("catboost", CAT)])
def test_shap_values_sum_to_prediction(name, params):
    X, y = _data()
    pipe = make_model(name, params, list(X.columns)).fit(X, y)
    phi, base = shap_values_for(pipe, X.head(10), return_base=True)
    assert list(phi.columns) == list(X.columns)
    assert list(phi.index) == list(X.head(10).index)
    assert np.allclose(base + phi.sum(axis=1).to_numpy(), pipe.predict(X.head(10)), atol=1e-5)


def test_shap_values_for_ensembles():
    X, y = _data()
    members = [("lightgbm", make_model("lightgbm", LGB, list(X.columns))),
               ("catboost", make_model("catboost", CAT, list(X.columns)))]
    for model in (VotingRegressor(members).fit(X, y), GroupStackingRegressor(members).fit(X, y)):
        phi, base = shap_values_for(model, X.head(5), return_base=True)
        assert np.allclose(base + phi.sum(axis=1).to_numpy(), model.predict(X.head(5)), atol=1e-5)
