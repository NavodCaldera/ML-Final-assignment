import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from src.models.preprocess import GroupStackingRegressor
from src.models.train import train_stats


class _Column(BaseEstimator, RegressorMixin):
    """Predicts one input column scaled by `sign` (lets the test control member quality)."""

    def __init__(self, col: str = "a", sign: float = 1.0):
        self.col = col
        self.sign = sign

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.sign * X[self.col].to_numpy(dtype=float)


def test_stacking_weights_nonnegative():
    rng = np.random.default_rng(42)
    n = 200
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = X["a"] + 0.1 * rng.normal(size=n)
    # good member, an anti-correlated member and an unrelated one: plain least squares would give "anti" a weight
    # of about -1; the non-negative meta-model must not.
    members = [("good", _Column("a", 0.5)), ("anti", _Column("a", -1.0)), ("noise", _Column("b"))]
    stack = GroupStackingRegressor(members).fit(X, y, groups=np.arange(n) // 2)
    _, weights = stack.combination()
    assert all(w >= 0 for w in weights.values())
    assert weights["good"] > 1.5  # recovers y ~ 2 * good
    assert np.corrcoef(stack.predict(X), y)[0, 1] > 0.95


def test_stacking_with_real_pipeline_members():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=60)})
    y = 2 * X["a"]
    stack = GroupStackingRegressor([("lr", LinearRegression())]).fit(X, y)  # no groups -> KFold
    assert np.allclose(stack.predict(X), y, atol=0.1)


def test_train_stats_contract():
    df = pd.DataFrame({
        "make": ["Toyota", "Toyota", "Honda"], "model": ["Vitz", "Aqua", "Fit"], "yom": [2012, 2016, 2014],
        "mileage_km": [50_000.0, np.nan, 120_000.0], "town": ["Colombo", "Kandy", "Colombo"],
        "transmission": ["automatic"] * 3, "condition": ["registered"] * 3, "engine_cc": [1000.0, 1500.0, 1300.0],
    })
    s = train_stats(df)
    assert s["yom_min"] == 2012 and s["yom_max"] == 2016 and s["n_train"] == 3
    assert s["make_models"] == {"Honda": ["Fit"], "Toyota": ["Aqua", "Vitz"]}
    assert s["towns"] == ["Colombo", "Kandy"]
    assert s["engine_cc_by_model"]["Aqua"] == 1500.0
    assert isinstance(s["mileage_p99"], float)
    assert set(s) >= {"transmissions", "conditions"}
