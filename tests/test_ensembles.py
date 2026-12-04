"""Tests for the time-aware stacking ensemble (src/models/ensembles.py)."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from src.models.ensembles import TimeSeriesStackingRegressor


class LatestYearSeen(BaseEstimator, RegressorMixin):
    """Probe model: always predicts the latest year it was trained on, so a test can see what each fit used."""

    def fit(self, X, y):
        self.latest_ = int(X["season_year"].max())
        return self

    def predict(self, X):
        return np.full(len(X), float(self.latest_))


def toy_data(n_years: int = 12, rows_per_year: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    years = np.repeat(np.arange(2000, 2000 + n_years), rows_per_year)
    X = pd.DataFrame({"season_year": years, "x": rng.normal(size=len(years))})
    y = pd.Series(3 * X["x"] + 0.2 * (years - 2000) + rng.normal(scale=0.1, size=len(years)))
    return X, y


def linear_member():
    return make_pipeline(FunctionTransformer(lambda X: X[["x", "season_year"]]), LinearRegression())


def test_out_of_fold_predictions_only_use_earlier_years():
    X, y = toy_data()
    model = TimeSeriesStackingRegressor([("probe", LatestYearSeen())], n_folds=4).fit(X, y)
    oof = model.oof_predictions_["probe"]
    predicted_years = X.loc[oof.index, "season_year"]
    assert set(predicted_years) == {2008, 2009, 2010, 2011}  # the last 4 years are the folds
    assert (oof == predicted_years - 1).all()  # each fold was trained on the years before it, and no later


def test_members_are_refitted_on_all_rows():
    X, y = toy_data()
    model = TimeSeriesStackingRegressor([("probe", LatestYearSeen())], n_folds=4).fit(X, y)
    assert model.estimators_[0].latest_ == 2011


def test_prediction_is_the_meta_models_weighted_sum():
    """SHAP for the ensemble relies on this: prediction = intercept + sum(weight_k * member_k prediction)."""
    X, y = toy_data()
    members = [("linear", linear_member()), ("probe", LatestYearSeen())]
    model = TimeSeriesStackingRegressor(members, n_folds=4).fit(X, y)
    intercept, weights = model.combination()
    fitted = dict(zip(model.member_names, model.estimators_, strict=True))
    manual = intercept + sum(weights[name] * est.predict(X) for name, est in fitted.items())
    assert np.allclose(model.predict(X), manual)
    assert weights["linear"] > 0.5  # the member that really explains y gets most of the weight


def test_catboost_member_can_be_cloned():
    """VotingRegressor and the stacking class clone their members; plain CatBoostRegressor fails that check."""
    from sklearn.base import clone

    from src.models.tune import make_model

    params = {"iterations": 20, "learning_rate": 0.1, "depth": 3, "l2_leaf_reg": 3.0, "random_strength": 0.0,
              "bagging_temperature": 0.0}  # fmt: skip
    model = make_model("catboost", params)
    copy = clone(model)
    assert copy is not model and copy[-1].get_params()["iterations"] == 20
