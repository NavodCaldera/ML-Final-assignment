import pickle

import numpy as np
import pandas as pd

from src.models.preprocess import OTHER, CarPreprocessor, make_model, monotone_vector
from src.models.tune import cv_rmse


def test_monotone_vector_matches_features():
    feats = ["model", "age", "mileage_km", "engine_cc", "excise_estimate_lkr", "yom", "town"]
    vec = monotone_vector(feats)
    assert len(vec) == len(feats)
    assert dict(zip(feats, vec, strict=True)) == {
        "model": 0, "age": -1, "mileage_km": -1, "engine_cc": 0, "excise_estimate_lkr": 1, "yom": 1, "town": 0,
    }


def _synthetic(n=300, seed=42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "model": rng.choice(["Vitz", "Aqua", "Axio"], n),
        "town": rng.choice(["Colombo", "Kandy", "Galle", "Matara"], n),
        "age": rng.integers(1, 20, n).astype(float),
        "mileage_km": rng.uniform(1e4, 2.5e5, n),
        "engine_cc": rng.choice([1000.0, 1300.0, 1500.0], n),
        "excise_estimate_lkr": rng.uniform(1e6, 5e6, n),
    })
    y = 15 + 0.2 * np.log(X["excise_estimate_lkr"] / 1e6) - 0.04 * X["age"] + rng.normal(0, 0.1, n)
    return X, pd.Series(y)


def test_lightgbm_monotone_in_excise():
    X, y = _synthetic()
    params = {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 5}
    pipe = make_model("lightgbm", params, list(X.columns)).fit(X, y)
    row = X.iloc[[0]]
    grid = pd.concat([row] * 20, ignore_index=True)
    grid["excise_estimate_lkr"] = np.linspace(5e5, 6e6, 20)
    pred = pipe.predict(grid)
    assert np.all(np.diff(pred) >= -1e-12)
    mileage = pd.concat([row] * 20, ignore_index=True)
    mileage["mileage_km"] = np.linspace(0, 3e5, 20)
    assert np.all(np.diff(pipe.predict(mileage)) <= 1e-12)


def test_preprocessor_rare_towns_unseen_and_dtypes():
    X = pd.DataFrame({"town": ["Colombo"] * 3 + ["Kandy"], "model": ["Vitz", "Aqua", "Vitz", "Vitz"],
                      "age": [1, 2, 3, 4]})
    prep = CarPreprocessor(cat_features=["town", "model"], min_count=2).fit(X)
    new = pd.DataFrame({"town": ["Kandy", "Jaffna", "Colombo"], "model": ["Prius", "Vitz", None], "age": [5, None, 2]})
    out = prep.transform(new)
    assert list(out.columns) == ["town", "model", "age"]
    assert isinstance(out["town"].dtype, pd.CategoricalDtype)
    assert list(out["town"].cat.categories) == sorted(["Colombo", OTHER])
    assert list(out["town"].astype(object)) == [OTHER, OTHER, "Colombo"]  # rare and unseen towns -> other
    assert out["model"].isna().tolist() == [True, False, True]  # unseen model -> missing
    assert out["age"].dtype == float and np.isnan(out["age"].iloc[1])
    pickle.loads(pickle.dumps(prep))  # must survive joblib

    strings = CarPreprocessor(cat_features=["town", "model"], min_count=2, output="string").fit(X).transform(new)
    assert list(strings["model"]) == ["Prius", "Vitz", "missing"]


def test_catboost_pipeline_and_cv_rmse_run_with_all_nan_column():
    X, y = _synthetic(n=80)
    X["excise_estimate_lkr"] = np.nan
    groups = pd.Series(np.arange(len(X)) // 2)
    score = cv_rmse("catboost", {"iterations": 30, "depth": 3, "learning_rate": 0.2}, X, y, groups)
    assert np.isfinite(score) and score > 0
    score_lgb = cv_rmse("lightgbm", {"n_estimators": 30, "min_child_samples": 5}, X, y, groups)
    assert np.isfinite(score_lgb)
