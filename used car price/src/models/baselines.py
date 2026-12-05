"""Baselines: the bar the tuned models must clear (PLAN section 8).

    median_lookup      median log price of training cars with the same (model, age), backing off to the model's median,
                       then the global median: the "rule of thumb" a buyer would use. Age = scrape year - year of
                       manufacture, so (model, age) is the same lookup as (model, yom) in one snapshot (D15).
    linear_regression  ordinary least squares on log price; one-hot categoricals, median-imputed and standardised
                       numbers. Columns that are entirely missing in training (e.g. excise before the tax table is
                       filled) are dropped by the imputer.
    decision_tree      one tree on the same encoding; max_depth / min_samples_leaf lightly tuned with GroupKFold(5)
                       on dup_group inside train.

All encoders are fitted inside the pipeline on training rows only (rare towns -> "other", D20).
Scored on validation only (fit on train); the test set is used once, in train.py, for the chosen model.

Run from the project folder:
    python -m src.models.baselines
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, RANDOM_STATE
from src.models.evaluate import load_data, load_split, price_metrics, save_json
from src.models.preprocess import CarPreprocessor, group_folds


class MedianLookupBaseline(BaseEstimator, RegressorMixin):
    """Median log price by (model, year column) -> model -> global median."""

    def __init__(self, model_col: str = "model", year_col: str = "age"):
        self.model_col = model_col
        self.year_col = year_col

    def fit(self, X: pd.DataFrame, y):
        frame = pd.DataFrame({"m": X[self.model_col].to_numpy(), "a": X[self.year_col].to_numpy(),
                              "y": np.asarray(y, dtype=float)})  # fmt: skip
        self.pair_ = frame.groupby(["m", "a"])["y"].median().to_dict()
        self.model_ = frame.groupby("m")["y"].median().to_dict()
        self.global_ = float(frame["y"].median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = []
        for m, a in zip(X[self.model_col], X[self.year_col], strict=True):
            out.append(self.pair_.get((m, a), self.model_.get(m, self.global_)))
        return np.asarray(out, dtype=float)


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _encoder(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]  # drops all-NaN columns
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), _categorical_columns),
        ("num", Pipeline(num_steps), _numeric_columns),
    ])


def make_linear_baseline() -> Pipeline:
    return Pipeline([("prep", CarPreprocessor(output="string")), ("encode", _encoder(scale=True)),
                     ("model", LinearRegression())])  # fmt: skip


def make_tree_baseline(max_depth: int | None = 6, min_samples_leaf: int = 5) -> Pipeline:
    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=RANDOM_STATE)
    return Pipeline([("prep", CarPreprocessor(output="string")), ("encode", _encoder(scale=False)), ("model", tree)])


TREE_GRID = {"model__max_depth": [2, 3, 4, 6, 8, 10, 14], "model__min_samples_leaf": [1, 3, 5, 10, 20]}


def tune_tree(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> tuple[Pipeline, dict]:
    search = GridSearchCV(make_tree_baseline(), TREE_GRID, cv=group_folds(len(y), groups),
                          scoring="neg_root_mean_squared_error")  # fmt: skip
    search.fit(X, y)
    return search.best_estimator_, {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def main() -> dict:
    data = load_data()
    X_tr, y_tr, g_tr = load_split("train", data=data)
    X_val, y_val, _ = load_split("validation", data=data)
    year = load_split("train", features=["model", "age"], data=data)[0]  # lookup keys
    year_val = load_split("validation", features=["model", "age"], data=data)[0]

    results, settings = {}, {}
    lookup = MedianLookupBaseline().fit(year, y_tr)
    results["median_lookup"] = price_metrics(y_val, lookup.predict(year_val))
    settings["median_lookup"] = {"keys": ["model", "age"]}
    results["linear_regression"] = price_metrics(y_val, make_linear_baseline().fit(X_tr, y_tr).predict(X_val))
    tree, settings["decision_tree"] = tune_tree(X_tr, y_tr, g_tr)
    results["decision_tree"] = price_metrics(y_val, tree.predict(X_val))

    for name, m in results.items():
        print(f"{name:18s} val RMSE(log) {m['rmse_log']:.4f}  MAPE {m['mape']:.3f}  MAE Rs. {m['mae_lkr']:,.0f}")
    out = {"validation": results, "settings": settings, "protocol": "fit on train, scored on validation"}
    save_json(out, MODELS_DIR / "metrics_baselines.json")
    return out


if __name__ == "__main__":
    main()
