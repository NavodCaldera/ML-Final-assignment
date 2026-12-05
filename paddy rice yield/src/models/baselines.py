"""Baseline models: the bar the complex models must clear.

    naive              "this season = the same season last year" (prev_same_season_yield). Any model that cannot
                       beat this has learned nothing useful.
    linear_regression  ordinary least squares on one-hot categories + standardised numeric features.
    decision_tree      a single tree, max_depth / min_samples_leaf lightly tuned with the same expanding-window
                       year folds used for the main models.

Evaluation protocol (same for every model in the project):
    validation score = fit on train (1984-2013), predict validation (2014-2019)
    test score       = refit on train + validation (1984-2019), predict test (2020 onwards), once.

Run from the project root:
    python -m src.models.baselines
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, TARGET, TRAIN_END_YEAR, VAL_END_YEAR
from src.models.evaluate import metrics_table, regression_metrics, save_json, to_markdown
from src.models.features import load_model_data, make_linear_pipeline, make_tree_pipeline, time_split, xy, year_folds


class NaiveLastSeason(BaseEstimator, RegressorMixin):
    """Predicts last year's yield for the same district and season.

    When that is missing (e.g. after a war-year gap) it falls back, in order, to: the mean of the last three
    same-season yields, the previous season's yield, and finally the training mean for that district and season.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series):
        frame = X[["district", "season"]].assign(y=np.asarray(y))
        self.group_mean_ = frame.groupby(["district", "season"])["y"].mean()
        self.global_mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = X["prev_same_season_yield"].copy()
        pred = pred.fillna(X["rolling3_same_season_yield"]).fillna(X["prev_season_yield"])
        keys = pd.MultiIndex.from_arrays([X["district"], X["season"]])
        pred = pred.fillna(pd.Series(self.group_mean_.reindex(keys).to_numpy(), index=X.index))
        return pred.fillna(self.global_mean_).to_numpy(dtype=float)


def make_decision_tree(train_X: pd.DataFrame, train_y: pd.Series) -> tuple[object, dict]:
    """Single decision tree with depth and leaf size chosen by expanding-window year folds (no random K-fold)."""
    pipe = make_tree_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE), mode="codes")
    grid = {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12], "model__min_samples_leaf": [1, 5, 10, 20, 40]}
    search = GridSearchCV(pipe, grid, cv=year_folds(train_X["season_year"]), scoring="neg_root_mean_squared_error")
    search.fit(train_X, train_y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best


def baseline_factories() -> dict:
    """name -> function(train_X, train_y) returning a fitted model (and, for tuned ones, its chosen settings)."""

    def naive(X, y):
        return NaiveLastSeason().fit(X, y), {}

    def linear(X, y):
        return make_linear_pipeline(LinearRegression()).fit(X, y), {}

    return {"naive": naive, "linear_regression": linear, "decision_tree": make_decision_tree}


def evaluate_factory(factory, splits: dict[str, pd.DataFrame]) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Apply the protocol above. Returns (metrics, chosen settings, validation predictions, test predictions)."""
    X_tr, y_tr = xy(splits["train"])
    X_val, y_val = xy(splits["val"])
    model, params = factory(X_tr, y_tr)
    val_pred = model.predict(X_val)

    trval = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    X_trval, y_trval = xy(trval)
    X_te, y_te = xy(splits["test"])
    model_final, params_final = factory(X_trval, y_trval)
    test_pred = model_final.predict(X_te)
    metrics = {"val": regression_metrics(y_val, val_pred), "test": regression_metrics(y_te, test_pred)}
    return metrics, {"val_fit": params, "final_fit": params_final}, val_pred, test_pred


def main() -> None:
    data = load_model_data()
    splits = time_split(data)
    print({k: len(v) for k, v in splits.items()}, f"(train <= {TRAIN_END_YEAR} < val <= {VAL_END_YEAR} < test)")

    results, settings = {}, {}
    for name, factory in baseline_factories().items():
        results[name], settings[name], _, _ = evaluate_factory(factory, splits)
        print(f"{name:18s} val {results[name]['val']}  test {results[name]['test']}")

    save_json({"models": results, "settings": settings}, MODELS_DIR / "metrics_baselines.json")
    table = metrics_table(results, "val")
    FIGURES_DIR.parent.joinpath("baselines.md").write_text(
        "# Baseline results\n\nValidation (fit on 1984-2013, predict 2014-2019):\n\n"
        + to_markdown(table)
        + "\n\nTest (refit on 1984-2019, predict 2020 onwards):\n\n"
        + to_markdown(metrics_table(results, "test"))
        + "\n",
        encoding="utf-8",
    )
    print(f"\nTarget column: {TARGET}; results saved to models/metrics_baselines.json and reports/baselines.md")


if __name__ == "__main__":
    main()
