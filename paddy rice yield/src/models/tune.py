"""Hyperparameter tuning with Optuna for the four tree models.

How it works:
    - Optuna's TPE sampler proposes a setting, learns which regions of the search space score well, and proposes
      more settings there (smarter than a grid when there are 6-8 hyperparameters). Seeded for reproducibility.
    - Each setting is scored by expanding-window cross-validation on the TRAINING years only: for each of the
      last 6 training years Y (2008-2013), fit on years < Y and predict Y. The score is the RMSE over all six
      validation years together. The validation (2014-2019) and test (2020+) years are never seen here.

Outputs: models/tuning_results.json (search spaces, best settings, CV scores) and, per model, an optimisation-
history plot and a hyperparameter-importance plot in reports/figures/.

Run from the project root:
    python -m src.models.tune                 # all models
    python -m src.models.tune --models lightgbm catboost --trials 30
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")  # draw to files only: no GUI windows (GUI backends also break when Optuna uses threads)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import optuna
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.config import CATEGORICAL_FEATURES, FIGURES_DIR, MODELS_DIR, RANDOM_STATE
from src.models.estimators import SklearnCatBoostRegressor
from src.models.features import load_model_data, make_tree_pipeline, time_split, xy, year_folds
from src.plot_style import apply_style

TUNING_PATH = MODELS_DIR / "tuning_results.json"

# Readable description of every search space (saved with the results for the report).
SEARCH_SPACES = {
    "lightgbm": {
        "n_estimators": "int 100-1200",
        "learning_rate": "log-uniform 0.01-0.2",
        "num_leaves": "int 4-64",
        "min_child_samples": "int 5-60",
        "subsample": "uniform 0.6-1.0 (bagging every iteration)",
        "colsample_bytree": "uniform 0.4-1.0",
        "reg_lambda": "log-uniform 1e-3-30",
    },
    "catboost": {
        "iterations": "int 200-1000",
        "learning_rate": "log-uniform 0.02-0.2",
        "depth": "int 3-7",
        "l2_leaf_reg": "log-uniform 1-30",
        "random_strength": "uniform 0-2",
        "bagging_temperature": "uniform 0-1",
    },
    "xgboost": {
        "n_estimators": "int 100-1000",
        "learning_rate": "log-uniform 0.01-0.2",
        "max_depth": "int 2-6",
        "min_child_weight": "log-uniform 1-30",
        "subsample": "uniform 0.6-1.0",
        "colsample_bytree": "uniform 0.4-1.0",
        "reg_lambda": "log-uniform 1e-3-30",
    },
    "random_forest": {
        "n_estimators": "int 150-500",
        "max_depth": "int 4-24",
        "min_samples_leaf": "int 1-20",
        "max_features": "uniform 0.2-1.0 (share of features tried at each split)",
    },
}
DEFAULT_TRIALS = {"lightgbm": 50, "catboost": 30, "xgboost": 40, "random_forest": 30}
PARALLEL_TRIALS = 4  # trials run 4 at a time (16-core machine); each model uses 4 threads


def suggest(name: str, trial: optuna.Trial) -> dict:
    """Draw one setting from the search space of `name` (must match SEARCH_SPACES)."""
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 0, 2),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 4, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        }
    raise ValueError(name)


def make_model(name: str, params: dict):
    """Full pipeline (features -> encoding -> model) for a tree model with the given hyperparameters."""
    if name == "lightgbm":
        est = LGBMRegressor(**params, subsample_freq=1, random_state=RANDOM_STATE, n_jobs=4, verbose=-1)
        return make_tree_pipeline(est, mode="category")
    if name == "catboost":
        # one_hot_max_size=30: with only 25 districts, CatBoost's native one-hot handling of categories is ~8x faster
        # here than its target statistics. boosting_type="Plain" is the standard (non-ordered) boosting scheme.
        # SklearnCatBoostRegressor = CatBoostRegressor that scikit-learn's clone() can copy (src/models/estimators.py)
        est = SklearnCatBoostRegressor(**params, loss_function="RMSE", cat_features=CATEGORICAL_FEATURES,
                                       one_hot_max_size=30, boosting_type="Plain", random_seed=RANDOM_STATE,
                                       verbose=0, allow_writing_files=False, thread_count=4)  # fmt: skip
        return make_tree_pipeline(est, mode="string")
    if name == "xgboost":
        est = XGBRegressor(**params, tree_method="hist", enable_categorical=True, max_cat_to_onehot=30,
                           random_state=RANDOM_STATE, n_jobs=4)  # fmt: skip
        return make_tree_pipeline(est, mode="category")
    if name == "random_forest":
        est = RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=4)
        return make_tree_pipeline(est, mode="codes")
    raise ValueError(name)


def cv_rmse(name: str, params: dict, X, y, folds) -> float:
    """Pooled RMSE over the expanding-window folds (every validation-year row counts once)."""
    sq_err, n = 0.0, 0
    for train_idx, val_idx in folds:
        model = make_model(name, params).fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[val_idx])
        sq_err += float(np.sum((y.iloc[val_idx].to_numpy() - pred) ** 2))
        n += len(val_idx)
    return float(np.sqrt(sq_err / n))


def tune(name: str, X, y, n_trials: int) -> tuple[dict, float, optuna.Study]:
    folds = year_folds(X["season_year"])
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=name)
    # Trials run in parallel threads (the libraries release Python's GIL while training). This makes the order of
    # trials, and so the exact search path, vary slightly between runs; the chosen settings are saved to JSON and
    # training always reads them from there, so training itself is reproducible.
    study.optimize(lambda trial: cv_rmse(name, suggest(name, trial), X, y, folds), n_trials=n_trials,
                   n_jobs=PARALLEL_TRIALS)  # fmt: skip
    return study.best_params, float(study.best_value), study


def save_plots(name: str, study: optuna.Study) -> None:
    """Optimisation history (does the search settle?) and hyperparameter importance (what mattered?)."""
    apply_style()
    from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

    ax = plot_optimization_history(study)
    ax.set_title(f"{name}: CV RMSE by trial")
    ax.figure.savefig(FIGURES_DIR / f"tuning_history_{name}.png")
    plt.close(ax.figure)
    ax = plot_param_importances(study)
    ax.set_title(f"{name}: which hyperparameters mattered")
    ax.figure.savefig(FIGURES_DIR / f"tuning_importance_{name}.png")
    plt.close(ax.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the tree models with Optuna.")
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES))
    parser.add_argument("--trials", type=int, default=None, help="override the number of trials per model")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = xy(time_split(load_model_data())["train"])
    results = json.loads(TUNING_PATH.read_text(encoding="utf-8")) if TUNING_PATH.exists() else {}
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        n_trials = args.trials or DEFAULT_TRIALS[name]
        start = time.time()
        best_params, best_rmse, study = tune(name, X, y, n_trials)
        results[name] = {
            "search_space": SEARCH_SPACES[name],
            "n_trials": n_trials,
            "cv": "expanding window, validation years 2008-2013, pooled RMSE",
            "best_params": best_params,
            "best_cv_rmse": round(best_rmse, 1),
            "seconds": round(time.time() - start, 1),
        }
        save_plots(name, study)
        print(f"{name:14s} best CV RMSE {best_rmse:7.1f} kg/ha in {time.time() - start:5.0f}s  {best_params}")
        TUNING_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")  # save after each model


if __name__ == "__main__":
    main()
