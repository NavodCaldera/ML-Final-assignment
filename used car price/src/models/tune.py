"""Hyperparameter tuning with Optuna for CatBoost and the monotonic LightGBM (PLAN section 8, Task 7).

How it works:
    - Optuna's TPE sampler (seeded) proposes a setting, learns which regions score well and proposes more there.
    - Each setting is scored by GroupKFold(5) cross-validation on dup_group, on the TRAINING rows only: the RMSE of
      log price pooled over all out-of-fold rows. Validation and test rows are never seen here.
    - LightGBM keeps its monotone constraints in every trial (+1 excise / yom, -1 mileage / age; D7).

Outputs: models/tuning_results.json (search spaces, best settings, CV RMSE, trials, time) and
reports/figures/tuning_{history,importance}_{model}.png. Training always reads the saved settings.

Run from the project folder:
    python -m src.models.tune                                     # 40 CatBoost + 60 LightGBM trials
    python -m src.models.tune --trials-catboost 3 --trials-lightgbm 3
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE
from src.models.evaluate import load_split, read_json, save_json
from src.models.preprocess import group_folds, make_model

TUNING_PATH = MODELS_DIR / "tuning_results.json"
DEFAULT_TRIALS = {"catboost": 40, "lightgbm": 60}
PARALLEL_TRIALS = 4  # trials run 4 at a time; each model uses 4 threads

SEARCH_SPACES = {
    "lightgbm": {
        "n_estimators": "int 100-1500",
        "learning_rate": "log-uniform 0.01-0.2",
        "num_leaves": "int 4-64",
        "min_child_samples": "int 5-50",
        "subsample": "uniform 0.6-1.0 (bagging every iteration)",
        "colsample_bytree": "uniform 0.4-1.0",
        "reg_lambda": "log-uniform 1e-3-30",
        "min_data_per_group": "int 5-100 (rows per category in a categorical split)",
        "cat_smooth": "log-uniform 1-50",
    },
    "catboost": {
        "iterations": "int 200-1000",
        "learning_rate": "log-uniform 0.02-0.2",
        "depth": "int 3-8",
        "l2_leaf_reg": "log-uniform 1-30",
        "random_strength": "uniform 0-2",
        "bagging_temperature": "uniform 0-1",
    },
}


def suggest(name: str, trial) -> dict:
    """Draw one setting from SEARCH_SPACES[name]."""
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "min_data_per_group": trial.suggest_int("min_data_per_group", 5, 100),
            "cat_smooth": trial.suggest_float("cat_smooth", 1, 50, log=True),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 0, 2),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        }
    raise ValueError(name)


def cv_predictions(name: str, params: dict, X: pd.DataFrame, y: pd.Series, groups, n_splits: int = 5,
                   model_name: str | None = None) -> np.ndarray:  # fmt: skip
    """Out-of-fold log-price predictions from GroupKFold on `groups` (KFold if groups is None)."""
    y = pd.Series(np.asarray(y, dtype=float))
    oof = np.zeros(len(y))
    for train_idx, val_idx in group_folds(len(y), groups, n_splits):
        model = make_model(model_name or name, params, list(X.columns)).fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])
    return oof


def cv_rmse(name: str, params: dict, X: pd.DataFrame, y: pd.Series, groups) -> float:
    """Pooled RMSE of log price over the GroupKFold(5) out-of-fold rows."""
    oof = cv_predictions(name, params, X, y, groups)
    return float(np.sqrt(np.mean((np.asarray(y, dtype=float) - oof) ** 2)))


def tune(name: str, X: pd.DataFrame, y: pd.Series, groups, n_trials: int):
    import optuna

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=name)
    # Parallel threads make the trial order (and so the search path) vary slightly between runs; the chosen settings
    # are saved to JSON and training reads them from there, so training itself is reproducible.
    study.optimize(lambda trial: cv_rmse(name, suggest(name, trial), X, y, groups), n_trials=n_trials,
                   n_jobs=PARALLEL_TRIALS)  # fmt: skip
    return study.best_params, float(study.best_value), study


def save_plots(name: str, study) -> None:
    """Optimisation history (does the search settle?) and hyperparameter importance (what mattered?)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ax = plot_optimization_history(study)
    ax.set_title(f"{name}: CV RMSE (log price) by trial")
    ax.figure.savefig(FIGURES_DIR / f"tuning_history_{name}.png", bbox_inches="tight", dpi=120)
    plt.close(ax.figure)
    try:  # importance needs at least two completed trials with different values
        ax = plot_param_importances(study)
        ax.set_title(f"{name}: which hyperparameters mattered")
        ax.figure.savefig(FIGURES_DIR / f"tuning_importance_{name}.png", bbox_inches="tight", dpi=120)
        plt.close(ax.figure)
    except (RuntimeError, ValueError, ZeroDivisionError) as err:
        print(f"  (no importance plot for {name}: {err})")
    plt.close("all")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Tune CatBoost and the monotonic LightGBM with Optuna.")
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES), choices=list(SEARCH_SPACES))
    parser.add_argument("--trials-catboost", type=int, default=DEFAULT_TRIALS["catboost"])
    parser.add_argument("--trials-lightgbm", type=int, default=DEFAULT_TRIALS["lightgbm"])
    args = parser.parse_args(argv)
    trials = {"catboost": args.trials_catboost, "lightgbm": args.trials_lightgbm}

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y, groups = load_split("train")
    results = read_json(TUNING_PATH) or {}
    for name in args.models:
        start = time.time()
        best_params, best_rmse, study = tune(name, X, y, groups, trials[name])
        results[name] = {
            "search_space": SEARCH_SPACES[name],
            "n_trials": trials[name],
            "cv": "GroupKFold(5) on dup_group, train rows only, pooled RMSE of log price",
            "n_train_rows": int(len(y)),
            "best_params": best_params,
            "best_cv_rmse": best_rmse,
            "seconds": round(time.time() - start, 1),
        }
        save_plots(name, study)
        print(f"{name:10s} best CV RMSE(log) {best_rmse:.4f} in {time.time() - start:5.0f}s  {best_params}")
        save_json(results, TUNING_PATH)  # save after each model
    return results


if __name__ == "__main__":
    main()
