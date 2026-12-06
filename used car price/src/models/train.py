"""Model choice on validation, one refit, one test score (PLAN section 8, Task 8).

Candidates (all read their settings from models/tuning_results.json):
    catboost   tuned CatBoost (native categoricals)
    lightgbm   tuned LightGBM with monotone constraints
    voting     equal-weight average of the two
    stacking   non-negative ridge on GroupKFold out-of-fold predictions of the two (GroupStackingRegressor)

Protocol (CLAUDE.md hard rule 4):
    1. fit every candidate on train, score on validation (log-RMSE);
    2. choose the lowest validation log-RMSE (never a baseline);
    3. refit the chosen one on train + validation;
    4. score the test set ONCE, and change nothing afterwards.

Outputs: models/final_model.joblib, models/metrics.json, models/feature_list.json, models/train_stats.json,
models/predictions_test.csv.

Run from the project folder (after tune):
    python -m src.models.train
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor

from src.config import MODELS_DIR
from src.models.evaluate import (
    features_for,
    load_data,
    load_split,
    price_metrics,
    read_json,
    save_json,
    segment_errors,
)
from src.models.preprocess import GroupStackingRegressor, make_model
from src.models.tune import TUNING_PATH

CANDIDATES = ("catboost", "lightgbm", "voting", "stacking")
PRICE_BANDS = [0, 5e6, 10e6, 20e6, np.inf]
PRICE_BAND_LABELS = ["< 5M", "5-10M", "10-20M", ">= 20M"]

# Used only when tuning_results.json lacks a model (e.g. tuning was skipped); recorded in metrics.json.
FALLBACK_PARAMS = {
    "catboost": {"iterations": 500, "learning_rate": 0.05, "depth": 6},
    "lightgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 10},
}


def tuned_params(name: str) -> dict:
    tuning = read_json(TUNING_PATH) or {}
    return dict(tuning.get(name, {}).get("best_params") or FALLBACK_PARAMS[name])


def build_candidate(name: str, features: list[str]):
    members = [(m, make_model(m, tuned_params(m), features)) for m in ("catboost", "lightgbm")]
    if name in ("catboost", "lightgbm"):
        return dict(members)[name]
    if name == "voting":
        return VotingRegressor(members)
    if name == "stacking":
        return GroupStackingRegressor(members)
    raise ValueError(name)


def fit_candidate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series):
    if isinstance(model, GroupStackingRegressor):
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)


def train_stats(df: pd.DataFrame) -> dict:
    """Ranges and choices the app needs (dropdowns, extrapolation warnings, default engine size)."""
    def uniq(col):  # noqa: E306
        return sorted(df[col].dropna().astype(str).unique().tolist()) if col in df else []

    make_models = {str(mk): sorted(g["model"].dropna().astype(str).unique().tolist())
                   for mk, g in df.groupby("make")}  # fmt: skip
    cc = df.dropna(subset=["engine_cc"]).groupby("model")["engine_cc"].median()
    mileage = df["mileage_km"].dropna()
    return {
        "yom_min": int(df["yom"].min()),
        "yom_max": int(df["yom"].max()),
        "mileage_p99": float(mileage.quantile(0.99)) if len(mileage) else float("nan"),
        "make_models": dict(sorted(make_models.items())),
        "towns": uniq("town"),
        "transmissions": uniq("transmission"),
        "conditions": uniq("condition"),
        "engine_cc_by_model": {str(k): float(v) for k, v in cc.items()},
        "n_train": int(len(df)),
    }


def main() -> dict:
    data = load_data()
    features = features_for()
    X_tr, y_tr, g_tr = load_split("train", data=data)
    X_val, y_val, _ = load_split("validation", data=data)

    validation = {}
    for name in CANDIDATES:
        model = fit_candidate(build_candidate(name, features), X_tr, y_tr, g_tr)
        validation[name] = price_metrics(y_val, model.predict(X_val))
        print(f"{name:10s} val RMSE(log) {validation[name]['rmse_log']:.4f}  MAPE {validation[name]['mape']:.3f}")
    chosen = min(CANDIDATES, key=lambda n: validation[n]["rmse_log"])
    print(f"chosen on validation: {chosen}")

    # Refit on train + validation, then the single test score.
    X_tv, y_tv, g_tv = load_split("train+validation", data=data)
    final = fit_candidate(build_candidate(chosen, features), X_tv, y_tv, g_tv)
    test_rows = data[data["split"] == "test"].reset_index(drop=True)
    X_te, y_te, _ = load_split("test", data=data)
    log_pred = final.predict(X_te)
    test = price_metrics(y_te, log_pred)
    # Reported next to the main score, never used for any choice: the same single test run, leaving out the test cars
    # whose price the train-learned outlier rule flags (D52). The main score keeps every test car.
    flagged = test_rows["price_outlier"].astype(bool).to_numpy() if "price_outlier" in test_rows else None
    test_unflagged = None
    if flagged is not None and flagged.any():
        test_unflagged = {**price_metrics(np.asarray(y_te)[~flagged], np.asarray(log_pred)[~flagged]),
                          "flagged_left_out": int(flagged.sum())}
    print(f"TEST ({chosen}, scored once): RMSE(log) {test['rmse_log']:.4f}  MAPE {test['mape']:.3f}")

    pred = test_rows[["listing_id", "make", "model", "fuel_type", "yom", "price_lkr", "log_price"]].copy()
    pred["log_pred"] = log_pred
    pred["pred_lkr"] = np.exp(log_pred)
    pred["ape"] = np.abs(pred["pred_lkr"] - pred["price_lkr"]) / pred["price_lkr"]
    pred["price_band"] = pd.cut(pred["price_lkr"], PRICE_BANDS, labels=PRICE_BAND_LABELS, right=False)
    segments = {"model": segment_errors(pred, "model"), "fuel_type": segment_errors(pred, "fuel_type"),
                "price_band": segment_errors(pred, "price_band")}  # fmt: skip

    tuning = read_json(TUNING_PATH) or {}
    metrics = {
        "validation": validation,
        "test": test,
        "chosen": chosen,
        "selection": "lowest validation RMSE of log price among " + ", ".join(CANDIDATES),
        "test_segments": segments,
        "test_without_flagged_prices": test_unflagged,
        "params_source": {m: ("tuning_results.json" if m in tuning else "FALLBACK_PARAMS")
                          for m in ("catboost", "lightgbm")},  # fmt: skip
    }
    if isinstance(final, GroupStackingRegressor):
        intercept, weights = final.combination()
        metrics["stacking_weights"] = {"intercept": intercept, **weights}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(final, MODELS_DIR / "final_model.joblib")
    save_json(metrics, MODELS_DIR / "metrics.json")  # a fresh file: interval results are added by intervals.py
    save_json(features, MODELS_DIR / "feature_list.json")
    save_json(train_stats(data[data["split"].isin(["train", "validation"])]), MODELS_DIR / "train_stats.json")
    pred.to_csv(MODELS_DIR / "predictions_test.csv", index=False)
    return metrics


if __name__ == "__main__":
    main()
