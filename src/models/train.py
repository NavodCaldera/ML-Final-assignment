"""End-to-end training: compare every model, choose one on the validation years, refit it, test it once, save it.

Steps
    1. Time split: train 1984-2013, validation 2014-2019, test 2020 onwards (src.config).
    2. Candidates: 3 baselines, 4 tuned tree models (settings from src.models.tune), 2 voting ensembles (equal
       and CV-weighted) and 2 stacking ensembles (all 4 tree models, and the same without XGBoost).
    3. Every candidate: fit on train -> score on validation. The tuned tree model or ensemble with the lowest
       validation RMSE is chosen (the brief allows simple models only as baselines, so they are compared against,
       never deployed). The choice is made before any test score is looked at.
    4. Every candidate is then refitted on train + validation and scored on the test years once, so the final
       table shows honestly whether the chosen model really beats the baselines on unseen years.
    5. The chosen model (refitted on 1984-2019) is saved for the app with its feature list and metrics.

Run from the project root (after python -m src.models.tune):
    python -m src.models.train
"""

from __future__ import annotations

import json
import time

import joblib
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    ID_COLUMNS,
    MODEL_START_YEAR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PIPELINE_FEATURES,
    TARGET,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
)
from src.models.baselines import baseline_factories
from src.models.ensembles import TimeSeriesStackingRegressor, inverse_mse_weights, make_voting
from src.models.evaluate import (
    label,
    metrics_table,
    plot_district_error,
    plot_model_comparison,
    plot_pred_vs_actual,
    plot_residuals_by_year,
    regression_metrics,
    save_json,
    to_markdown,
)
from src.models.features import ALL_FEATURES, load_model_data, time_split, xy
from src.models.tune import TUNING_PATH, make_model

TREE_MODELS = ["random_forest", "xgboost", "lightgbm", "catboost"]
BASELINES = ["naive", "linear_regression", "decision_tree"]


def candidate_factories(tuning: dict) -> dict:
    """name -> function(X, y) returning (fitted model, settings). Every function builds a fresh model."""
    factories = dict(baseline_factories())

    for name in TREE_MODELS:
        params = tuning[name]["best_params"]
        factories[name] = lambda X, y, n=name, p=params: (make_model(n, p).fit(X, y), p)

    members = [(name, make_model(name, tuning[name]["best_params"])) for name in TREE_MODELS]
    weights = inverse_mse_weights({n: tuning[n]["best_cv_rmse"] for n in TREE_MODELS})

    def voting_equal(X, y):
        return make_voting(members).fit(X, y), {"weights": "equal"}

    def voting_weighted(X, y):
        w = dict(zip(TREE_MODELS, [round(v, 4) for v in weights], strict=True))
        return make_voting(members, weights=weights).fit(X, y), {"weights": w}

    def stacking_of(names: list[str]):
        def stacking(X, y):
            model = TimeSeriesStackingRegressor([m for m in members if m[0] in names]).fit(X, y)
            intercept, coef = model.combination()
            return model, {"meta_model": "RidgeCV", "intercept": round(intercept, 2),
                           "weights": {k: round(v, 4) for k, v in coef.items()},
                           "alpha": float(model.final_estimator_.alpha_)}  # fmt: skip

        return stacking

    factories.update({"voting_equal": voting_equal, "voting_weighted": voting_weighted,
                      "stacking": stacking_of(TREE_MODELS),
                      # XGBoost is the member most similar to LightGBM: does the stack need it? The validation
                      # years decide, like every other choice.
                      "stacking_without_xgboost": stacking_of([n for n in TREE_MODELS if n != "xgboost"])})  # fmt: skip
    return factories


def main() -> None:
    if not TUNING_PATH.exists():
        raise SystemExit("models/tuning_results.json not found: run python -m src.models.tune first")
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    data = load_model_data()
    splits = time_split(data)
    trval = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    X_tr, y_tr = xy(splits["train"])
    X_val, y_val = xy(splits["val"])
    X_trval, y_trval = xy(trval)
    X_te, y_te = xy(splits["test"])
    print({k: len(v) for k, v in splits.items()})

    factories = candidate_factories(tuning)
    results, settings, fitted_final = {}, {}, {}
    val_pred = splits["val"][ID_COLUMNS + [TARGET]].copy()
    test_pred = splits["test"][ID_COLUMNS + ["fertilizer_policy_shock", TARGET]].copy()

    # Step 3: validation scores (fit on train only).
    for name, factory in factories.items():
        start = time.time()
        model, params = factory(X_tr, y_tr)
        val_pred[name] = model.predict(X_val)
        results[name] = {"val": regression_metrics(y_val, val_pred[name])}
        settings[name] = {"val_fit": params}
        print(f"{name:18s} val RMSE {results[name]['val']['rmse']:7.1f}  ({time.time() - start:4.0f}s)")

    val_table = metrics_table(results, "val")
    chosen = str(next(name for name in val_table.index if name not in BASELINES))  # table is sorted by RMSE
    best_base = str(metrics_table({k: results[k] for k in BASELINES}, "val").index[0])
    margin = 100 * (1 - results[chosen]["val"]["rmse"] / results[best_base]["val"]["rmse"])
    print(f"\nChosen on validation RMSE: {chosen}; best baseline: {best_base}; margin {margin:+.1f}%")

    # Step 4: refit on train + validation, score the test years once.
    for name, factory in factories.items():
        model, params = factory(X_trval, y_trval)
        test_pred[name] = model.predict(X_te)
        results[name]["test"] = regression_metrics(y_te, test_pred[name])
        settings[name]["final_fit"] = params
        fitted_final[name] = model
    test_table = metrics_table(results, "test")

    # Extra honesty check: the test years include the 2021-22 fertilizer crisis, which no training year resembles.
    normal = test_pred["fertilizer_policy_shock"] == 0
    for name in results:
        results[name]["test_without_fertilizer_shock"] = regression_metrics(
            test_pred.loc[normal, TARGET], test_pred.loc[normal, name]
        )

    # Step 5: save the chosen model and everything the app and report need.
    final_model = fitted_final[chosen]
    joblib.dump(final_model, MODELS_DIR / "final_model.joblib", compress=3)
    save_json(
        {
            "target": TARGET,
            "categorical": CATEGORICAL_FEATURES,
            "numeric": NUMERIC_FEATURES,
            "added_in_pipeline": PIPELINE_FEATURES,
            "model_input_order": ALL_FEATURES,
        },
        MODELS_DIR / "feature_list.json",
    )
    save_json(
        {
            "chosen_model": chosen,
            "selection_rule": "lowest validation RMSE among the tuned tree models and ensembles (baselines are "
            "for comparison only); fit on train, predict validation; test used once afterwards",
            "best_baseline_on_validation": best_base,
            "split": {
                "model_start_year": MODEL_START_YEAR,
                "train": f"{MODEL_START_YEAR}-{TRAIN_END_YEAR}",
                "validation": f"{TRAIN_END_YEAR + 1}-{VAL_END_YEAR}",
                "test": f"{VAL_END_YEAR + 1}-{int(splits['test']['season_year'].max())}",
                "rows": {k: len(v) for k, v in splits.items()},
            },
            "models": results,
            "settings": settings,
        },
        MODELS_DIR / "metrics.json",
    )
    val_pred.to_csv(MODELS_DIR / "predictions_validation.csv", index=False)
    test_pred.to_csv(MODELS_DIR / "predictions_test.csv", index=False)

    report = ["# Model comparison", "",
              f"Chosen model (lowest validation RMSE among the tuned models and ensembles): **{chosen}**. "
              f"Best baseline on validation: **{best_base}**; the chosen model's validation RMSE is "
              f"{abs(margin):.1f}% {'lower' if margin >= 0 else 'higher'}.", "",
              "## Validation (fit on 1984-2013, predict 2014-2019)", "", to_markdown(val_table), "",
              "## Test (refit on 1984-2019, predict 2020 onwards, used once)", "", to_markdown(test_table), "",
              "## Test without the fertilizer-crisis seasons (Maha 2021/22, Yala 2022, Maha 2022/23)", "",
              to_markdown(metrics_table({k: {"x": v["test_without_fertilizer_shock"]} for k, v in results.items()},
                                        "x")), ""]  # fmt: skip
    (FIGURES_DIR.parent / "results.md").write_text("\n".join(report), encoding="utf-8")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Titles state what the numbers show, worked out from the results rather than written in advance.
    verdict = (f"beats the best baseline by {margin:.0f}%" if margin >= 0
               else "does not beat the best baseline")  # fmt: skip
    plot_model_comparison(val_table, chosen, f"Validation: {label(chosen)} {verdict}",
                          FIGURES_DIR / "model_comparison_validation.png", baselines=tuple(BASELINES))  # fmt: skip
    best_base_test = str(metrics_table({k: results[k] for k in BASELINES}, "test").index[0])
    diff = 100 * (results[chosen]["test"]["rmse"] / results[best_base_test]["test"]["rmse"] - 1)
    vs_best = ("level with the best baseline" if abs(diff) < 1
               else f"{abs(diff):.0f}% {'below' if diff < 0 else 'above'} the best baseline")  # fmt: skip
    gain = 100 * (1 - results[chosen]["test"]["rmse"] / results["naive"]["test"]["rmse"])
    plot_model_comparison(test_table, chosen, f"Test: {label(chosen)} is {vs_best}, {gain:.0f}% below naive",
                          FIGURES_DIR / "model_comparison_test.png", baselines=tuple(BASELINES))  # fmt: skip
    r2 = results[chosen]["test"]["r2"]
    plot_pred_vs_actual(test_pred, chosen, f"Test years: predicted vs actual yield (R² = {r2:.2f})",
                        FIGURES_DIR / "pred_vs_actual_test.png")  # fmt: skip
    resid = test_pred[TARGET] - test_pred[chosen]
    by_season = resid.groupby([test_pred["season"], test_pred["season_year"]]).median()
    worst_season, worst_year = by_season.abs().idxmax()
    worst = f"Maha {worst_year - 1}/{str(worst_year)[-2:]}" if worst_season == "Maha" else f"Yala {worst_year}"
    plot_residuals_by_year(test_pred, chosen, f"Test errors by season: the largest typical miss is {worst}",
                           FIGURES_DIR / "residuals_by_year_test.png")  # fmt: skip
    mae_district = resid.abs().groupby(test_pred["district"]).mean()
    plot_district_error(test_pred, chosen, f"Test error by district: largest in {mae_district.idxmax()}",
                        FIGURES_DIR / "district_error_test.png")  # fmt: skip

    print("\nValidation:\n", val_table.to_string())
    print("\nTest:\n", test_table.to_string())
    size_mb = (MODELS_DIR / "final_model.joblib").stat().st_size / 1e6
    print(f"\nSaved models/final_model.joblib ({size_mb:.1f} MB), metrics.json, feature_list.json, predictions")


if __name__ == "__main__":
    main()
