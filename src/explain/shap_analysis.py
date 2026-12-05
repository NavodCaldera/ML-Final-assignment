"""SHAP explanations of the final model: global (which features matter overall) and local (one prediction).

Exact SHAP for an ensemble, using the LINEARITY axiom (course Unit 11):
    each member k is a tree model, so TreeSHAP gives its exact values phi_k(x) with  sum(phi_k) + base_k = f_k(x).
    The stacking model is  f(x) = b + sum_k w_k f_k(x)  (RidgeCV meta-model), and voting is  sum_k w_k f_k(x).
    SHAP values are linear in the model, so the ensemble's values are  phi(x) = sum_k w_k phi_k(x)  with base value
    b + sum_k w_k base_k. Efficiency still holds: base + sum(phi) = f(x) exactly. This is checked in code.

Member SHAP values come from each library's own TreeSHAP (LightGBM pred_contrib, XGBoost pred_contribs, CatBoost
ShapValues) and from shap.TreeExplainer for the random forest.

Run from the project root (after python -m src.models.train):
    python -m src.explain.shap_analysis
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files only: no GUI windows (GUI backends also break when Optuna uses threads)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_FEATURES, FIGURES_DIR, MODELS_DIR
from src.models.ensembles import TimeSeriesStackingRegressor
from src.models.features import ALL_FEATURES, load_model_data, time_split, xy
from src.plot_style import apply_style

# Readable names for plots and the app.
FEATURE_LABELS = {
    "district": "District",
    "season": "Season",
    "agro_zone": "Agro-climatic zone",
    "season_year": "Year (trend)",
    "log_sown_extent": "Sown extent (log)",
    "sown_change_ratio": "Sown extent vs last year",
    "share_major_irrigation": "Share under major irrigation",
    "share_minor_irrigation": "Share under minor irrigation",
    "scheme_areas_in_district": "Mahaweli/Udawalawe areas included",
    "prev_same_season_yield": "Yield, same season last year",
    "prev_season_yield": "Yield, previous season",
    "rolling3_same_season_yield": "Yield, 3-season average",
    "rain_total_mm": "Season rainfall",
    "rain_early_mm": "Rainfall, months 1-2",
    "rain_mid_mm": "Rainfall, months 3-4",
    "rain_late_mm": "Rainfall, months 5-6",
    "dry_months": "Dry months (<50 mm)",
    "t2m_mean_c": "Mean temperature",
    "t2m_max_mean_c": "Hottest hour of month (season avg)",
    "t2m_min_mean_c": "Coldest hour of month (season avg)",
    "rh2m_mean_pct": "Relative humidity",
    "solar_mean_mj_m2_day": "Solar radiation",
    "ws2m_mean_m_s": "Wind speed",
    "rain_anomaly_pct": "Rainfall vs district normal (%)",
}

# Feature groups for a plain-language summary of what drives the model.
FEATURE_GROUPS = {
    "Past yields": ["prev_same_season_yield", "prev_season_yield", "rolling3_same_season_yield"],
    "Year (trend)": ["season_year"],
    "Irrigation and planting": [
        "share_major_irrigation",
        "share_minor_irrigation",
        "log_sown_extent",
        "sown_change_ratio",
    ],
    "Place and season": ["district", "season", "agro_zone"],
    "Reporting change (scheme areas)": ["scheme_areas_in_district"],
    "Weather": [
        "rain_total_mm",
        "rain_early_mm",
        "rain_mid_mm",
        "rain_late_mm",
        "dry_months",
        "t2m_mean_c",
        "t2m_max_mean_c",
        "t2m_min_mean_c",
        "rh2m_mean_pct",
        "solar_mean_mj_m2_day",
        "ws2m_mean_m_s",
        "rain_anomaly_pct",
    ],
}


# ----------------------------------------------------------------------------------------------------------------
# SHAP values
# ----------------------------------------------------------------------------------------------------------------
def tree_member_shap(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Exact TreeSHAP values (n x features) and base values (n,) for one fitted tree pipeline."""
    Xt = pipeline[:-1].transform(X)  # same preprocessing the model saw (features + category encoding)
    model = pipeline[-1]
    if isinstance(model, LGBMRegressor):
        contrib = model.predict(Xt, pred_contrib=True)
    elif isinstance(model, xgb.XGBRegressor):
        contrib = model.get_booster().predict(xgb.DMatrix(Xt, enable_categorical=True), pred_contribs=True)
    elif isinstance(model, CatBoostRegressor):
        contrib = model.get_feature_importance(Pool(Xt, cat_features=CATEGORICAL_FEATURES), type="ShapValues")
    elif isinstance(model, RandomForestRegressor):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xt.to_numpy(dtype=float), check_additivity=False)
        return values, np.full(len(Xt), float(np.ravel(explainer.expected_value)[0]))
    else:
        raise TypeError(f"no TreeSHAP route for {type(model).__name__}")
    contrib = np.asarray(contrib, dtype=float)
    return contrib[:, :-1], contrib[:, -1]


def model_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values and base values for the final model (single tree pipeline, voting or stacking)."""
    if isinstance(model, Pipeline):
        return tree_member_shap(model, X)
    if isinstance(model, TimeSeriesStackingRegressor):
        intercept, weights = model.combination()
        members = list(zip(model.member_names, model.estimators_, strict=True))
    elif isinstance(model, VotingRegressor):
        names = [name for name, _ in model.estimators]
        raw = model.weights if model.weights is not None else [1.0] * len(names)
        weights = {n: w / sum(raw) for n, w in zip(names, raw, strict=True)}
        intercept, members = 0.0, list(zip(names, model.estimators_, strict=True))
    else:
        raise TypeError(f"cannot explain {type(model).__name__}")
    phi = np.zeros((len(X), len(ALL_FEATURES)))
    base = np.full(len(X), intercept)
    for name, member in members:
        member_phi, member_base = tree_member_shap(member, X)
        phi += weights[name] * member_phi
        base += weights[name] * member_base
    return phi, base


def explanation(model, X: pd.DataFrame, check: bool = True) -> shap.Explanation:
    """shap.Explanation for the final model. `data` holds the readable feature values (district names etc.).

    With check=True the efficiency axiom is verified: base value + sum of SHAP values = model prediction.
    """
    phi, base = model_shap(model, X)
    if check:
        pred = model.predict(X)
        gap = np.max(np.abs(base + phi.sum(axis=1) - pred))
        if gap > 0.5:  # kg/ha; floating-point rounding only
            raise AssertionError(f"SHAP values do not add up to the prediction (max gap {gap:.3f} kg/ha)")
    readable = first_pipeline(model)[0].transform(X)  # RainAnomaly output: raw values incl. rain_anomaly_pct
    return shap.Explanation(
        values=phi,
        base_values=base,
        data=readable[ALL_FEATURES].to_numpy(dtype=object),
        feature_names=[FEATURE_LABELS.get(f, f) for f in ALL_FEATURES],
    )


def first_pipeline(model) -> Pipeline:
    """Any member pipeline (all members share the same RainAnomaly feature step)."""
    if isinstance(model, Pipeline):
        return model
    return model.estimators_[0]


def numeric_view(exp: shap.Explanation) -> shap.Explanation:
    """Copy whose data is numeric (categorical features -> NaN, drawn grey) for the beeswarm colour scale."""
    data = pd.DataFrame(exp.data, columns=ALL_FEATURES)
    for col in CATEGORICAL_FEATURES:
        data[col] = np.nan
    return shap.Explanation(values=exp.values, base_values=exp.base_values,
                            data=data.to_numpy(dtype=float), feature_names=exp.feature_names)  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------
# Plots and notes
# ----------------------------------------------------------------------------------------------------------------
def save_current(path, title: str) -> None:
    fig = plt.gcf()
    fig.axes[0].set_title(title, loc="left", fontweight="bold")
    fig.savefig(path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def pick_cases(test: pd.DataFrame, exp: shap.Explanation, pred: np.ndarray) -> dict[str, int]:
    """Three test rows worth explaining: the driest season, the best yield, and the biggest under-prediction."""
    anomaly = pd.Series(pd.DataFrame(exp.data, columns=ALL_FEATURES)["rain_anomaly_pct"].astype(float).to_numpy())
    resid = test["yield_kg_per_ha"].to_numpy() - pred
    return {
        "driest season": int(anomaly.idxmin()),
        "highest yield": int(np.argmax(test["yield_kg_per_ha"].to_numpy())),
        "largest miss": int(np.argmax(np.abs(resid))),
    }


def describe_case(label: str, row: pd.Series, exp_row, pred: float) -> str:
    order = np.argsort(-np.abs(exp_row.values))[:3]
    drivers = ", ".join(f"{exp_row.feature_names[i]} ({exp_row.values[i]:+.0f} kg/ha)" for i in order)
    return (f"- **{label}**: {row['district']} {row['season']} {row['season_label']}: actual "
            f"{row['yield_kg_per_ha']:.0f}, predicted {pred:.0f} kg/ha (base value {exp_row.base_values:.0f}). "
            f"Largest contributions: {drivers}.")  # fmt: skip


def main() -> None:
    apply_style()
    meta = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    test = time_split(load_model_data())["test"]
    X_te, _ = xy(test)
    exp = explanation(model, X_te)
    pred = model.predict(X_te)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Global: mean |SHAP| bar and beeswarm. The title names the two strongest features found in the data.
    mean_abs = pd.Series(np.abs(exp.values).mean(axis=0), index=exp.feature_names).sort_values(ascending=False)
    shap.plots.bar(exp, max_display=15, show=False)
    save_current(FIGURES_DIR / "shap_bar.png",
                 f"{mean_abs.index[0]} and {mean_abs.index[1].lower()} move the predictions most")  # fmt: skip
    shap.plots.beeswarm(numeric_view(exp), max_display=15, show=False)
    save_current(FIGURES_DIR / "shap_beeswarm.png", "How each feature pushes predictions up or down (test years)")

    # Dependence: rainfall anomaly and temperature.
    num = numeric_view(exp)
    for feat, fname in [("rain_anomaly_pct", "shap_dependence_rainfall.png"),
                        ("t2m_max_mean_c", "shap_dependence_temperature.png")]:  # fmt: skip
        j = ALL_FEATURES.index(feat)
        shap.plots.scatter(num[:, j], show=False)
        save_current(FIGURES_DIR / fname, f"Effect of {FEATURE_LABELS[feat].lower()} on predicted yield")

    # Local: waterfall plots for three interesting test seasons.
    cases = pick_cases(test, exp, pred)
    notes = ["# SHAP notes (generated by src/explain/shap_analysis.py)", "",
             f"Model explained: **{meta['chosen_model']}** (refitted on 1984-2019), on the test years.", "",
             "## Global importance (mean |SHAP| over the test rows, kg/ha)", ""]  # fmt: skip
    notes += [f"{i + 1}. {name}: {value:.0f}" for i, (name, value) in enumerate(mean_abs.head(10).items())]
    by_feature = pd.Series(np.abs(exp.values).mean(axis=0), index=ALL_FEATURES)
    groups = by_feature.groupby(lambda f: next(g for g, cols in FEATURE_GROUPS.items() if f in cols)).sum()
    notes += ["", "## Share of the total mean |SHAP| by feature group", ""]
    notes += [f"- {g}: {100 * v / groups.sum():.0f}%" for g, v in groups.sort_values(ascending=False).items()]
    notes += ["", "## Local explanations", ""]
    for label, i in cases.items():
        shap.plots.waterfall(exp[i], max_display=10, show=False)
        row = test.iloc[i]
        slug = label.replace(" ", "_")
        save_current(FIGURES_DIR / f"shap_waterfall_{slug}.png",
                     f"{row['district']} {row['season']} {row['season_label']}: {label}")  # fmt: skip
        notes.append(describe_case(label, row, exp[i], pred[i]))
    notes += ["", "Efficiency check passed: base value + sum of SHAP values = prediction for every test row.", "",
              "Caution on rainfall: NASA POWER rainfall drifts upward over the decades (DATA_CARD.md, "
              "limitation 10), so test-year rain anomalies are shifted upward. Read the rain-related SHAP "
              "values with care."]  # fmt: skip
    (FIGURES_DIR.parent / "shap_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
