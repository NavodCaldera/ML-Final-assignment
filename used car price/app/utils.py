"""Helpers for the Streamlit app: load the artifacts, build one feature row, flag extrapolation, explain in words.

The quantile models are sklearn pipelines that take the RAW feature columns of the dataset (models/feature_list.json),
so the app's job is to build ONE row exactly like a dataset row. It reuses the dataset code for that (the spec
overrides of src/data/clean.py, the keyword flags of src/features/text_flags.py and the excise of
src/features/tax.py) instead of repeating the rules here.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CAT_FEATURES, MODELS_DIR, NUM_FEATURES, SCRAPE_YEAR
from src.data.clean import load_specs
from src.features.generation import generation_of
from src.features.tax import REFERENCE_AGE_YEARS, excise_estimate, load_tax_table
from src.features.text_flags import text_flags

MODELS_DIR_ENV = "USED_CAR_MODELS_DIR"  # point the app at another artifact folder (tests, local experiments)
REQUIRED_FILES = {
    "models": "quantile_models.joblib",
    "feature_list": "feature_list.json",
    "train_stats": "train_stats.json",
}
OPTIONAL_FILES = {"metrics": "metrics.json"}


# ----------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------
def _read(path: Path):
    return joblib.load(path) if path.suffix == ".joblib" else json.loads(path.read_text(encoding="utf-8"))


def load_artifacts(models_dir: Path | str | None = None) -> dict:
    """Everything the app needs. Never raises for missing model files: "ready" is False and "missing" lists them.

    models_dir defaults to $USED_CAR_MODELS_DIR, then to models/. The tax table and model specs always come from
    data/reference/.
    """
    models_dir = Path(models_dir or os.environ.get(MODELS_DIR_ENV) or MODELS_DIR)
    art: dict = {"models_dir": models_dir, "missing": []}
    for key, name in REQUIRED_FILES.items():
        path = models_dir / name
        if path.exists():
            art[key] = _read(path)
        else:
            art[key] = None
            art["missing"].append(name)
    for key, name in OPTIONAL_FILES.items():
        path = models_dir / name
        art[key] = _read(path) if path.exists() else {}
    art["ready"] = not art["missing"]
    art["tax_table"] = load_tax_table()
    art["specs"] = load_specs()
    return art


# ----------------------------------------------------------------------------------------------------------------
# One feature row
# ----------------------------------------------------------------------------------------------------------------
def _spec_for(make: str, model: str, specs: pd.DataFrame) -> pd.Series:
    """The model_specs.csv row for a make / model, matched case-insensitively on the name or the site slug."""
    wanted = str(model).strip().lower()
    names = specs["model"].str.lower()
    slugs = specs["model_key"].str.split("/").str[-1]
    hit = specs[(specs["make"].str.lower() == str(make).strip().lower()) & ((names == wanted) | (slugs == wanted))]
    if hit.empty:
        raise ValueError(f"Unknown car model: {make} {model}.")
    return hit.iloc[0]


def _number(value) -> float:
    return np.nan if value is None or value == "" else float(value)


def build_row(inputs: dict, specs: pd.DataFrame, tax_table: pd.DataFrame) -> pd.DataFrame:
    """One raw feature row (all tier 1-3 features plus yom) from the sidebar inputs.

    inputs: make, model, yom, mileage_km, engine_cc, fuel_type, transmission, condition, town and an optional
    description (used only for the tier 2 keyword flags, never stored).
    """
    spec = _spec_for(inputs["make"], inputs["model"], specs)
    yom = int(inputs["yom"])
    age = SCRAPE_YEAR - yom
    mileage = _number(inputs.get("mileage_km"))
    engine_cc = _number(inputs.get("engine_cc"))
    fuel = spec["fuel_override"] or str(inputs["fuel_type"]).lower()  # same override rule as src/data/clean.py

    row = {
        "make": spec["make"], "model": spec["model"], "generation": generation_of(spec["make"], spec["model"], yom),
        "body_type": spec["body_type"], "fuel_type": fuel,
        "transmission": inputs.get("transmission"), "condition": inputs.get("condition"), "town": inputs.get("town"),
        "yom": yom, "age": age, "mileage_km": mileage, "km_per_year": mileage / max(age, 1), "engine_cc": engine_cc,
    }  # fmt: skip
    row |= text_flags(inputs.get("description"))
    excise = excise_estimate(fuel, REFERENCE_AGE_YEARS, engine_cc, None, tax_table)
    row["excise_estimate_lkr"] = np.nan if excise is None else float(excise)  # unknown stays NaN, never 0

    df = pd.DataFrame([row])
    df[NUM_FEATURES] = df[NUM_FEATURES].astype(float)
    df[CAT_FEATURES] = df[CAT_FEATURES].astype(object)
    return df


def model_input(row: pd.DataFrame, feature_list: list[str]) -> pd.DataFrame:
    """The columns the models were trained on, in their order (a column the row lacks becomes NaN)."""
    return row.reindex(columns=feature_list)


# ----------------------------------------------------------------------------------------------------------------
# Extrapolation warnings
# ----------------------------------------------------------------------------------------------------------------
def out_of_range(row: pd.DataFrame, train_stats: dict) -> list[str]:
    """Plain-language warnings when the car lies outside what the model saw in training."""
    r = row.iloc[0]
    yom = int(r["yom"]) if "yom" in row.columns else SCRAPE_YEAR - int(r["age"])
    warnings = []
    if yom < train_stats["yom_min"] or yom > train_stats["yom_max"]:
        warnings.append(
            f"A {yom} car is outside the years the model was trained on ({train_stats['yom_min']}-"
            f"{train_stats['yom_max']}), so this estimate is extrapolated. Treat it with care."
        )
    mileage, p99 = r.get("mileage_km"), train_stats["mileage_p99"]
    if pd.notna(mileage) and mileage > p99:
        warnings.append(
            f"{mileage:,.0f} km is more than 99% of the training cars had ({p99:,.0f} km), so this estimate is "
            "extrapolated. Treat it with care."
        )
    if r["model"] not in train_stats.get("make_models", {}).get(r["make"], []):
        warnings.append(f"The model saw no {r['make']} {r['model']} in training, so this estimate is a guess.")
    return warnings


# ----------------------------------------------------------------------------------------------------------------
# SHAP in plain words
# ----------------------------------------------------------------------------------------------------------------
def shap_values_for(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-price space) of a pipeline's tree model, one column per transformed feature."""
    import shap  # heavy import, only needed for the "Why this price" tab

    Xt = pipe.named_steps["prep"].transform(X)
    values = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
    return pd.DataFrame(values, columns=list(Xt.columns), index=X.index)


def explanation_frame(pipe, X_row: pd.DataFrame) -> pd.DataFrame:
    """index = feature, columns value (the raw input value) and shap (log-price contribution) for one car."""
    shap_row = shap_values_for(pipe, X_row).iloc[0]
    return pd.DataFrame({"value": X_row.iloc[0].reindex(shap_row.index), "shap": shap_row})


FLAG_WORDS = {
    "one_owner": "Seller says one owner",
    "agent_maintained": "Seller says agent maintained",
    "accident_free_claim": "Seller says accident free",
    "leased": "Lease mentioned",
    "modified": "Modified",
    "good_condition_claim": "Seller says excellent condition",
}


def describe_feature(feature: str, value) -> str:
    """'age' = 8 -> '2018 model (8 years old)'."""
    missing = value is None or (isinstance(value, float) and math.isnan(value))
    if feature == "age" and not missing:
        return f"{SCRAPE_YEAR - int(value)} model ({int(value)} years old)"
    if feature == "excise_estimate_lkr":
        return "Excise rate not verified" if missing else f"Excise for this kind of car: Rs. {value:,.0f}"
    if missing:
        return f"{feature.replace('_', ' ').capitalize()}: not given"
    if feature == "mileage_km":
        return f"{value:,.0f} km on the clock"
    if feature == "km_per_year":
        return f"{value:,.0f} km a year"
    if feature == "engine_cc":
        return f"{value:,.0f} cc engine"
    if feature == "owners_n":
        return f"{int(value)} owner(s) stated" if value else "Number of owners not stated"
    if feature in FLAG_WORDS:
        return FLAG_WORDS[feature] if value else f"No claim: {FLAG_WORDS[feature].lower()}"
    if feature == "town":
        return f"Listed in {value}"
    if feature == "transmission":
        return f"{str(value).capitalize()} gearbox"
    return f"{feature.replace('_', ' ').capitalize()}: {str(value).replace('_', ' ')}"


def _money(amount: float) -> str:
    sign = "+" if amount >= 0 else "-"
    amount = abs(amount)
    text = f"{amount / 1e6:.2f}M" if amount >= 1e6 else f"{amount / 1e3:,.0f}k"
    return f"{sign}Rs. {text}"


def explain_in_words(shap_row: pd.DataFrame, top: int = 5, prediction_lkr: float | None = None) -> list[str]:
    """The `top` biggest SHAP contributions as lines like "2018 model (8 years old): +Rs. 455k".

    shap_row: index = feature, columns "value" and "shap" (from explanation_frame). SHAP values are in log-price
    space, so log(price) = base + sum(shap) and every feature MULTIPLIES the price by exp(shap). In rupees, a
    feature's effect is the change in the predicted median if that factor alone were taken away:
        prediction_lkr x (1 - exp(-shap))
    For example shap = log(1.1) on a Rs. 5M prediction gives +Rs. 455k (the price is 10% higher because of it).
    These amounts do not add up exactly to the gap from the average price (effects multiply, they do not add).
    Without prediction_lkr the effect is shown as a percentage, exp(shap) - 1.
    """
    order = shap_row["shap"].abs().sort_values(ascending=False).index[:top]
    lines = []
    for feature in order:
        phi = float(shap_row.at[feature, "shap"])
        if prediction_lkr is None:
            effect = f"{math.exp(phi) - 1:+.1%}"
        else:
            effect = _money(prediction_lkr * (1 - math.exp(-phi)))
        lines.append(f"{describe_feature(feature, shap_row.at[feature, 'value'])}: {effect}")
    return lines
