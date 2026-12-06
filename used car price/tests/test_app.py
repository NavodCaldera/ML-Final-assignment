"""Headless runs of the Streamlit app (streamlit.testing.v1.AppTest), with and without trained artifacts.

The "with artifacts" runs use FAKE artifacts written to a temporary folder by make_fake_artifacts(): tiny LightGBM
quantile pipelines fitted on synthetic cars, following the artifact contract of src/models/intervals.py. They test
the app's wiring only; their numbers mean nothing.
"""

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from streamlit.testing.v1 import AppTest

from app import utils
from src.config import CAT_FEATURES, NUM_FEATURES, SCRAPE_YEAR

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
FEATURES = CAT_FEATURES + NUM_FEATURES


def fake_cars(n: int = 400, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    model = rng.choice(["Vitz", "Aqua", "Axio"], n)
    yom = rng.integers(2005, 2021, n)
    mileage = rng.uniform(10_000, 200_000, n)
    age = SCRAPE_YEAR - yom
    X = pd.DataFrame({
        "make": "Toyota", "model": model, "generation": model,
        "body_type": np.where(model == "Axio", "sedan", "hatchback"),
        "fuel_type": np.where(model == "Aqua", "hybrid", "petrol"), "transmission": "automatic",
        "condition": "registered", "town": rng.choice(["Colombo", "Kandy", "Galle"], n),
        "age": age.astype(float), "mileage_km": mileage, "km_per_year": mileage / np.maximum(age, 1),
        "engine_cc": np.where(model == "Vitz", 1000.0, 1500.0),
        "one_owner": rng.integers(0, 2, n).astype(float), "owners_n": 0.0, "agent_maintained": 0.0,
        "accident_free_claim": 0.0, "leased": 0.0, "modified": 0.0, "good_condition_claim": 0.0,
        "excise_estimate_lkr": np.nan,
    })  # fmt: skip
    y = 15.5 + 0.06 * (yom - 2013) - 2e-6 * mileage + 0.3 * (model == "Aqua") + rng.normal(0, 0.08, n)
    return X[FEATURES], y


def make_fake_artifacts(folder: Path) -> Path:
    """Write quantile_models.joblib, feature_list.json, train_stats.json and metrics.json (all fake) to folder."""
    folder.mkdir(parents=True, exist_ok=True)
    X, y = fake_cars()
    models = {}
    for name, alpha in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
        prep = ColumnTransformer(
            [
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       encoded_missing_value=-1), CAT_FEATURES),
                ("num", "passthrough", NUM_FEATURES),
            ],
            verbose_feature_names_out=False,
        )  # fmt: skip
        prep.set_output(transform="pandas")
        model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=80, random_state=42, verbose=-1)
        models[name] = Pipeline([("prep", prep), ("model", model)]).fit(X, y)
    models["cqr_offset"] = 0.03
    joblib.dump(models, folder / "quantile_models.joblib")
    (folder / "feature_list.json").write_text(json.dumps(FEATURES), encoding="utf-8")
    yom = SCRAPE_YEAR - X["age"]
    stats = {
        "yom_min": int(yom.min()), "yom_max": int(yom.max()), "mileage_p99": float(X["mileage_km"].quantile(0.99)),
        "make_models": {"Toyota": sorted(X["model"].unique())},
        "towns": sorted(X["town"].unique()) if "town" in X else [],
        "transmissions": ["automatic"], "conditions": ["registered"],
        "engine_cc_by_model": {"Vitz": 1000, "Aqua": 1500, "Axio": 1500}, "n_train": len(X),
    }  # fmt: skip
    (folder / "train_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    metrics = {"chosen": "fake", "test": {"mape": 0.123, "mae_lkr": 456_000, "r2_log": 0.9},
               "intervals": {"coverage": 0.8, "mean_width_lkr": 1_000_000}}  # fmt: skip
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def fake_dir(tmp_path_factory):
    return make_fake_artifacts(tmp_path_factory.mktemp("artifacts"))


def run_app(monkeypatch, folder: Path) -> AppTest:
    monkeypatch.setenv(utils.MODELS_DIR_ENV, str(folder))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def all_text(at: AppTest) -> str:
    parts = [e.value for kind in ("markdown", "caption", "error", "warning", "info", "success") for e in at.get(kind)]
    return "\n".join(str(p) for p in parts)


def test_app_runs(monkeypatch, fake_dir):
    at = run_app(monkeypatch, fake_dir)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Worth buying?", "Why this price", "Tax what-if", "About"]


def test_app_without_artifacts_says_not_trained(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception
    assert "not trained yet" in " ".join(e.value for e in at.error)


def test_app_full_flow(monkeypatch, fake_dir):
    at = run_app(monkeypatch, fake_dir)
    at.sidebar.selectbox(key="model").set_value("Aqua")
    at.sidebar.number_input(key="asking").set_value(7_500_000)
    at.sidebar.text_area(key="description").set_value("first owner, agent maintained")
    at.run()
    assert not at.exception
    text = all_text(at)
    assert any(label in text for label in ["Suspiciously cheap", "Good deal", "Fair", "Overpriced"])
    assert "Rs." in text and "model (" in text  # SHAP lines such as "2016 model (10 years old): +Rs. 400k"
    assert "Tax rate not verified for this car" not in text  # the real tax table covers a 1500 cc hybrid Aqua
    assert "It is not a proven causal effect." in text
    assert "riyasewana.com" in text


def test_app_refuses_implausible_asking(monkeypatch, fake_dir):
    at = run_app(monkeypatch, fake_dir)
    at.sidebar.number_input(key="asking").set_value(75)
    at.run()
    assert not at.exception
    assert any("500,000" in e.value for e in at.error)
    assert "Suspiciously cheap" not in all_text(at)


def test_app_warns_out_of_range(monkeypatch, fake_dir):
    at = run_app(monkeypatch, fake_dir)
    at.sidebar.slider(key="yom").set_value(2001)  # inside the slider (D58), older than the fake training cars
    at.run()
    assert not at.exception
    assert any("extrapolated" in w.value for w in at.warning)


def test_explanation_frame_adds_up(fake_dir):
    """SHAP values plus the base value give back the q50 log prediction, so the plain words rest on real numbers."""
    import shap

    pipe = joblib.load(fake_dir / "quantile_models.joblib")["q50"]
    X, _ = fake_cars(5, seed=1)
    frame = utils.explanation_frame(pipe, X.iloc[[0]])
    assert list(frame.columns) == ["value", "shap"] and set(frame.index) == set(FEATURES)
    base = shap.TreeExplainer(pipe.named_steps["model"]).expected_value
    assert base + frame["shap"].sum() == pytest.approx(pipe.predict(X.iloc[[0]])[0], abs=1e-6)


def test_app_what_if_with_a_verified_rate(monkeypatch, fake_dir):
    """With a (SYNTHETIC, made-up) verified rate the tab shows the scenario slider instead of the warning."""
    import streamlit as st

    from src.features.tax import TABLE_COLUMNS

    fake_table = pd.DataFrame(
        [[fuel, 1, 3, "cc", 0, 5_000, 1_000.0, "TEST", 0, "verified"] for fuel in ("petrol", "hybrid")],
        columns=TABLE_COLUMNS,
    )
    monkeypatch.setattr(utils, "load_tax_table", lambda: fake_table)
    st.cache_resource.clear()  # artifacts are cached per folder; reload them with the fake table
    try:
        at = run_app(monkeypatch, fake_dir)
        assert not at.exception
        at.select_slider(key="excise_change").set_value(50)
        at.run()
        assert not at.exception
        assert "Tax rate not verified for this car" not in all_text(at)
        assert "It is not a proven causal effect." in all_text(at)
    finally:
        st.cache_resource.clear()
