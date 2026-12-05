"""Tests for the app helpers (app/utils.py) and a headless run of the Streamlit app."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import utils
from src.config import MODELS_DIR, TARGET

MODEL_PATH = MODELS_DIR / "final_model.joblib"
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first: python -m src.models.train")


@pytest.fixture(scope="module")
def ref():
    return utils.load_reference()


def test_history_features_match_the_dataset(ref):
    """The app must rebuild exactly the lag features the model was trained with."""
    data = ref["data"]
    sample = data[(data["season_year"] >= 1990) & data[TARGET].notna()].sample(40, random_state=42)
    for _, r in sample.iterrows():
        h = utils.history_features(data, r["district"], r["season"], int(r["season_year"]))
        for col in ["prev_same_season_yield", "prev_season_yield", "rolling3_same_season_yield"]:
            assert np.isclose(h[col], r[col], equal_nan=True, atol=0.06), (col, r["district"], r["season_year"])


def test_unchanged_inputs_reproduce_observed_weather(ref):
    d = utils.season_defaults(ref, "Anuradhapura", "Maha", 2015)
    assert d.weather_source == "observed" and d.actual_yield is not None
    w = utils.apply_weather_inputs(d, d.weather["rain_total_mm"], d.weather["t2m_mean_c"],
                                   d.weather["rh2m_mean_pct"], d.weather["solar_mean_mj_m2_day"])  # fmt: skip
    for col in ["rain_total_mm", "rain_early_mm", "rain_mid_mm", "rain_late_mm", "dry_months", "t2m_max_mean_c"]:
        assert w[col] == pytest.approx(d.weather[col], abs=0.05), col


def test_more_rain_scales_every_month(ref):
    d = utils.season_defaults(ref, "Kurunegala", "Yala", 2010)
    w = utils.apply_weather_inputs(d, 2 * d.weather["rain_total_mm"], d.weather["t2m_mean_c"],
                                   d.weather["rh2m_mean_pct"], d.weather["solar_mean_mj_m2_day"])  # fmt: skip
    assert w["rain_early_mm"] == pytest.approx(2 * d.weather["rain_early_mm"], rel=1e-3)
    assert w["dry_months"] <= d.weather["dry_months"]  # doubling rain can only remove dry months


def test_future_season_uses_typical_weather_and_latest_sown(ref):
    d = utils.season_defaults(ref, "Polonnaruwa", "Maha", 2027)
    assert d.weather_source == "typical" and d.actual_yield is None
    assert d.sown_extent_ha > 0 and len(d.monthly_rain) == 6


def test_invalid_inputs_are_rejected(ref):
    d = utils.season_defaults(ref, "Ampara", "Maha", 2020)
    with pytest.raises(ValueError):
        utils.build_feature_row(ref, "Ampara", "Maha", 2020, 0, d.weather)
    with pytest.raises(ValueError):
        utils.build_feature_row(ref, "Atlantis", "Maha", 2020, 1000, d.weather)


@needs_model
def test_prediction_is_finite_and_plausible(ref):
    model = utils.load_model()
    for district, season, year in [("Anuradhapura", "Maha", 2026), ("Galle", "Yala", 2026), ("Jaffna", "Maha", 2027)]:
        d = utils.season_defaults(ref, district, season, year)
        solar = d.weather["solar_mean_mj_m2_day"]
        solar = solar if np.isfinite(solar) else 18.0
        w = utils.apply_weather_inputs(d, d.weather["rain_total_mm"], d.weather["t2m_mean_c"],
                                       d.weather["rh2m_mean_pct"], solar)  # fmt: skip
        row = utils.build_feature_row(ref, district, season, year, d.sown_extent_ha, w)
        pred = utils.predict(model, row)
        assert np.isfinite(pred) and 1000 <= pred <= 7000, (district, season, year, pred)


@needs_model
def test_shap_values_add_up_to_the_prediction(ref):
    from src.explain.shap_analysis import explanation

    model = utils.load_model()
    data = ref["data"]
    rows = data[(data["season_year"] == 2024) & data[TARGET].notna()].head(5).drop(columns=[TARGET])
    exp = explanation(model, rows, check=False)
    pred = model.predict(rows)
    assert np.allclose(exp.base_values + exp.values.sum(axis=1), pred, atol=0.5)


@needs_model
def test_streamlit_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_file), default_timeout=180).run()
    assert not at.exception, at.exception
    assert any("kg/ha" in m.value for m in at.metric)
    at.sidebar.select_slider[0].set_value(-30).run()  # what-if scenario
    assert not at.exception


def test_recent_average_uses_only_earlier_years(ref):
    data = ref["data"]
    avg = utils.recent_average(data, "Kurunegala", "Maha", 2020, n=5)
    past = data[(data["district"] == "Kurunegala") & (data["season"] == "Maha") & (data["season_year"] < 2020)]
    assert avg == pytest.approx(pd.Series(past[TARGET].dropna().tail(5)).mean())


def test_recent_average_ignores_seasons_older_than_the_window(ref):
    # Jaffna Yala has no official yield since 1983, so there is no "recent" average to compare with.
    assert np.isnan(utils.recent_average(ref["data"], "Jaffna", "Yala", 2026))
