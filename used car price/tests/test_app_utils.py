"""Tests for the app helpers (app/utils.py): one feature row, range warnings, SHAP in plain words, artifact loading."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from app import utils
from src.config import CAT_FEATURES, NUM_FEATURES, SCRAPE_YEAR
from src.data.clean import load_specs
from src.features.tax import TABLE_COLUMNS

EMPTY_TAX = pd.DataFrame(columns=TABLE_COLUMNS)
TRAIN_STATS = {
    "yom_min": 2000, "yom_max": 2024, "mileage_p99": 250_000,
    "make_models": {"Toyota": ["Vitz", "Aqua"]}, "towns": ["Colombo"], "transmissions": ["automatic"],
    "conditions": ["registered"], "engine_cc_by_model": {"Vitz": 1000, "Aqua": 1500}, "n_train": 100,
}  # fmt: skip


def inputs(**changes) -> dict:
    base = {
        "make": "Toyota", "model": "Aqua", "yom": 2016, "mileage_km": 100_000, "engine_cc": 1500,
        "fuel_type": "petrol", "transmission": "automatic", "condition": "registered", "town": "Colombo",
        "description": "",
    }  # fmt: skip
    return base | changes


@pytest.fixture(scope="module")
def specs():
    return load_specs()


def test_build_row_has_every_feature(specs):
    row = utils.build_row(inputs(), specs, EMPTY_TAX)
    assert len(row) == 1
    assert set(CAT_FEATURES + NUM_FEATURES) <= set(row.columns)
    r = row.iloc[0]
    assert r["age"] == SCRAPE_YEAR - 2016
    assert r["km_per_year"] == pytest.approx(100_000 / (SCRAPE_YEAR - 2016))
    assert r["body_type"] == "hatchback"
    assert r["fuel_type"] == "hybrid"  # Aqua is hybrid only: the spec override wins over "petrol"


def test_build_row_canonical_names_and_new_car_age(specs):
    row = utils.build_row(inputs(make="toyota", model="aqua", yom=SCRAPE_YEAR, mileage_km=500), specs, EMPTY_TAX)
    assert row.iloc[0]["make"] == "Toyota" and row.iloc[0]["model"] == "Aqua"
    assert row.iloc[0]["km_per_year"] == 500  # age 0 is clipped to 1 year


def test_build_row_text_flags_and_unknown_excise(specs):
    row = utils.build_row(inputs(description="First owner, agent maintained, non accident"), specs, EMPTY_TAX)
    r = row.iloc[0]
    assert r["one_owner"] == 1 and r["agent_maintained"] == 1 and r["accident_free_claim"] == 1 and r["leased"] == 0
    assert math.isnan(r["excise_estimate_lkr"])  # empty tax table: unknown, never 0


def test_build_row_uses_tax_table(specs):
    table = pd.DataFrame(
        [["petrol", 1, 3, "cc", 0, 5_000, 1_000.0, "TEST", 0, "verified"]], columns=TABLE_COLUMNS
    )  # made-up rate, for the test only
    row = utils.build_row(inputs(model="Vitz", engine_cc=1000), specs, table)
    assert row.iloc[0]["excise_estimate_lkr"] == pytest.approx(1_000 * 1_000)


def test_build_row_rejects_unknown_model(specs):
    with pytest.raises(ValueError):
        utils.build_row(inputs(model="Lamborghini"), specs, EMPTY_TAX)


def test_out_of_range_warning(specs):
    assert utils.out_of_range(utils.build_row(inputs(), specs, EMPTY_TAX), TRAIN_STATS) == []
    warnings = utils.out_of_range(utils.build_row(inputs(yom=1990), specs, EMPTY_TAX), TRAIN_STATS)
    assert len(warnings) == 1 and "1990" in warnings[0]


def test_out_of_range_mileage_and_unseen_model(specs):
    row = utils.build_row(inputs(mileage_km=400_000), specs, EMPTY_TAX)
    assert len(utils.out_of_range(row, TRAIN_STATS)) == 1
    row = utils.build_row(inputs(model="Vitz"), specs, EMPTY_TAX)
    assert utils.out_of_range(row, TRAIN_STATS | {"make_models": {"Toyota": ["Aqua"]}}) != []


def explanation(**shap) -> pd.DataFrame:
    values = {"age": 8, "mileage_km": 100_000, "model": "Aqua", "excise_estimate_lkr": np.nan, "one_owner": 1}
    return pd.DataFrame({"value": [values[k] for k in shap], "shap": list(shap.values())}, index=list(shap))


def test_explain_in_words_rupees():
    shap_row = explanation(age=math.log(1.1), mileage_km=-math.log(1.25), model=0.01)
    lines = utils.explain_in_words(shap_row, prediction_lkr=5_000_000)
    assert len(lines) == 3
    # sorted by size; mileage: removing a -0.223 log effect would raise the price by 5M x 0.25 = Rs. 1.25M
    assert lines[0].startswith("100,000 km") and "-Rs. 1.25M" in lines[0]
    assert lines[1].startswith("2018 model") and "+Rs. 455k" in lines[1]  # 5M x (1 - 1/1.1) = 454,545


def test_explain_in_words_top_and_percent_fallback():
    shap_row = explanation(age=0.1, mileage_km=-0.2, model=0.05, one_owner=0.02, excise_estimate_lkr=0.0)
    assert len(utils.explain_in_words(shap_row, top=2, prediction_lkr=1e6)) == 2
    lines = utils.explain_in_words(shap_row, top=1)
    assert "%" in lines[0] and "Rs." not in lines[0]


def test_load_artifacts_reports_missing_files(tmp_path):
    art = utils.load_artifacts(tmp_path)
    assert art["ready"] is False
    assert "quantile_models.joblib" in art["missing"]
    assert art["metrics"] == {}
    (tmp_path / "metrics.json").write_text(json.dumps({"test": {"mape": 0.1}}), encoding="utf-8")
    assert utils.load_artifacts(tmp_path)["metrics"]["test"]["mape"] == 0.1
