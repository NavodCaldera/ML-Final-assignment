import numpy as np
import pandas as pd

from src.data.sanity import apply_sanity, cc_is_valid, load_rules


def test_year_after_production_end_is_dropped():
    df = pd.DataFrame({"model": ["Lancer", "Lancer", "Axio"], "yom": [2026, 2015, 2025], "engine_cc": [1500.0] * 3})
    out, reasons = apply_sanity(df)
    assert reasons["yom_after_production_end"] == 1
    assert list(out["yom"]) == [2015, 2025]  # Axio has no end year


def test_impossible_engine_size_is_blanked_not_dropped():
    df = pd.DataFrame({"model": ["Aqua", "Aqua"], "yom": [2015, 2015], "engine_cc": [1000.0, 1496.0],
                       "excise_estimate_lkr": [1.0, 2.0]})
    out, reasons = apply_sanity(df)
    assert reasons["engine_cc_not_valid_for_model"] == 1 and len(out) == 2
    assert np.isnan(out.loc[0, "engine_cc"]) and np.isnan(out.loc[0, "excise_estimate_lkr"])
    assert out.loc[1, "engine_cc"] == 1496.0


def test_rounded_sizes_and_missing_values_are_valid():
    rules = load_rules()
    assert cc_is_valid("Fit", 1449, rules) and cc_is_valid("Wagon R", 660, rules)
    assert cc_is_valid("Aqua", float("nan"), rules) and cc_is_valid("UnknownModel", 5000, rules)
    assert not cc_is_valid("Prius", 1000, rules)


def test_fuel_the_model_never_had_is_blanked():
    df = pd.DataFrame({"model": ["Axio", "Axio"], "yom": [2017, 2017], "engine_cc": [1496.0, 1496.0],
                       "fuel_type": ["electric", "hybrid"]})
    out, reasons = apply_sanity(df)
    assert reasons["fuel_not_valid_for_model"] == 1 and len(out) == 2
    assert pd.isna(out.loc[0, "fuel_type"]) and out.loc[1, "fuel_type"] == "hybrid"
