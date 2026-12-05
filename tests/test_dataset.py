"""Tests for the final dataset (src/data/build_dataset.py, data/processed/paddy_district_season.csv)."""

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DISTRICT_NAMES,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    PIPELINE_FEATURES,
    POST_HARVEST_COLUMNS,
    TARGET,
)
from src.data.build_dataset import add_history_features, chronological_index, production_reliability
from src.data.validate import YIELD_RANGE_KG_HA, check_dataset


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        pytest.skip("dataset not built yet: run python -m src.data.build_dataset")
    return pd.read_csv(DATASET_PATH)


def test_dataset_passes_all_checks(dataset):
    errors, _ = check_dataset(dataset)
    assert errors == []


def test_schema_and_keys(dataset):
    for col in ID_COLUMNS + [TARGET] + CATEGORICAL_FEATURES + NUMERIC_FEATURES + POST_HARVEST_COLUMNS:
        assert col in dataset.columns, col
    assert not dataset.duplicated(ID_COLUMNS).any()
    assert set(dataset["district"]) == set(DISTRICT_NAMES)
    assert set(dataset["season"]) == {"Maha", "Yala"}


def test_target_in_plausible_range(dataset):
    lo, hi = YIELD_RANGE_KG_HA
    y = dataset[TARGET].dropna()
    assert y.between(lo, hi).all()


def test_no_leakage_columns_in_feature_list():
    features = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + PIPELINE_FEATURES)
    assert not features & set(POST_HARVEST_COLUMNS)
    assert TARGET not in features


def test_lag_example_from_the_data(dataset):
    """Anuradhapura Maha 2021: the 'previous same season' is Maha 2020, the 'previous season' is Yala 2020."""
    a = dataset[dataset["district"] == "Anuradhapura"].set_index(["season", "season_year"])
    row = a.loc[("Maha", 2021)]
    assert row["prev_same_season_yield"] == a.loc[("Maha", 2020), TARGET]
    assert row["prev_season_yield"] == a.loc[("Yala", 2020), TARGET]


def test_production_reliability_fails_whole_mismatched_seasons():
    """A value counts only if it matches harvested x yield AND its season is not one whose figures look swapped."""
    n, harvested, yld = 10, 1000.0, 4000.0
    good = 0.88 * harvested * yld / 1000.0  # DCS production uses the net extent, about 0.88 x the gross extent
    rows = [("Maha", 2016, good * (10 if i < 4 else 1)) for i in range(n)]  # 4 of 10 far off: season fails
    # Yala: 0.56 (terraced hill fields, like Nuwara Eliya) is accepted; one value 10x too large is not.
    rows += [("Yala", 2016, good * {0: 0.56 / 0.88, 1: 10}.get(i, 1)) for i in range(n)]
    rows += [("Yala", 2016, np.nan), ("Yala", 2016, 0.0)]  # missing and zero production cannot be trusted
    df = pd.DataFrame(rows, columns=["season", "season_year", "production_mt"])
    df["harvested_extent_ha"], df["yield_kg_per_ha"] = harvested, yld
    flag = production_reliability(df)
    assert not flag[:n].any()  # the 6 matching values of the failed season are not trusted either
    assert flag[n:].tolist() == [True, False] + [True] * (n - 2) + [False, False]


def test_production_flag_on_the_real_data(dataset):
    """In 22 Maha seasons the DCS district production figures sit against the wrong districts (DATA_CARD, 7)."""
    has = dataset["production_mt"] > 0
    season = dataset["season"] + " " + dataset["season_year"].astype(str)
    assert not dataset.loc[season == "Maha 2016", "production_reliable"].any()
    assert dataset.loc[has & (season == "Yala 2016"), "production_reliable"].all()
    no_reliable = dataset[has].groupby(season[has])["production_reliable"].sum() == 0
    failed = sorted(no_reliable[no_reliable].index)
    assert len(failed) == 22 and all(s.startswith("Maha") for s in failed)
    hill = dataset[has & (dataset["district"] == "Nuwara Eliya") & dataset["season"].eq("Yala")]
    assert hill["production_reliable"].mean() > 0.9  # its own net/gross factor (about 0.56) is accepted


def test_chronological_index_orders_seasons():
    idx = chronological_index(pd.Series(["Maha", "Yala", "Maha"]), pd.Series([2020, 2020, 2021]))
    assert list(idx) == [4040, 4041, 4042]


def test_history_features_never_use_the_current_season():
    df = pd.DataFrame(
        {
            "district": ["A"] * 6,
            "season": ["Maha", "Yala"] * 3,
            "season_year": [2001, 2001, 2002, 2002, 2003, 2003],
            "yield_kg_per_ha": [3000.0, 3100.0, 3200.0, 3300.0, 3400.0, 3500.0],
            "sown_extent_ha": [100.0, 50.0, 110.0, 55.0, 120.0, 60.0],
        }
    )
    out = add_history_features(df).set_index(["season", "season_year"])
    assert np.isnan(out.loc[("Maha", 2001), "prev_same_season_yield"])
    assert out.loc[("Maha", 2003), "prev_same_season_yield"] == 3200.0
    assert out.loc[("Maha", 2003), "rolling3_same_season_yield"] == pytest.approx((3000 + 3200) / 2)
    assert out.loc[("Maha", 2002), "prev_season_yield"] == 3100.0  # Yala 2001 came just before Maha 2002
    assert out.loc[("Yala", 2002), "prev_season_yield"] == 3200.0  # Maha 2002 came just before Yala 2002
    assert out.loc[("Yala", 2003), "sown_change_ratio"] == pytest.approx(60 / 55)
