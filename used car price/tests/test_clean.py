import numpy as np
import pandas as pd
import pytest

from src.data import clean, dedupe
from src.data.build_dataset import PUBLISHED_COLUMNS, grouped_split
from src.features import text_flags as tf
from src.features.build_features import add_features
from src.features.tax import TABLE_COLUMNS


def _row(**overrides) -> dict:
    row = {
        "listing_id": "a" * 64, "source": "riyasewana", "posted_at": "2026-12-01", "scraped_at": "2026-12-05",
        "make": "Toyota", "model_raw": "Aqua", "model_key": "toyota/aqua", "body_category": "cars", "yom": 2015,
        "mileage_km": 100_000, "engine_cc": 1500, "fuel_type": "petrol", "transmission": "automatic",
        "condition": "registered", "town": "Homagama", "price_lkr": 7_500_000, "is_negotiable": False,
        "n_options": 3, "options": "AIR CONDITION", "description_clean": "1st owner, agent maintained",
    }
    row.update(overrides)
    return row


@pytest.fixture
def specs() -> pd.DataFrame:
    return clean.load_specs()


# --- cleaning ----------------------------------------------------------------------------------------------------


def test_clean_drop_reasons(specs):
    df = pd.DataFrame([
        _row(listing_id="1"),
        _row(listing_id="2", price_lkr=25_000),
        _row(listing_id="3", price_lkr=None),
        _row(listing_id="4", price_lkr=200_000_000),
        _row(listing_id="5", mileage_km=900_000),
        _row(listing_id="6", yom=2031),
        _row(listing_id="7", condition="brand_new"),
    ])
    kept, reasons = clean.clean(df, specs)
    assert list(kept["listing_id"]) == ["1"]
    assert reasons == {
        "price_missing": 1, "price_below_min": 1, "price_above_max": 1, "mileage_impossible": 1,
        "yom_invalid": 1, "brand_new": 1,
    }


def test_missing_mileage_is_kept_not_filled(specs):
    kept, _ = clean.clean(pd.DataFrame([_row(mileage_km=None)]), specs)
    assert len(kept) == 1 and pd.isna(kept["mileage_km"].iloc[0])


def test_fuel_override(specs):
    kept, _ = clean.clean(pd.DataFrame([_row(fuel_type="petrol")]), specs)
    assert kept["fuel_type"].iloc[0] == "hybrid"
    vitz, _ = clean.clean(pd.DataFrame([_row(model_key="toyota/vitz", model_raw="Vitz")]), specs)
    assert vitz["fuel_type"].iloc[0] == "petrol"


def test_canonical_make_model_and_body(specs):
    kept, _ = clean.clean(pd.DataFrame([_row(model_key="suzuki/wagon-r", model_raw="Wagon R Stingray")]), specs)
    assert kept[["make", "model", "body_type"]].iloc[0].tolist() == ["Suzuki", "Wagon R", "kei_hatchback"]


# --- duplicates ---------------------------------------------------------------------------------------------------


def test_dup_groups_fingerprint():
    df = pd.DataFrame([
        _row(listing_id="1", price_lkr=7_500_000, description_clean="nice car"),
        _row(listing_id="2", price_lkr=7_480_000, mileage_km=100_400, description_clean="totally different words"),
        _row(listing_id="3", price_lkr=9_000_000, description_clean="another one"),
    ])
    groups = dedupe.assign_dup_groups(df)
    assert groups.iloc[0] == groups.iloc[1] != groups.iloc[2]


def test_dup_groups_text_similarity():
    text = "Toyota Aqua G 2015 first owner agent maintained full option alloy wheels reverse camera"
    df = pd.DataFrame([
        _row(listing_id="1", price_lkr=7_500_000, description_clean=text),
        _row(listing_id="2", price_lkr=7_900_000, town="Maharagama", description_clean=text + " urgent"),
        _row(listing_id="3", price_lkr=7_900_000, description_clean="Prius S touring 2012 lady driven"),
    ])
    groups = dedupe.assign_dup_groups(df)
    assert groups.iloc[0] == groups.iloc[1] != groups.iloc[2]


def test_short_descriptions_do_not_merge():
    df = pd.DataFrame([
        _row(listing_id="1", price_lkr=7_500_000, description_clean="call now"),
        _row(listing_id="2", price_lkr=9_900_000, description_clean="call now"),
    ])
    groups = dedupe.assign_dup_groups(df)
    assert groups.iloc[0] != groups.iloc[1]


def test_keep_latest_per_group():
    df = pd.DataFrame([
        _row(listing_id="old", posted_at="2026-11-01"), _row(listing_id="new", posted_at="2026-12-01"),
    ]).assign(dup_group=[0, 0])
    assert dedupe.keep_latest(df)["listing_id"].tolist() == ["new"]


# --- text flags ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "flag", "value"),
    [
        ("1st owner car", "owners_n", 1),
        ("First Owner", "one_owner", 1),
        ("single owner, lady driven", "owners_n", 1),
        ("2nd owner", "owners_n", 2),
        ("second owner", "one_owner", 0),
        ("agent maintained", "agent_maintained", 1),
        ("full service records available", "agent_maintained", 1),
        ("non accident", "accident_free_claim", 1),
        ("Accident-free", "accident_free_claim", 1),
        ("lease balance 2.1M", "leased", 1),
        ("body kit, lowered", "modified", 1),
        ("mint condition", "good_condition_claim", 1),
        ("", "owners_n", 0),
    ],
)
def test_text_flags_cases(text, flag, value):
    assert tf.text_flags(text)[flag] == value


def test_text_flags_keys():
    assert set(tf.text_flags("x")) == set(tf.FLAG_NAMES)


# --- features -----------------------------------------------------------------------------------------------------


def test_add_features(specs):
    kept, _ = clean.clean(pd.DataFrame([_row(yom=2016, mileage_km=100_000)]), specs)
    out = add_features(kept, pd.DataFrame(columns=TABLE_COLUMNS))
    row = out.iloc[0]
    assert row["age"] == 10
    assert row["km_per_year"] == pytest.approx(10_000)
    assert row["log_price"] == pytest.approx(np.log(7_500_000))
    assert row["owners_n"] == 1 and row["agent_maintained"] == 1
    assert pd.isna(row["excise_estimate_lkr"])  # empty tax table -> unknown, never 0


def test_km_per_year_for_a_new_car(specs):
    kept, _ = clean.clean(pd.DataFrame([_row(yom=2026, mileage_km=5_000)]), specs)
    assert add_features(kept, pd.DataFrame(columns=TABLE_COLUMNS))["km_per_year"].iloc[0] == 5_000


# --- split and published file -------------------------------------------------------------------------------------


def test_split_keeps_groups_together():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "model_key": rng.choice(["toyota/aqua", "honda/fit"], 600),
        "dup_group": rng.integers(0, 250, 600),
    })
    split = grouped_split(df)
    assert split.groupby(df["dup_group"]).nunique().max() == 1
    shares = split.value_counts(normalize=True)
    assert abs(shares["train"] - 0.70) < 0.06 and abs(shares["test"] - 0.15) < 0.06


def test_published_columns_have_no_text():
    for banned in ("description_clean", "options", "model_raw", "title", "url"):
        assert banned not in PUBLISHED_COLUMNS


def test_impossible_engine_cc_becomes_missing_and_is_counted(specs):
    df = pd.DataFrame([_row(listing_id="1", engine_cc=9900), _row(listing_id="2", engine_cc=300), _row(listing_id="3")])
    kept, reasons = clean.clean(df, specs)
    assert len(kept) == 3  # the rest of the row is still good
    assert kept["engine_cc"].isna().tolist() == [True, True, False]
    assert reasons["engine_cc_set_missing"] == 2


def test_placeholder_mileage_becomes_missing_for_older_cars(specs):
    df = pd.DataFrame([
        _row(listing_id="1", yom=2012, mileage_km=1),
        _row(listing_id="2", yom=2026, mileage_km=10),  # a nearly new car can have tiny mileage
        _row(listing_id="3", yom=2012, mileage_km=85_000),
    ])
    kept, reasons = clean.clean(df, specs)
    assert kept["mileage_km"].isna().tolist() == [True, False, False]
    assert reasons["mileage_set_missing"] == 1


# --- model key from the page (used when a page is not yet in a manifest) --------------------------------------------


@pytest.mark.parametrize(
    ("make", "model_raw", "key"),
    [
        ("Toyota", "Vitz", "toyota/vitz"),
        ("Toyota", "Corolla Axio", "toyota/axio"),
        ("Toyota", "Corolla", "toyota/corolla"),
        ("Suzuki", "Wagon R Stingray", "suzuki/wagon-r"),
        ("Suzuki", "WagonR FX", "suzuki/wagon-r"),
        ("Toyota", "C-HR", "toyota/c-hr"),
        ("Nissan", "X-Trail", "nissan/x-trail"),
        ("Honda", "Fit Shuttle", "honda/fit"),
        ("Toyota", "Land Cruiser", None),
        ("Honda", "Vitz", None),
    ],
)
def test_model_key_for(make, model_raw, key):
    from src.data.parse_listings import model_key_for

    assert model_key_for(make, model_raw) == key
