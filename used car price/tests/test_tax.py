"""Tests for the excise lookup. The table here is MADE UP (rates 100/200/300...) to test the logic only;
the real rates live in data/reference/tax_table.csv and come from the gazettes."""

import pandas as pd
import pytest

from src.features import tax

FAKE = pd.DataFrame(
    [
        # fuel, age_min, age_max, unit, band_min, band_max, rate, gazette, page, status
        ("petrol", 0, 1, "cc", 0, 1000, 100, "TEST", 1, "verified"),
        ("petrol", 0, 1, "cc", 1000, 1500, 200, "TEST", 1, "verified"),
        ("petrol", 1, 3, "cc", 0, 1000, 110, "TEST", 1, "verified"),
        ("petrol", 1, 3, "cc", 1000, 1500, 220, "TEST", 1, "verified"),
        ("hybrid", 1, 3, "cc", 1000, 1500, 150, "TEST", 2, "verified"),
        ("hybrid", 1, 3, "cc", 1000, 1500, 999, "TEST", 2, "needs_check"),
        ("petrol", 1, 3, "cc", 1500, 1800, None, "TEST", 2, "needs_check"),
    ],
    columns=tax.TABLE_COLUMNS,
)


def test_excise_band_lookup():
    assert tax.excise_estimate("petrol", 2, 1300, None, FAKE) == 220 * 1300


def test_excise_band_edges_exclusive_min_inclusive_max():
    # gazette wording: "exceeding 1,000 cc but not exceeding 1,500 cc"
    assert tax.excise_estimate("petrol", 2, 1000, None, FAKE) == 110 * 1000
    assert tax.excise_estimate("petrol", 2, 1001, None, FAKE) == 220 * 1001
    assert tax.excise_estimate("petrol", 1, 1500, None, FAKE) == 200 * 1500  # age 1 -> "not more than one year"


def test_excise_needs_check_is_none():
    assert tax.excise_estimate("petrol", 2, 1600, None, FAKE) is None


def test_needs_check_rows_are_ignored_when_a_verified_row_exists():
    assert tax.excise_estimate("hybrid", 2, 1500, None, FAKE) == 150 * 1500


def test_excise_missing_capacity_or_unknown_fuel_is_none():
    assert tax.excise_estimate("petrol", 2, None, None, FAKE) is None
    assert tax.excise_estimate("diesel", 2, 1300, None, FAKE) is None


def test_excise_rate_factor_scales():
    assert tax.excise_estimate("petrol", 2, 1300, None, FAKE, rate_factor=1.5) == pytest.approx(1.5 * 220 * 1300)


def test_two_matching_rules_take_the_higher():
    two = pd.concat([FAKE, FAKE.iloc[[3]].assign(rate_lkr_per_unit=250)], ignore_index=True)
    assert tax.excise_estimate("petrol", 2, 1300, None, two) == 250 * 1300


def test_empty_table_gives_none():
    assert tax.excise_estimate("petrol", 2, 1300, None, FAKE.iloc[0:0]) is None


def test_load_tax_table_has_columns():
    assert list(tax.load_tax_table().columns) == tax.TABLE_COLUMNS
