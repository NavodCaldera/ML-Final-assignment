"""Tests for the DCS paddy parser (src/data/fetch_dcs.py).

The workbook tests read the raw files committed in data/raw/dcs, so they run offline.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import DCS_FILES, DISTRICT_NAMES, RAW_DCS_DIR
from src.data.fetch_dcs import apply_irrigation_rule, canonical_area, label_to_year, read_dcs_workbook, to_number


def test_district_spellings_map_to_one_name():
    for label in ["KILLINOCHCHI", "KILINOCHCHI", "KILINOCHCHIYA"]:
        assert canonical_area(label) == ("Kilinochchi", "district")
    assert canonical_area("MULLATIVU") == ("Mullaitivu", "district")
    assert canonical_area("NUWARA ELIYA") == ("Nuwara Eliya", "district")
    assert canonical_area("MAHAWELI  'H'") == ("Mahaweli H", "irrigation_scheme")
    assert canonical_area("SRI LANKA") == ("Sri Lanka", "national")


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError):
        canonical_area("ATLANTIS")


def test_season_year_is_the_harvest_year():
    assert label_to_year("2019/2020", "Maha") == 2020
    assert label_to_year(2003.0, "Yala") == 2003
    assert label_to_year("2020", "Yala") == 2020


def test_missing_markers_and_numbers():
    assert np.isnan(to_number("-"))
    assert np.isnan(to_number(None))
    assert to_number("1,234") == 1234.0
    assert to_number(5) == 5.0
    with pytest.raises(ValueError):
        to_number("abc")


def test_irrigation_rule():
    df = pd.DataFrame(
        {
            "sown_extent_ha": [100.0, 100.0, 100.0],
            "sown_major_ha": [60.0, np.nan, 50.0],
            "sown_minor_ha": [np.nan, np.nan, 10.0],
            "sown_rainfed_ha": [40.0, np.nan, 10.0],
        }
    )
    out = apply_irrigation_rule(df)
    # row 0: a "-" inside an existing breakdown means nil
    assert out.loc[0, "sown_minor_ha"] == 0 and out.loc[0, "irrigation_split_ok"]
    # row 1: no breakdown at all -> stays missing
    assert out.loc[1, ["sown_major_ha", "sown_minor_ha", "sown_rainfed_ha"]].isna().all()
    assert not out.loc[1, "irrigation_split_ok"]
    # row 2: parts add up to 70, not 100 -> breakdown is not trusted
    assert not out.loc[2, "irrigation_split_ok"] and np.isnan(out.loc[2, "sown_major_ha"])


@pytest.mark.parametrize("key", list(DCS_FILES))
def test_each_raw_workbook_parses(key):
    variable, season = key
    table, notes = read_dcs_workbook(RAW_DCS_DIR / f"{DCS_FILES[key]}.xlsx", variable, season)
    districts = table[table["area_type"] == "district"]
    assert set(districts["district"]) == set(DISTRICT_NAMES)
    years = sorted(table["season_year"].unique())
    assert years[0] == 1979
    assert years == list(range(years[0], years[-1] + 1))  # consecutive seasons: no gaps, no duplicates
    assert any("Mahaweli" in n for n in notes)  # the footnote about the reporting change is found
