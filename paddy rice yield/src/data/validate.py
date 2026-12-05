"""Sanity checks for the parsed DCS table and (later) the final dataset.

Two kinds of result:
    errors    - the data is broken (duplicate keys, missing districts, wrong columns). The run fails.
    warnings  - values that look unusual (e.g. a yield outside 1,000-7,000 kg/ha). They are printed so a person can
                look at them, but they are NOT dropped or changed: an unusual value can be real (a drought, a flood,
                a war year), and silently deleting it would bias the model.

Run from the project root:
    python -m src.data.validate
"""

from __future__ import annotations

import sys

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DISTRICT_NAMES,
    ID_COLUMNS,
    MODEL_START_YEAR,
    NUMERIC_FEATURES,
    PIPELINE_FEATURES,
    POST_HARVEST_COLUMNS,
    TARGET,
)
from src.data.build_dataset import production_reliability

YIELD_RANGE_KG_HA = (1000.0, 7000.0)  # plausible paddy yields in Sri Lanka; outside this range = check by hand


def check_dcs(dcs: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Checks on data/interim/dcs_paddy.csv. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    keys = ["district", "area_type", "season", "season_year"]

    # 1. One row per area, season and year.
    n_dupes = int(dcs.duplicated(keys).sum())
    if n_dupes:
        errors.append(f"{n_dupes} duplicate area-season-year rows")

    districts = dcs[dcs["area_type"] == "district"]

    # 2. All 25 districts present, and nothing else labelled as a district.
    found, expected = set(districts["district"]), set(DISTRICT_NAMES)
    if found != expected:
        errors.append(f"district names differ: missing {expected - found}, extra {found - expected}")

    # 3. Yield range (flag only).
    lo, hi = YIELD_RANGE_KG_HA
    odd = districts[(districts["yield_kg_per_ha"] < lo) | (districts["yield_kg_per_ha"] > hi)]
    for _, r in odd.iterrows():
        warnings.append(f"yield outside {lo:.0f}-{hi:.0f}: {r['district']} {r['season']} {r['season_label']} "
                        f"= {r['yield_kg_per_ha']:.0f} kg/ha")  # fmt: skip

    # 4. Harvested extent should not exceed sown extent (small rounding allowed).
    over = districts[districts["harvested_extent_ha"] > 1.02 * districts["sown_extent_ha"]]
    for _, r in over.iterrows():
        warnings.append(f"harvested > sown: {r['district']} {r['season']} {r['season_label']} "
                        f"({r['harvested_extent_ha']:.0f} > {r['sown_extent_ha']:.0f} ha)")  # fmt: skip

    # 5. Production should match NET harvested extent x yield (about 0.88 x the gross extent in the tables). Whole
    #    Maha seasons whose district figures belong to other districts are reported, using the same rule as the
    #    production_reliable column. Production is kept as published and is never a model feature.
    has_production = districts["production_mt"] > 0
    bad = has_production & ~production_reliability(districts)
    season = [districts["season"], districts["season_year"]]
    bad_per_season = bad.groupby(season).sum()
    whole = bad_per_season[(bad_per_season > 0) & (bad_per_season == has_production.groupby(season).sum())]
    seasons = ", ".join(f"{s} {y}" for s, y in whole.index)
    warnings.append(f"production_mt does not match harvested x yield in {int(bad.sum())} of "
                    f"{int(has_production.sum())} district rows: {len(whole)} whole seasons ({seasons}) and "
                    f"{int(bad.sum() - whole.sum())} other rows (flagged as production_reliable = False, kept as "
                    f"published)")  # fmt: skip

    # 6. Districts + separately reported scheme areas should add up to the national sown extent.
    sown = dcs.pivot_table(index=["season", "season_year"], columns="area_type", values="sown_extent_ha", aggfunc="sum")
    parts = sown.get("district", 0) + sown.get("irrigation_scheme", 0)
    gap = (parts - sown["national"]).abs() / sown["national"]
    bad = gap[gap > 0.01]
    for (season, year), g in bad.items():
        warnings.append(f"districts + schemes differ from the national sown extent by {g:.1%} in {season} {year} "
                        f"(national total includes districts without a published figure)")  # fmt: skip
    return errors, warnings


def check_dataset(ds: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Checks on the final dataset (data/processed/paddy_district_season.csv). Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Columns: everything the models need must exist (rain_anomaly_pct is added later, inside the pipeline).
    needed = ID_COLUMNS + [TARGET] + CATEGORICAL_FEATURES + NUMERIC_FEATURES + POST_HARVEST_COLUMNS
    missing_cols = sorted(set(needed) - set(ds.columns))
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")
        return errors, warnings

    # 2. Leakage guard: post-harvest columns and the target must never be features.
    features = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + PIPELINE_FEATURES)
    leaks = features & set(POST_HARVEST_COLUMNS + [TARGET])
    if leaks:
        errors.append(f"post-harvest or target columns used as features: {sorted(leaks)}")

    # 3. One row per district, season and year; all 25 districts.
    if ds.duplicated(ID_COLUMNS).any():
        errors.append(f"{int(ds.duplicated(ID_COLUMNS).sum())} duplicate district-season-year rows")
    if set(ds["district"]) != set(DISTRICT_NAMES):
        errors.append("district names differ from src.config.DISTRICT_NAMES")

    # 4. Target range (flag only).
    lo, hi = YIELD_RANGE_KG_HA
    odd = ds[(ds[TARGET] < lo) | (ds[TARGET] > hi)]
    if len(odd):
        warnings.append(f"{len(odd)} yields outside {lo:.0f}-{hi:.0f} kg/ha (kept)")

    # 5. Lag features really are last year's value: recompute them independently and compare.
    prev = ds[ID_COLUMNS + [TARGET]].copy()
    prev["season_year"] += 1
    joined = ds.merge(prev.rename(columns={TARGET: "_expected"}), on=ID_COLUMNS, how="left")
    mismatch = ~((joined["prev_same_season_yield"] == joined["_expected"])
                 | (joined["prev_same_season_yield"].isna() & joined["_expected"].isna()))  # fmt: skip
    if mismatch.any():
        errors.append(f"prev_same_season_yield is not last year's yield in {int(mismatch.sum())} rows")

    # 6. Shares are proportions.
    for col in ["share_major_irrigation", "share_minor_irrigation", "share_rainfed"]:
        bad = ds[col].dropna()
        if ((bad < -1e-6) | (bad > 1 + 1e-6)).any():
            errors.append(f"{col} has values outside 0-1")

    # 7. Weather aggregates exist only for complete 6-month windows.
    if "weather_months" in ds.columns:
        incomplete = ds["weather_months"].fillna(0) < 6
        if ds.loc[incomplete, "rain_total_mm"].notna().any():
            errors.append("weather aggregates present for an incomplete season window")
        model_rows = ds[(ds["season_year"] >= MODEL_START_YEAR) & ds[TARGET].notna()]
        n_missing_weather = int(model_rows["rain_total_mm"].isna().sum())
        if n_missing_weather:
            warnings.append(f"{n_missing_weather} modelling rows have no weather")
    return errors, warnings


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Number and share of missing values per column."""
    n = df.isna().sum()
    return pd.DataFrame({"missing": n, "share": (n / len(df)).round(3)})


def report(errors: list[str], warnings: list[str], title: str) -> None:
    print(f"\n=== {title}: {len(errors)} errors, {len(warnings)} warnings ===")
    for e in errors:
        print("ERROR  ", e)
    for w in warnings:
        print("warning", w)


def main() -> int:
    from src.data.fetch_dcs import DCS_INTERIM_PATH  # local import: keeps this module light for the tests

    dcs = pd.read_csv(DCS_INTERIM_PATH)
    errors, warnings = check_dcs(dcs)
    report(errors, warnings, "DCS paddy table")
    districts = dcs[dcs["area_type"] == "district"]
    print("\nMissing values (district rows):")
    print(missing_summary(districts).to_string())

    if DATASET_PATH.exists():
        ds_errors, ds_warnings = check_dataset(pd.read_csv(DATASET_PATH))
        report(ds_errors, ds_warnings, "Final dataset")
        errors += ds_errors
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
