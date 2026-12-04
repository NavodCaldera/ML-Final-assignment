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

from src.config import DISTRICT_NAMES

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

    # 5. DCS computes production = NET harvested extent x average yield, but the tables give GROSS extents (net
    #    excludes bunds and channels), so production / (gross harvested x yield) should sit near 0.88. Rows far
    #    from that are listed as a count only: production is kept as published and is never a model feature.
    both = districts.dropna(subset=["production_mt", "harvested_extent_ha", "yield_kg_per_ha"])
    both = both[both["production_mt"] > 0]
    ratio = both["production_mt"] / (both["harvested_extent_ha"] * both["yield_kg_per_ha"] / 1000.0)
    far = both[(ratio < 0.6) | (ratio > 1.1)]
    warnings.append(f"production / (harvested x yield): median {ratio.median():.3f}, middle 50% "
                    f"{ratio.quantile(0.25):.2f}-{ratio.quantile(0.75):.2f} over {len(both)} rows; "
                    f"{len(far)} rows outside 0.6-1.1 (kept as published)")  # fmt: skip

    # 6. Districts + separately reported scheme areas should add up to the national sown extent.
    sown = dcs.pivot_table(index=["season", "season_year"], columns="area_type", values="sown_extent_ha", aggfunc="sum")
    parts = sown.get("district", 0) + sown.get("irrigation_scheme", 0)
    gap = (parts - sown["national"]).abs() / sown["national"]
    bad = gap[gap > 0.01]
    for (season, year), g in bad.items():
        warnings.append(f"districts + schemes differ from the national sown extent by {g:.1%} in {season} {year} "
                        f"(national total includes districts without a published figure)")  # fmt: skip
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
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
