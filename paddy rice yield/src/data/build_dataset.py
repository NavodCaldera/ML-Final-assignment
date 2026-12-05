"""Build the final district x season dataset (the one published on Kaggle / Hugging Face).

Inputs
    data/interim/dcs_paddy.csv          from src.data.fetch_dcs     (DCS paddy statistics)
    data/interim/weather_seasonal.csv   from src.data.fetch_weather (NASA POWER, aggregated per season)
Output
    data/processed/paddy_district_season.csv   one row per district x season x season_year (a complete panel:
                                               seasons without DCS figures are kept as rows with missing values)

What a feature may use (to avoid leakage): only information available by the end of the season, before the
official yield is published:
    - sown extent and its irrigation mix (known at planting)
    - the season's weather (observed during the season)
    - yields of EARLIER seasons
harvested_extent_ha and production_mt are only known after harvest: they stay in the CSV for transparency but
are never model features (src.config.POST_HARVEST_COLUMNS). Nor is production_reliable, a QA flag on
production_mt (see production_reliability).

Run from the project root:
    python -m src.data.build_dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASET_PATH, DISTRICT_NAMES, DISTRICTS, INTERIM_DIR, PROCESSED_DIR, SEASONS

DCS_PATH = INTERIM_DIR / "dcs_paddy.csv"
WEATHER_PATH = INTERIM_DIR / "weather_seasonal.csv"

# Seasons hit by the 2021 agrochemical import ban and the fertilizer shortage that followed it. Source: FAO GIEWS
# country briefs for Sri Lanka:
#   03-Mar-2022: 2021 paddy output "above-average" (so Yala 2021 was NOT hit); shortages of agricultural chemicals
#                reduced yields of the 2022 main Maha crop (= Maha 2021/22).
#   27-Sep-2022: "Between May and November 2021, an import ban on agrochemicals was in place"; after it was lifted,
#                "a severe shortage and high prices of agrochemicals" cut 2022 paddy output by about 40 percent
#                (Maha 2021/22 and Yala 2022).
#   16-Jun-2023: yields of the 2022/23 Maha crop "mainly affected by the inadequate availability of fertilizers".
# The flag is for analysis only. It is 1 only in the test years, so no model could learn its effect from the
# training data, and it is not a model feature.
FERTILIZER_POLICY_SHOCK_SEASONS = {("Maha", 2022), ("Yala", 2022), ("Maha", 2023)}

WEATHER_KEYS = ["district", "season", "season_year"]


def load_dcs_districts(path=DCS_PATH) -> pd.DataFrame:
    """District rows of the parsed DCS table (scheme areas and the national total are left out)."""
    dcs = pd.read_csv(path)
    return dcs[dcs["area_type"] == "district"].drop(columns=["area_type"])


def complete_panel(dcs: pd.DataFrame) -> pd.DataFrame:
    """Every district x season x year in the DCS range, so missing seasons are explicit rows.

    This matters for the lag features: with a complete panel, "the previous row of the same district and
    season" is always last year, even when some years have no figures (e.g. Northern districts in war years).
    """
    frames = []
    for season in SEASONS:
        years = dcs.loc[dcs["season"] == season, "season_year"]
        grid = pd.MultiIndex.from_product(
            [DISTRICT_NAMES, [season], range(int(years.min()), int(years.max()) + 1)],
            names=["district", "season", "season_year"],
        )
        frames.append(grid.to_frame(index=False))
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.merge(dcs, on=["district", "season", "season_year"], how="left")
    # Rows that DCS does not report at all get the season-level information that is still known.
    labels = panel.apply(lambda r: f"{r.season_year - 1}/{r.season_year}" if r.season == "Maha" else str(r.season_year),
                         axis=1)  # fmt: skip
    panel["season_label"] = panel["season_label"].fillna(labels)
    # The reporting flag is the same for every district in a season, so copy it to the rows DCS left out.
    flag = panel.groupby(["season", "season_year"])["scheme_areas_in_district"].transform("max")
    panel["scheme_areas_in_district"] = flag.astype(int)
    for col in ["irrigation_split_ok", "yield_zero_in_source"]:
        panel[col] = panel[col].astype("boolean").fillna(False).astype(bool)
    return panel


def chronological_index(season: pd.Series, season_year: pd.Series) -> pd.Series:
    """Position of a season on one time line: Maha (harvested early in the year) comes before Yala of that year.

    Maha 2020 -> 4040, Yala 2020 -> 4041, Maha 2021 -> 4042 ... so the previous season is always index - 1.
    """
    return 2 * season_year + (season == "Yala").astype(int)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Yields and sown extent of EARLIER seasons of the same district (shift(1) never looks at the current row)."""
    out = df.sort_values(["district", "season", "season_year"]).copy()
    same = out.groupby(["district", "season"])

    out["prev_same_season_yield"] = same["yield_kg_per_ha"].shift(1)
    # mean of the last three same-season yields (t-1, t-2, t-3); one available value is enough
    out["rolling3_same_season_yield"] = same["yield_kg_per_ha"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    # Farmers sow less when reservoirs are low, so the change in sown extent is an early signal of a poor season.
    prev_sown = same["sown_extent_ha"].shift(1)
    out["sown_change_ratio"] = out["sown_extent_ha"] / prev_sown

    # Previous season on the time line (for Maha: last Yala; for Yala: the Maha harvested earlier that year).
    out["_t"] = chronological_index(out["season"], out["season_year"])
    out = out.sort_values(["district", "_t"])
    if (out.groupby("district")["_t"].diff().dropna() != 1).any():
        raise ValueError("panel has gaps in the season time line; prev_season_yield would be wrong")
    out["prev_season_yield"] = out.groupby("district")["yield_kg_per_ha"].shift(1)
    return out.drop(columns="_t")


def add_planting_features(df: pd.DataFrame) -> pd.DataFrame:
    """Irrigation shares and log sown extent (all known at planting time)."""
    out = df.copy()
    out["log_sown_extent"] = np.log1p(out["sown_extent_ha"])
    for part in ["major", "minor", "rainfed"]:
        name = "share_rainfed" if part == "rainfed" else f"share_{part}_irrigation"
        out[name] = out[f"sown_{part}_ha"] / out["sown_extent_ha"]
    return out


def add_static_info(df: pd.DataFrame) -> pd.DataFrame:
    """Province and agro-climatic zone of each district (from src.config), plus the fertilizer-shock flag."""
    out = df.copy()
    out["province"] = out["district"].map(lambda d: DISTRICTS[d]["province"])
    out["agro_zone"] = out["district"].map(lambda d: DISTRICTS[d]["agro_zone"])
    keys = list(zip(out["season"], out["season_year"], strict=True))
    out["fertilizer_policy_shock"] = [int(k in FERTILIZER_POLICY_SHOCK_SEASONS) for k in keys]
    return out


def merge_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the season's weather. Seasons before the weather record starts keep missing weather values."""
    dupes = weather.duplicated(WEATHER_KEYS)
    if dupes.any():
        raise ValueError(f"{int(dupes.sum())} duplicate rows in the seasonal weather table")
    return df.merge(weather, on=WEATHER_KEYS, how="left")


# production_mt / (gross harvested extent x yield) for a value that belongs to its district: about 0.88 in most
# districts and about 0.56 in Nuwara Eliya (see production_reliability).
PRODUCTION_RATIO_RANGE = (0.5, 1.2)
MAX_MISMATCH_SHARE = 0.2


def production_reliability(df: pd.DataFrame) -> pd.Series:
    """True where production_mt can be trusted for that district and season. A QA flag, never a model feature.

    DCS computes production from the NET harvested extent, while its tables give GROSS extents, so production /
    (harvested x yield) is about 0.88 in most districts and about 0.56 in Nuwara Eliya (probably because its
    terraced fields lose more area to bunds). But in 22 Maha seasons (1978/79-1982/83 and 2008/09-2024/25) most
    values in the DCS production workbook match the harvested x yield of a DIFFERENT district: sorted by size, the
    published and expected figures agree as closely as in other seasons, so the figures sit against the wrong
    district names in the source.

    A value is therefore reliable only when its own ratio lies in PRODUCTION_RATIO_RANGE AND fewer than
    MAX_MISMATCH_SHARE of the checkable districts in that season fall outside it. A mismatched season fails as a
    whole, because a value that belongs to another district can still match by chance. On this data the mismatched
    seasons have at least 35% of districts outside the range and every other season at most 8%. production_mt is
    kept as published; nothing is relabelled, because the correct order cannot be proved from the tables.
    """
    checkable = (df["production_mt"] > 0) & (df["harvested_extent_ha"] > 0) & (df["yield_kg_per_ha"] > 0)
    ratio = df["production_mt"] / (df["harvested_extent_ha"] * df["yield_kg_per_ha"] / 1000.0)
    lo, hi = PRODUCTION_RATIO_RANGE
    outside = checkable & ~ratio.between(lo, hi)
    season = [df["season"], df["season_year"]]
    n_checkable = checkable.groupby(season).transform("sum").replace(0, np.nan)
    share_outside = outside.groupby(season).transform("sum") / n_checkable
    return (checkable & ~outside & (share_outside < MAX_MISMATCH_SHARE)).astype(bool)


def column_order(df: pd.DataFrame, weather_cols: list[str]) -> list[str]:
    """Readable column order: identifiers, target, planting info, history, weather, flags, post-harvest."""
    first = ["district", "province", "agro_zone", "season", "season_year", "season_label", "yield_kg_per_ha"]
    planting = ["sown_extent_ha", "log_sown_extent", "sown_change_ratio", "sown_major_ha", "sown_minor_ha",
                "sown_rainfed_ha", "share_major_irrigation", "share_minor_irrigation", "share_rainfed"]  # fmt: skip
    history = ["prev_same_season_yield", "prev_season_yield", "rolling3_same_season_yield"]
    flags = ["scheme_areas_in_district", "fertilizer_policy_shock", "irrigation_split_ok", "yield_zero_in_source"]
    post = ["harvested_extent_ha", "production_mt", "production_reliable"]
    cols = first + planting + history + weather_cols + flags + post
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"columns missing from the dataset: {missing}")
    return cols


def build_dataset(dcs: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """All steps, in order. Pure function (no file access) so the tests can call it."""
    panel = complete_panel(dcs)
    panel = add_history_features(panel)
    panel = add_planting_features(panel)
    panel = add_static_info(panel)
    panel = merge_weather(panel, weather)
    panel["production_reliable"] = production_reliability(panel)
    weather_cols = [c for c in weather.columns if c not in WEATHER_KEYS]
    panel = panel[column_order(panel, weather_cols)]

    # Rounding for a tidy CSV (well below measurement precision, so no information is lost).
    ratios = ["sown_change_ratio", "share_major_irrigation", "share_minor_irrigation", "share_rainfed"]
    panel[ratios] = panel[ratios].round(4)
    panel["log_sown_extent"] = panel["log_sown_extent"].round(4)
    panel["rolling3_same_season_yield"] = panel["rolling3_same_season_yield"].round(1)
    float_weather = [c for c in weather_cols if panel[c].dtype.kind == "f"]
    panel[float_weather] = panel[float_weather].round(3)
    return panel.sort_values(["district", "season", "season_year"]).reset_index(drop=True)


def main() -> int:
    from src.data.validate import check_dataset, report  # local import avoids a circular import

    dcs = load_dcs_districts()
    weather = pd.read_csv(WEATHER_PATH)
    dataset = build_dataset(dcs, weather)

    errors, warnings = check_dataset(dataset)
    report(errors, warnings, "Final dataset")
    if errors:
        return 1
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(DATASET_PATH, index=False)
    has_target = dataset["yield_kg_per_ha"].notna()
    print(f"\nWrote {DATASET_PATH.name}: {len(dataset)} rows x {dataset.shape[1]} columns "
          f"({int(has_target.sum())} rows with a yield, {dataset['district'].nunique()} districts, "
          f"season_year {dataset['season_year'].min()}-{dataset['season_year'].max()})")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
