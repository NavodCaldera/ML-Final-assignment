"""Download and parse the Department of Census and Statistics (DCS) paddy statistics.

Source page: https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics

DCS publishes eight Excel workbooks (sown extent, harvested extent, average yield, production, each for Maha and
Yala). Each workbook has one row per district and one block of columns per season. From 1983/84 the sown extent,
harvested extent and yield workbooks split each season into four columns: Major irrigation, Minor irrigation,
Rainfed and Total. The production workbooks have one column per season.

Units, as printed in the title row of each workbook (checked in code below):
    average yield     kg per hectare
    sown / harvested  hectares
    production        '000 metric tonnes  -> converted here to tonnes

Output: data/interim/dcs_paddy.csv, one row per area x season x season_year (areas = 25 districts, the two
irrigation-scheme areas DCS reported separately in some years, the national total, and "highland paddy").

Run from the project root:
    python -m src.data.fetch_dcs            # downloads missing files, then parses
    python -m src.data.fetch_dcs --force    # downloads again even if the files exist
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import (
    DCS_BASE_URL,
    DCS_FILES,
    DISTRICT_ALIASES,
    DISTRICT_NAMES,
    HTTP_USER_AGENT,
    INTERIM_DIR,
    NON_DISTRICT_UNITS,
    RAW_DCS_DIR,
)

DCS_INTERIM_PATH = INTERIM_DIR / "dcs_paddy.csv"

# Text that must appear in each workbook's title row. If DCS ever changes the units, parsing stops instead of
# silently mixing units.
EXPECTED_UNIT_TEXT = {
    "yield_kg_per_ha": "kg per hectare",
    "sown_extent_ha": "hectares",
    "harvested_extent_ha": "hectares",
    "production_mt": "'000 mt",
}

# Cells DCS uses for "no figure". In a Total column this means the figure is not available (e.g. Northern
# districts during the war years). Inside an irrigation breakdown it means nil, which is handled later in
# apply_irrigation_rule.
MISSING_MARKERS = {"", "-", "–", "—", "..", "n.a.", "na", "nan"}

COMPONENTS = ("major", "minor", "rainfed", "total")


# ----------------------------------------------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------------------------------------------
def download_dcs_files(force: bool = False) -> list[dict]:
    """Download the eight workbooks into data/raw/dcs/ and write a manifest with a SHA-256 hash of each file.

    Files that already exist are kept (the raw files are committed to the repo, so the dataset can be rebuilt even
    if the website changes). The hash in the manifest shows exactly which version of each file was used.
    """
    RAW_DCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (variable, season), name in DCS_FILES.items():
        path = RAW_DCS_DIR / f"{name}.xlsx"
        url = DCS_BASE_URL + name
        if force or not path.exists():
            response = requests.get(url, headers={"User-Agent": HTTP_USER_AGENT}, timeout=120)
            response.raise_for_status()
            if not response.content.startswith(b"PK"):  # .xlsx files are ZIP archives, which start with "PK"
                raise ValueError(f"{url} did not return an Excel file")
            path.write_bytes(response.content)
            retrieved = datetime.now(UTC).isoformat(timespec="seconds")
            time.sleep(1.0)  # be polite to the government server
        else:
            retrieved = None
        manifest.append(
            {
                "variable": variable,
                "season": season,
                "file": path.name,
                "url": url,
                "retrieved_at_utc": retrieved,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest_path = RAW_DCS_DIR / "manifest.json"
    # Keep the original retrieval time when a file was not downloaded again in this run.
    if manifest_path.exists():
        old = {m["file"]: m for m in json.loads(manifest_path.read_text(encoding="utf-8"))}
        for m in manifest:
            if m["retrieved_at_utc"] is None and m["file"] in old:
                m["retrieved_at_utc"] = old[m["file"]].get("retrieved_at_utc")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ----------------------------------------------------------------------------------------------------------------
# Small parsing helpers
# ----------------------------------------------------------------------------------------------------------------
def normalise_label(text: object) -> str:
    """Upper-case and keep only letters, so "MAHAWELI  'H'", "MAHAWELI'H'" and "Mahaweli H" all become "MAHAWELIH"."""
    return re.sub(r"[^A-Z]", "", str(text).upper())


_CANONICAL = {normalise_label(name): name for name in DISTRICT_NAMES}


def canonical_area(label: object) -> tuple[str, str]:
    """Map a row label from a DCS table to (area name, area type).

    Raises ValueError for a label we do not recognise, so a new or misspelled row can never slip into the data.
    """
    key = normalise_label(label)
    if key in _CANONICAL:
        return _CANONICAL[key], "district"
    if key in DISTRICT_ALIASES:
        return DISTRICT_ALIASES[key], "district"
    if key in NON_DISTRICT_UNITS:
        name = NON_DISTRICT_UNITS[key]
        area_type = {"Sri Lanka": "national", "Highland paddy": "other"}.get(name, "irrigation_scheme")
        return name, area_type
    raise ValueError(f"Unknown row label in DCS table: {label!r}")


def to_number(cell: object) -> float:
    """Convert one table cell to a float; DCS 'no figure' markers become NaN. Unexpected text raises an error."""
    if cell is None:
        return np.nan
    if isinstance(cell, (int, float, np.integer, np.floating)):
        return float(cell)
    text = str(cell).strip().replace(",", "")
    if text.lower() in MISSING_MARKERS:
        return np.nan
    return float(text)


def label_to_year(label: object, season: str) -> int:
    """Harvest year from a season header: Maha '2019/2020' -> 2020 (second year), Yala '2020' or 2020.0 -> 2020."""
    text = str(label).strip()
    if season == "Maha":
        return int(text.split("/")[-1])
    return int(float(text))


def season_label(season: str, season_year: int) -> str:
    """Readable label in DCS style: Maha 2020 -> '2019/2020', Yala 2020 -> '2020'."""
    return f"{season_year - 1}/{season_year}" if season == "Maha" else str(season_year)


# ----------------------------------------------------------------------------------------------------------------
# Read one workbook
# ----------------------------------------------------------------------------------------------------------------
def read_dcs_workbook(path: Path, variable: str, season: str) -> tuple[pd.DataFrame, list[str]]:
    """Read one DCS workbook into long format.

    Returns (table, notes) where table has columns
        district, area_type, season, season_year, component, value
    and notes holds the footnote text found under the table.

    The layout is found from the content rather than fixed cell positions, because the header sits on row 2 in
    most files but row 1 in one, and the names are in column B in most files but column A in one.
    """
    raw = pd.read_excel(path, header=None, dtype=object)
    upper = raw.map(lambda v: str(v).strip().upper() if pd.notna(v) else "")

    # 1. Header row = the row with a cell reading "DISTRICT"; names are in that column.
    header_rows = [i for i in range(len(upper)) if (upper.iloc[i] == "DISTRICT").any()]
    if not header_rows:
        raise ValueError(f"{path.name}: no 'DISTRICT' header found")
    hdr = header_rows[0]
    name_col = int(np.flatnonzero(upper.iloc[hdr].to_numpy() == "DISTRICT")[0])

    # 2. Check the units in the title rows above the header.
    title = " ".join(upper.iloc[:hdr].to_numpy().ravel()).lower()
    if EXPECTED_UNIT_TEXT[variable] not in title:
        raise ValueError(f"{path.name}: expected unit text {EXPECTED_UNIT_TEXT[variable]!r} in title {title!r}")

    # 3. Does the file split each season into Major / Minor / Rainfed / Total columns?
    sub_header = upper.iloc[hdr + 1].str.lower()
    has_components = sub_header.isin(COMPONENTS).any()
    first_data_row = hdr + 2 if has_components else hdr + 1

    # 4. Season blocks: a block starts at every non-empty cell of the header row.
    block_starts = [c for c in range(name_col + 1, raw.shape[1]) if upper.iat[hdr, c] != ""]
    labels = [raw.iat[hdr, c] for c in block_starts]

    # Season years come from the header labels, checked against their position: the workbooks list consecutive
    # seasons, so the year must go up by one per block. Two headers contain typos ("2000/2021" for 2020/2021,
    # "198" for 1980); the position rule catches and fixes them, and anything bigger stops the run.
    first_year = label_to_year(labels[0], season)
    years = []
    for i, lab in enumerate(labels):
        expected = first_year + i
        try:
            parsed = label_to_year(lab, season)
        except ValueError:
            parsed = None
        if parsed != expected:
            print(f"  note: {path.name}: header {lab!r} read as {expected} (by position)")
        elif season == "Maha" and not str(lab).strip().startswith(str(expected - 1)):
            print(f"  note: {path.name}: header {lab!r} has a typo in its first year; harvest year {expected} is used")
        years.append(expected)
    if label_to_year(labels[-1], season) != years[-1]:
        raise ValueError(f"{path.name}: last season header {labels[-1]!r} does not match its position")
    n_fixed = sum(1 for lab, y in zip(labels, years, strict=True) if str(y) not in str(lab))
    if n_fixed > 2:
        raise ValueError(f"{path.name}: {n_fixed} season headers disagree with their position")

    # Column -> (season_year, component)
    col_map: dict[int, tuple[int, str]] = {}
    for b, start in enumerate(block_starts):
        end = block_starts[b + 1] if b + 1 < len(block_starts) else raw.shape[1]
        for c in range(start, end):
            comp = sub_header.iat[c] if has_components else "total"
            if comp in COMPONENTS:
                col_map[c] = (years[b], comp)
    if has_components and len(col_map) != 4 * len(block_starts):
        raise ValueError(f"{path.name}: expected 4 columns per season, found {len(col_map)} for {len(block_starts)}")

    # 5. Data rows (stop at blank names; footnotes start with "After ...").
    records, notes = [], []
    for r in range(first_data_row, raw.shape[0]):
        label = raw.iat[r, name_col]
        if pd.isna(label) or str(label).strip() == "":
            continue
        if str(label).strip().lower().startswith("after"):
            notes.append(str(label).strip())
            continue
        area, area_type = canonical_area(label)
        for c, (year, comp) in col_map.items():
            records.append((area, area_type, season, year, comp, to_number(raw.iat[r, c])))
    # Footnotes can also sit in another column of the rows under the table.
    for r in range(first_data_row, raw.shape[0]):
        for v in raw.iloc[r].dropna():
            if isinstance(v, str) and v.strip().lower().startswith("after") and v.strip() not in notes:
                notes.append(v.strip())

    table = pd.DataFrame(records, columns=["district", "area_type", "season", "season_year", "component", "value"])
    if variable == "production_mt":
        table["value"] = table["value"] * 1000.0  # '000 tonnes -> tonnes
    return table, notes


# ----------------------------------------------------------------------------------------------------------------
# Build the tidy table
# ----------------------------------------------------------------------------------------------------------------
def apply_irrigation_rule(df: pd.DataFrame, tolerance: float = 0.02) -> pd.DataFrame:
    """Turn the Major / Minor / Rainfed sown-extent columns into usable numbers.

    In DCS tables a "-" inside a row that does have an irrigation breakdown means nil (e.g. Colombo has no major
    irrigation schemes), while a row with no breakdown at all means "not available" (all seasons before 1983/84).
    So: if at least one component is present, missing components become 0. The breakdown is kept only when the
    three parts add up to the Total within `tolerance`; otherwise all three become NaN and irrigation_split_ok is
    False. On this data 99% of rows match within 0.03%.
    """
    parts = ["sown_major_ha", "sown_minor_ha", "sown_rainfed_ha"]
    out = df.copy()
    has_breakdown = out[parts].notna().any(axis=1) & out["sown_extent_ha"].notna()

    # "-" inside an existing breakdown = nil
    out.loc[has_breakdown, parts] = out.loc[has_breakdown, parts].fillna(0.0)

    # keep the breakdown only if the parts add up to the total
    gap = (out[parts].sum(axis=1) - out["sown_extent_ha"]).abs()
    ok = has_breakdown & (gap <= tolerance * out["sown_extent_ha"])
    out.loc[~ok, parts] = np.nan
    out["irrigation_split_ok"] = ok
    return out


def add_reporting_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add scheme_areas_in_district (1/0) for each season.

    Until Maha 2017/18 (and in every Yala up to 2018) DCS reported the Udawalawe and Mahaweli System H irrigation
    areas as separate rows, so the district figures EXCLUDE those areas. From Maha 2018/19 and Yala 2019 (and also
    in the one-off Maha 2010/11 table) the separate rows are empty and the districts include them; the workbook
    footnote says the same. The flag is read from the data: 1 when neither scheme row has a sown extent.
    """
    schemes = df[df["area_type"] == "irrigation_scheme"]
    reported = schemes.groupby(["season", "season_year"])["sown_extent_ha"].apply(lambda s: s.notna().any())
    flag = (~reported).astype(int).rename("scheme_areas_in_district").reset_index()
    out = df.merge(flag, on=["season", "season_year"], how="left")
    out["scheme_areas_in_district"] = out["scheme_areas_in_district"].fillna(1).astype(int)
    return out


def build_dcs_table(raw_dir: Path = RAW_DCS_DIR) -> tuple[pd.DataFrame, list[str]]:
    """Parse all eight workbooks and combine them into one tidy table (one row per area x season x year)."""
    long_parts, all_notes = [], []
    for (variable, season), name in DCS_FILES.items():
        table, notes = read_dcs_workbook(raw_dir / f"{name}.xlsx", variable, season)
        table["variable"] = variable
        long_parts.append(table)
        all_notes.extend(f"{name}: {n}" for n in notes)
    long = pd.concat(long_parts, ignore_index=True)

    # Column name for each (variable, component) pair that we keep. Yield and harvested extent are also split by
    # irrigation type in the files, but only their totals are kept: yield by irrigation type is part of the target,
    # and harvested extent is only known after harvest.
    def column_name(row: pd.Series) -> str | None:
        if row["component"] == "total":
            return row["variable"]
        if row["variable"] == "sown_extent_ha":
            return f"sown_{row['component']}_ha"
        return None

    long["column"] = long.apply(column_name, axis=1)
    long = long.dropna(subset=["column"])
    keys = ["district", "area_type", "season", "season_year"]
    if long.duplicated(keys + ["column"]).any():
        dupes = long[long.duplicated(keys + ["column"], keep=False)].head()
        raise ValueError(f"Duplicate cells after parsing:\n{dupes}")
    # long -> wide: one row per area x season x year, one column per variable
    wide = long.set_index(keys + ["column"])["value"].unstack("column").reset_index()
    wide.columns.name = None

    wide = apply_irrigation_rule(wide)
    wide = add_reporting_flag(wide)
    wide["season_label"] = [season_label(s, y) for s, y in zip(wide["season"], wide["season_year"], strict=True)]

    # A yield of 0 kg/ha appears in 21 war-year rows (1985-1994, Northern and Eastern districts), most of which
    # still have a positive production figure (e.g. Ampara Yala 1990: 37,270 ha harvested, 125,100 t produced).
    # So this 0 is a "not reported" code, not a real yield. It becomes NaN (missing) - not estimated - and
    # yield_zero_in_source keeps a record of which rows were changed.
    wide["yield_zero_in_source"] = wide["yield_kg_per_ha"].eq(0)
    wide.loc[wide["yield_zero_in_source"], "yield_kg_per_ha"] = np.nan

    # Drop area-season rows that have no figure at all (e.g. war years where every cell is "-").
    value_cols = ["sown_extent_ha", "harvested_extent_ha", "yield_kg_per_ha", "production_mt"]
    wide = wide.dropna(subset=value_cols, how="all")

    order = ["district", "area_type", "season", "season_year", "season_label", "sown_extent_ha", "sown_major_ha",
             "sown_minor_ha", "sown_rainfed_ha", "irrigation_split_ok", "harvested_extent_ha", "yield_kg_per_ha",
             "yield_zero_in_source", "production_mt", "scheme_areas_in_district"]  # fmt: skip
    # Districts first, then scheme areas, other, national total.
    type_rank = wide["area_type"].map({"district": 0, "irrigation_scheme": 1, "other": 2, "national": 3})
    wide = wide.assign(_rank=type_rank).sort_values(["_rank", "district", "season", "season_year"])
    return wide[order].reset_index(drop=True), sorted(set(all_notes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download the workbooks again")
    args = parser.parse_args()

    manifest = download_dcs_files(force=args.force)
    print(f"DCS workbooks ready: {len(manifest)} files in {RAW_DCS_DIR.relative_to(RAW_DCS_DIR.parents[2])}")
    table, notes = build_dcs_table()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(DCS_INTERIM_PATH, index=False)

    districts = table[table["area_type"] == "district"]
    print(f"Wrote {DCS_INTERIM_PATH.name}: {len(table)} rows ({len(districts)} district rows, "
          f"{districts['district'].nunique()} districts)")  # fmt: skip
    for season, grp in districts.groupby("season"):
        print(f"  {season}: season_year {grp['season_year'].min()}-{grp['season_year'].max()}, "
              f"{grp['yield_kg_per_ha'].notna().sum()} rows with a yield")  # fmt: skip
    print("Footnotes found:")
    for n in notes:
        print("  -", n)


if __name__ == "__main__":
    main()
