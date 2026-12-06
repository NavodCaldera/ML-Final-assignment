"""Render DATA_CARD.md from the published dataset, the cleaning summary and the tax table.

Every count and share in the card is computed here from the files, never typed by hand (CLAUDE.md hard rule 1), so
the card stays correct when the dataset is rebuilt. Rerun after every `python -m src.data.build_dataset`.

Run from the project folder:
    python -m src.data.data_card
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import DELAY_S, DETAIL_CAP, MIN_YOM, MODELS, PROJECT_ROOT, REPORTS_DIR, USER_AGENT
from src.data.build_dataset import OUT_CSV, PUBLISHED_COLUMNS, SUMMARY
from src.data.clean import load_specs
from src.features.tax import REFERENCE_AGE_YEARS, load_tax_table

CARD_PATH = PROJECT_ROOT / "DATA_CARD.md"
REPO_URL = "https://github.com/NavodCaldera/ML-Final-assignment"
DATASET_LICENSE = "CC BY-NC-SA 4.0"

_FLAG_NOTE = "UNVERIFIED seller claim: keyword match in the (unpublished) description"

# column -> (meaning, unit, how it was derived)
COLUMN_DOCS: dict[str, tuple[str, str, str]] = {
    "listing_id": ("Anonymous listing ID", "-", "SHA-256 of `<source>:<site listing number>`; the URL is not kept"),
    "source": ("Website the listing came from", "-", "`riyasewana` or `ikman`"),
    "posted_at": ("Date the ad was posted or last bumped", "date", "the listing's *Ad Date* field"),
    "scraped_at": ("Date the page was downloaded", "date", "date of the cached page file (UTC)"),
    "make": ("Manufacturer", "-", "canonical name from `model_specs.csv`"),
    "model": ("Model name", "-", "canonical name from `model_specs.csv` (one of the scraped models)"),
    "generation": (
        "Model generation", "-",
        "make + model + year looked up in `generations.csv` (D51); the model name when not listed",
    ),
    "body_type": ("Body type", "-", "model-level lookup in `model_specs.csv` (Wikipedia)"),
    "yom": ("Year of manufacture", "year", "the listing's *Year* field"),
    "age": ("Age of the car", "years", "scrape year - `yom`"),
    "mileage_km": ("Odometer reading", "km", "*Mileage* field; blanked when below 1,000 km on a car over a year old"),
    "km_per_year": ("Average use per year", "km / year", "`mileage_km` / max(`age`, 1)"),
    "engine_cc": ("Engine capacity", "cc", "*Engine (cc)* field; blanked outside 600-4,000 cc (typos)"),
    "fuel_type": ("Fuel", "-", "*Fuel Type* field; forced to `hybrid` for hybrid-only models (`model_specs.csv`)"),
    "transmission": ("Gearbox", "-", "*Gear* field: `automatic` (incl. tiptronic / CVT), `manual`, `other`"),
    "condition": ("Registration status", "-", "`registered` (used in Sri Lanka) or `unregistered` (reconditioned)"),
    "town": ("Town shown on the listing", "-", "*Location* field (a town, not a district; D14)"),
    "n_options": ("Number of option tags on the ad", "count", "count of tags such as AIR CONDITION, POWER STEERING"),
    "is_negotiable": ("Seller marked the price negotiable", "bool", "'negotiable' in the price box or description"),
    "one_owner": ("Seller claims one previous owner", "0/1", _FLAG_NOTE),
    "owners_n": ("Number of owners the seller claims", "count", "1/2/3 from '1st owner' etc.; 0 = not stated"),
    "agent_maintained": ("Seller claims agent / company maintenance", "0/1", _FLAG_NOTE),
    "accident_free_claim": ("Seller claims accident-free", "0/1", _FLAG_NOTE + "; sellers do not report accidents"),
    "leased": ("Ad mentions a lease or lease balance", "0/1", _FLAG_NOTE),
    "modified": ("Ad mentions modifications (body kit, lowered ...)", "0/1", _FLAG_NOTE),
    "good_condition_claim": ("Seller claims mint / excellent condition", "0/1", _FLAG_NOTE),
    "excise_estimate_lkr": (
        "Excise an equivalent car would pay if imported now",
        "LKR",
        f"gazette rate for this fuel and engine size at age {REFERENCE_AGE_YEARS} (`tax_table.csv`); "
        "empty when no verified rate exists (DECISIONS D16)",
    ),
    "price_lkr": ("Asking price (the target)", "LKR", "price box: 'Rs. 7,500,000', '75 lakhs', '7.5M'"),
    "log_price": ("Natural log of the asking price", "ln(LKR)", "ln(`price_lkr`); the models predict this"),
    "dup_group": ("Duplicate-group ID", "-", "listings linked by fingerprint or near-identical text share an ID"),
    "price_outlier": (
        "Price far from similar cars", "bool",
        "robust z > 3.5 vs peers (model, generation, 3-year band), stats from train rows (D52); flagged train rows "
        "are not used for training",
    ),
    "split": ("Train / validation / test label", "-", "grouped 70 / 15 / 15 split by `dup_group` within each model"),
}

LIMITATIONS = [
    "Prices are **asking prices**, not the prices cars actually sold for.",
    "Text flags are **unverified seller claims**; accidents appear only as *claims accident-free*.",
    "`excise_estimate_lkr` is the excise an equivalent car would pay if imported today; it covers excise only, not "
    "customs duty, VAT or other fees, and it is not the tax this car paid (DECISIONS D16).",
    "One scrape snapshot: no long time series, so any model must be retrained as the market moves.",
    f"Detail pages were fetched only for the newest {DETAIL_CAP} listings per model (DECISIONS D13), so older ads "
    "are under-represented.",
    "Location is the **town** on the listing, not a district.",
    "Condition of paint and interior needs photos, which are not collected.",
    "Only the listed passenger car models; motorbikes, three-wheelers, vans and commercial vehicles are excluded.",
]


def _pct(share: float) -> str:
    return f"{share * 100:.1f}%"


def _num(value) -> str:
    return f"{value:,}" if isinstance(value, int) else "n/a"


def _date_range(series: pd.Series) -> str:
    dates = pd.to_datetime(series, errors="coerce").dropna()
    if dates.empty:
        return "unknown"
    first, last = dates.min().date().isoformat(), dates.max().date().isoformat()
    return first if first == last else f"{first} to {last}"


def _coverage(present: list[str], expected: list[str] | None) -> str:
    """Which of the models the scraper was set up for actually have rows (computed, never typed)."""
    if not expected:
        return ""
    absent = [name for name in expected if name not in present]
    text = f"rows exist for {len(expected) - len(absent)} of the {len(expected)} models the scraper was set up for"
    if absent:
        text += f"; no rows for {', '.join(absent)} (not collected, or no rows left after cleaning)"
    return text[0].upper() + text[1:] + "."


def expected_model_names() -> list[str]:
    specs = load_specs().set_index("model_key")
    keys = [f"{make}/{model}" for _, make, model in MODELS]
    return [f"{specs.at[k, 'make']} {specs.at[k, 'model']}" for k in keys if k in specs.index]


def _tax_status(tax_table: pd.DataFrame) -> str:
    verified = int(((tax_table["status"] == "verified") & tax_table["rate_lkr_per_unit"].notna()).sum())
    needs_check = int((tax_table["status"] == "needs_check").sum())
    if verified == 0:
        return (
            f"`tax_table.csv` currently has **no verified rate rows** ({len(tax_table)} rows in total, "
            f"{needs_check} marked `needs_check`), so `excise_estimate_lkr` is empty. It is never filled with a guess."
        )
    return (
        f"`tax_table.csv` has {verified} verified rate rows and {needs_check} rows marked `needs_check` "
        "(never used). Each verified row cites its gazette number and page."
    )


def render_card(
    df: pd.DataFrame, summary: dict, tax_table: pd.DataFrame, expected_models: list[str] | None = None
) -> str:
    n = len(df)
    excise_share = float(df["excise_estimate_lkr"].notna().mean()) if n else 0.0
    per_model = (df["make"] + " " + df["model"]).value_counts().sort_index()
    splits = df["split"].value_counts()
    missing = df.isna().mean()
    coverage = _coverage(list(per_model.index), expected_models)

    lines = [
        "# Data Card: Sri Lanka Used Car Asking Prices (riyasewana.com + ikman.lk, 2026)",
        "",
        f"**File:** `used_cars_lk.csv` · **Rows:** {n:,} · **Columns:** {len(df.columns)} · "
        f"**Models:** {len(per_model)} · **Ads posted:** {_date_range(df['posted_at'])} · "
        f"**Scraped:** {_date_range(df['scraped_at'])}",
        "",
        "> This card is generated by `python -m src.data.data_card` from the dataset and "
        "`reports/cleaning_summary.json`. Do not edit the numbers by hand.",
        "",
        "## Description",
        "",
        "One row per used passenger car advertised for sale in Sri Lanka, with its **asking price** and the facts "
        "shown on the ad (make, model, year, mileage, engine, fuel, gearbox, registration, town). It was built for "
        "*Is This Used Car Worth Buying?*, a CM3720 coursework project that estimates a fair price range for a used "
        "car after vehicle imports reopened in February 2025, and adds an excise estimate from the 2025 gazette "
        "schedule.",
        "",
        "## Source and collection",
        "",
        "- **Source:** listings on [riyasewana.com](https://riyasewana.com) and [ikman.lk](https://ikman.lk), two "
        "Sri Lankan marketplaces (ikman added in DECISIONS D25); cars listed on both are kept once. All "
        "credit for the underlying ads goes to the site and its users.",
        "- **Method:** polite crawlers (`src/data/scrape_riyasewana.py`, `src/data/scrape_ikman.py`): "
        f"one request at a time, at least "
        f"{DELAY_S:g} s between requests, an honest User-Agent (`{USER_AGENT}`), every page cached so nothing is "
        "fetched twice. Each site's `robots.txt` allows crawling; the paths it disallows are never requested.",
        f"- **Sample:** the search pages of each model, then detail pages for the newest {DETAIL_CAP} listings per "
        "model (DECISIONS D13).",
        *([f"- **Coverage:** {coverage}"] if coverage else []),
        f"- **Collection dates:** pages scraped {_date_range(df['scraped_at'])}; ads posted "
        f"{_date_range(df['posted_at'])}.",
        "",
        "## Terms of use and takedown",
        "",
        "Both sites' terms say no material may be copied, republished or distributed without written "
        "permission; they do not mention automated access. The author decided (DECISIONS D10) to use the data for "
        "university coursework and to publish **structured facts only**: no ad titles, descriptions, photos, "
        "seller names, phone numbers, emails or URLs. Listing IDs are one-way hashes. Descriptions were read "
        "locally only to derive the keyword flags and are not included.",
        "",
        f"**Takedown:** if you own content in this dataset and want it removed, open an issue at "
        f"{REPO_URL}/issues and it will be removed promptly.",
        "",
        "## Records",
        "",
        f"{n:,} cars, one row each (the latest listing of every duplicate group).",
        "",
        "| Model | Rows |",
        "|---|---|",
        *[f"| {name} | {count:,} |" for name, count in per_model.items()],
        "",
        "| Split | Rows |",
        "|---|---|",
        *[f"| {name} | {int(splits.get(name, 0)):,} |" for name in ("train", "validation", "test")],
        "",
        "## Columns",
        "",
        "| Column | Meaning | Unit | How it was derived | Missing |",
        "|---|---|---|---|---|",
    ]
    for column in df.columns:
        meaning, unit, how = COLUMN_DOCS.get(column, ("(undocumented)", "-", "-"))
        lines.append(f"| `{column}` | {meaning} | {unit} | {how} | {_pct(float(missing[column]))} |")

    lines += [
        "",
        "**Text flags are UNVERIFIED seller claims.** `one_owner`, `owners_n`, `agent_maintained`, "
        "`accident_free_claim`, `leased`, `modified` and `good_condition_claim` only record what the seller wrote. "
        "Sellers do not advertise accidents, so `accident_free_claim = 0` does **not** mean the car had an accident.",
        "",
        "## Excise estimate",
        "",
        f"`excise_estimate_lkr` is the excise duty that a car with the same fuel type and engine size would pay if "
        f"it were imported now as a typical recent used import (age band around {REFERENCE_AGE_YEARS} years), from "
        "the 2025 gazette excise schedule for HS 87.03 (`tax_table.csv`, sources in `SOURCES.md`). It measures how "
        "heavily tax loads this kind of car (replacement cost); it is **not** the tax this car paid when it was "
        "imported (DECISIONS D16).",
        "",
        f"- {_tax_status(tax_table)}",
        f"- Rows with an excise estimate: **{_pct(excise_share)}**.",
        "",
        "## Cleaning",
        "",
        f"- Parsed listings: {_num(summary.get('parsed_rows'))}",
        f"- Rows after cleaning: {_num(summary.get('clean_rows'))}",
        "- Values removed or blanked (a row is counted under the first rule it fails; `*_set_missing` keeps the row "
        "and blanks one impossible value):",
        "",
        "| Reason | Rows |",
        "|---|---|",
        *[f"| `{reason}` | {count:,} |" for reason, count in sorted(summary.get("removed_by_reason", {}).items())],
        "",
        "Bounds: price Rs. 500,000 to Rs. 150,000,000; mileage at most 500,000 km; year of manufacture not in the "
        "future; brand-new cars and ads with no numeric price ('Negotiable' only) are dropped. Missing values are "
        "never filled with a guess.",
        "",
        "## Duplicates and the split",
        "",
        "The same car is often reposted with an edited price. Listings are linked when their fingerprint matches "
        "(model, year, mileage to 1,000 km, price to Rs. 50,000, town) or their descriptions are near-identical "
        "(TF-IDF cosine > 0.9) with the same model and year (DECISIONS D19). "
        f"{_num(summary.get('duplicate_listings_removed'))} duplicate listings were removed, keeping the latest "
        "listing of each group. The `split` column assigns whole duplicate groups to train / validation / test "
        "(70 / 15 / 15 within each model), so copies of one car never sit in two splits.",
        *([
            "",
            f"**Scope (DECISIONS D58):** only cars made in {MIN_YOM} or later are kept: "
            f"{_num(summary['scope']['removed'])} older cars were removed from "
            f"{_num(summary['scope']['rows_before'])}, "
            f"then {_num(summary.get('removed_by_reason', {}).get('yom_after_production_end', 0))} cars dated after "
            f"their model's production ended were dropped (D59), leaving {_num(summary.get('final_rows'))}. Older cars "
            "(mostly 1980s-90s Corollas and Lancers) are priced mainly on condition, which the ads do not show.",
        ] if summary.get("scope") else []),
        "",
        "## Limitations",
        "",
        *[f"{i}. {text}" for i, text in enumerate(LIMITATIONS + ([coverage] if coverage else []), start=1)],
        "",
        "## Licence",
        "",
        f"The compilation and derived columns are shared under **{DATASET_LICENSE}** for non-commercial research and "
        "teaching, crediting riyasewana.com and ikman.lk as the original sources. "
        "The ads themselves remain the work of the site "
        "and its users; check the site's terms before any other use. The project code is MIT-licensed.",
        "",
        f"Code and full documentation: {REPO_URL}/tree/main/used%20car%20price",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if not OUT_CSV.exists():
        raise SystemExit("dataset not found: run python -m src.data.build_dataset first")
    df = pd.read_csv(OUT_CSV)
    missing_cols = [c for c in PUBLISHED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"dataset is missing published columns {missing_cols}: rebuild it")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    CARD_PATH.write_text(render_card(df, summary, load_tax_table(), expected_model_names()), encoding="utf-8")
    print(f"Wrote {CARD_PATH.relative_to(PROJECT_ROOT)} ({len(df):,} rows) using {REPORTS_DIR.name}/{SUMMARY.name}")


if __name__ == "__main__":
    main()
