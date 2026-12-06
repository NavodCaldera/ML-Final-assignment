"""Build the final dataset: parsed listings -> clean -> duplicate groups -> features -> grouped split.

Outputs:
    data/processed/used_cars_lk.csv        one row per car (latest listing of each duplicate group), facts only:
                                           the file that gets published (DECISIONS D10)
    data/processed/used_cars_lk_full.parquet  every cleaned listing incl. duplicates and description text, kept
                                           local (gitignored) for the leakage check
    reports/cleaning_summary.json          rows removed per reason, duplicates removed, rows per split / model

The split is assigned per duplicate group, inside each model, so copies of one car never sit in two splits and every
model appears in train, validation and test in about the same 70 / 15 / 15 proportions.

Run from the project folder:
    python -m src.data.build_dataset
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import EXCLUDED_MODELS, INTERIM_DIR, MIN_YOM, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TIER2
from src.data.clean import clean, load_specs
from src.data.dedupe import assign_dup_groups, keep_latest
from src.data.outliers import flag_price_outliers
from src.data.sanity import apply_sanity
from src.data.scope import apply_scope
from src.features.build_features import add_features
from src.features.tax import load_tax_table

OUT_CSV = PROCESSED_DIR / "used_cars_lk.csv"
OUT_FULL = PROCESSED_DIR / "used_cars_lk_full.parquet"
SUMMARY = REPORTS_DIR / "cleaning_summary.json"

PUBLISHED_COLUMNS = [
    "listing_id", "source", "posted_at", "scraped_at", "make", "model", "generation", "body_type", "yom", "age",
    "mileage_km",
    "km_per_year", "engine_cc", "fuel_type", "transmission", "condition", "town", "n_options", "is_negotiable",
    *TIER2, "excise_estimate_lkr", "price_lkr", "log_price", "dup_group", "split", "price_outlier",
]


def grouped_split(df: pd.DataFrame, sizes=(0.70, 0.15, 0.15), seed: int = RANDOM_STATE) -> pd.Series:
    """train / validation / test label per row; all rows of one dup_group get the same label."""
    rng = np.random.default_rng(seed)
    label_of_group: dict[int, str] = {}
    first_model = df.groupby("dup_group")["model_key"].first()  # a group lives inside one model
    for _, groups in first_model.groupby(first_model):
        ids = rng.permutation(groups.index.to_numpy())
        n_train = round(len(ids) * sizes[0])
        n_val = round(len(ids) * sizes[1])
        for i, group in enumerate(ids):
            label_of_group[group] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    return df["dup_group"].map(label_of_group).rename("split")


def main() -> None:
    parsed = pd.read_csv(INTERIM_DIR / "parsed_listings.csv")
    cleaned, reasons = clean(parsed, load_specs())
    cleaned, sanity_reasons = apply_sanity(cleaned)  # D59, D60: model-specific year and engine-size rules
    reasons.update(sanity_reasons)
    excluded = cleaned["model"].isin(EXCLUDED_MODELS)
    reasons["excluded_model_too_few_listings"] = int(excluded.sum())
    cleaned = cleaned[~excluded].reset_index(drop=True)
    cleaned["dup_group"] = assign_dup_groups(cleaned)
    cleaned["split"] = grouped_split(cleaned)
    full = add_features(cleaned, load_tax_table())
    final = keep_latest(full).reset_index(drop=True)
    rows_before_scope = len(final)
    duplicates_removed = len(full) - len(final)
    final, scope_removed = apply_scope(final)  # D58: cars made in MIN_YOM or later
    full = full[full["yom"] >= MIN_YOM].reset_index(drop=True)
    final["price_outlier"] = flag_price_outliers(final, final["split"] == "train")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_FULL, index=False)
    final[PUBLISHED_COLUMNS].to_csv(OUT_CSV, index=False)

    summary = {
        "parsed_rows": len(parsed),
        "removed_by_reason": reasons,
        "clean_rows": len(cleaned),
        "duplicate_listings_removed": duplicates_removed,
        "scope": {"rule": f"year of manufacture >= {MIN_YOM}", "rows_before": rows_before_scope,
                  "removed": scope_removed},
        "final_rows": len(final),
        "rows_per_split": final["split"].value_counts().to_dict(),
        "rows_per_model": final["model_key"].value_counts().to_dict(),
        "train_price_outliers_dropped": int((final["price_outlier"] & (final["split"] == "train")).sum()),
        "price_outliers_by_model": final[final["price_outlier"]]["model"].value_counts().to_dict(),
        "excise_available_share": round(float(final["excise_estimate_lkr"].notna().mean()), 3),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
