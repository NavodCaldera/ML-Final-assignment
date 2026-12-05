"""Prepare the dataset for upload to Kaggle and Hugging Face (nothing is uploaded here: that needs your accounts).

Creates two folders:
    dist/kaggle/        used_cars_lk.csv, tax_table.csv, DATA_CARD.md, dataset-metadata.json (Kaggle CLI format)
    dist/huggingface/   used_cars_lk.csv, tax_table.csv, DATA_CARD.md, README.md (the dataset card; its YAML header
                        sets the licence, task and tags)

Before copying, the dataset is checked once more: it must not contain any text column (title, description, options,
URL, seller ...) or any value that looks like a phone number (DECISIONS D10, CLAUDE.md hard rule 3).

Run from the project folder (after python -m src.data.data_card):
    python -m src.data.package_dataset
Then follow docs/DEPLOYMENT.md section 3.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT
from src.data.build_dataset import OUT_CSV
from src.features.tax import TAX_TABLE_PATH

DIST = PROJECT_ROOT / "dist"
CARD = PROJECT_ROOT / "DATA_CARD.md"
KAGGLE_META = PROJECT_ROOT / "kaggle" / "dataset-metadata.json"

FORBIDDEN_COLUMNS = {
    "title", "description", "description_clean", "options", "model_raw", "url", "source_url", "seller", "seller_name",
    "phone", "email", "address", "photo", "photos", "image", "image_url",
}
# Sri Lankan phone numbers (0XX XXX XXXX, 07XXXXXXXX, +94 7X XXX XXXX), not glued to letters or digits, so the
# digits inside a hex hash do not count.
PHONE_RE = re.compile(r"(?<!\w)(?:\+?94[\s-]?|0)\d(?:[\s-]?\d){7,9}(?!\w)")

HF_HEADER = """---
license: cc-by-nc-sa-4.0
pretty_name: Sri Lanka Used Car Asking Prices (riyasewana.com, 2026)
language:
- en
size_categories:
- {size}
task_categories:
- tabular-regression
tags:
- sri-lanka
- used-cars
- car-prices
- tabular
configs:
- config_name: default
  data_files: used_cars_lk.csv
---

"""


def phone_like_values(df: pd.DataFrame, text_columns: list[str] | None = None) -> list[str]:
    """Values in text columns that look like phone numbers (numeric columns cannot hold one as text)."""
    if text_columns is None:
        text_columns = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    hits = []
    for column in text_columns:
        for value in df[column].dropna().astype(str):
            if PHONE_RE.search(value):
                hits.append(f"{column}: {value[:40]}")
    return hits


def check_publishable(df: pd.DataFrame) -> None:
    """Raise ValueError if the table holds a text column or a phone-number-like value."""
    forbidden = sorted(set(df.columns) & FORBIDDEN_COLUMNS)
    if forbidden:
        raise ValueError(f"text columns must not be published: {forbidden}")
    hits = phone_like_values(df)
    if hits:
        raise ValueError(f"phone-number-like values found: {hits[:5]}")


def build_packages(dataset: Path, card: Path, tax_table: Path, kaggle_meta: Path, out: Path) -> None:
    df = pd.read_csv(dataset)
    check_publishable(df)
    kaggle_dir, hf_dir = out / "kaggle", out / "huggingface"
    for folder in (kaggle_dir, hf_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copy(dataset, folder / "used_cars_lk.csv")
        shutil.copy(tax_table, folder / "tax_table.csv")
        shutil.copy(card, folder / "DATA_CARD.md")

    meta = json.loads(kaggle_meta.read_text(encoding="utf-8"))
    (kaggle_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    header = HF_HEADER.replace("{size}", _size_category(len(df)))
    (hf_dir / "README.md").write_text(header + card.read_text(encoding="utf-8"), encoding="utf-8")


def _size_category(n_rows: int) -> str:
    """Hugging Face size bucket for the number of rows."""
    for limit, label in [(1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K")]:
        if n_rows < limit:
            return label
    return "100K<n<1M"


def main() -> None:
    for path, how in [(OUT_CSV, "python -m src.data.build_dataset"), (CARD, "python -m src.data.data_card")]:
        if not path.exists():
            raise SystemExit(f"{path.name} not found: run {how} first")
    build_packages(OUT_CSV, CARD, TAX_TABLE_PATH, KAGGLE_META, DIST)
    print(f"Ready: {DIST / 'kaggle'}  and  {DIST / 'huggingface'}")
    meta = json.loads(KAGGLE_META.read_text(encoding="utf-8"))
    if meta["id"].startswith("USERNAME/"):
        print("Before the Kaggle upload: replace USERNAME in kaggle/dataset-metadata.json, then rerun.")
    print("Kaggle:       kaggle datasets create -p dist/kaggle --public")
    print("Hugging Face: hf upload <hf-username>/sri-lanka-used-car-prices dist/huggingface . --repo-type dataset")


if __name__ == "__main__":
    main()
