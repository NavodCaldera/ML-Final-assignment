"""Tests for the published packages: data card, Kaggle / Hugging Face folders and the README results block."""

import json

import pandas as pd
import pytest

from scripts import update_readme
from src.data import data_card, package_dataset
from src.data.build_dataset import PUBLISHED_COLUMNS


def _dataset(n: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "listing_id": f"{i:x}" * 64 if i < 16 else "a" * 64, "source": "riyasewana",
            "posted_at": f"2026-11-{10 + i:02d}", "scraped_at": "2026-12-05", "make": "Toyota",
            "model": "Aqua" if i % 2 else "Vitz", "generation": "Aqua" if i % 2 else "Vitz",
            "body_type": "hatchback", "yom": 2015, "age": 11,
            "mileage_km": 100_000.0, "km_per_year": 9_090.9, "engine_cc": 1500.0, "fuel_type": "hybrid",
            "transmission": "automatic", "condition": "registered", "town": "Homagama", "n_options": 3,
            "is_negotiable": True, "one_owner": 1, "owners_n": 1, "agent_maintained": 0, "accident_free_claim": 1,
            "leased": 0, "modified": 0, "good_condition_claim": 0, "excise_estimate_lkr": None,
            "price_lkr": 7_500_000.0, "log_price": 15.83, "dup_group": i, "split": "train", "price_outlier": False,
        })
    return pd.DataFrame(rows)[PUBLISHED_COLUMNS]


SUMMARY = {
    "parsed_rows": 10,
    "removed_by_reason": {"price_missing": 3, "mileage_set_missing": 1},
    "clean_rows": 7,
    "duplicate_listings_removed": 1,
    "final_rows": 6,
    "rows_per_split": {"train": 6},
    "rows_per_model": {"toyota/vitz": 3, "toyota/aqua": 3},
    "excise_available_share": 0.0,
}


@pytest.fixture
def tax_table() -> pd.DataFrame:
    from src.features.tax import TABLE_COLUMNS

    return pd.DataFrame(columns=TABLE_COLUMNS)


# --- data card ---------------------------------------------------------------------------------------------------


def test_every_published_column_is_documented():
    missing = [c for c in PUBLISHED_COLUMNS if c not in data_card.COLUMN_DOCS]
    assert missing == []


def test_card_numbers_come_from_the_data(tax_table):
    card = data_card.render_card(_dataset(), SUMMARY, tax_table)
    assert "**Rows:** 6" in card
    assert "UNVERIFIED" in card
    assert "riyasewana.com" in card
    assert "issues" in card  # takedown route
    assert "price_missing" in card
    assert "2026-11-10" in card and "2026-11-15" in card  # posted_at range
    assert "| Toyota Aqua | 3 |" in card
    for column in PUBLISHED_COLUMNS:
        assert f"`{column}`" in card
    assert "0.0%" in card  # excise availability share


def test_card_reports_an_empty_tax_table(tax_table):
    card = data_card.render_card(_dataset(), SUMMARY, tax_table)
    assert "no verified" in card.lower()


# --- packaging ---------------------------------------------------------------------------------------------------


def test_package_contains_no_text_columns(tmp_path, tax_table):
    dataset = tmp_path / "used_cars_lk.csv"
    _dataset().to_csv(dataset, index=False)
    card = tmp_path / "DATA_CARD.md"
    card.write_text("# Data card\n", encoding="utf-8")
    tax = tmp_path / "tax_table.csv"
    tax_table.to_csv(tax, index=False)
    meta = tmp_path / "dataset-metadata.json"
    meta.write_text(json.dumps({"id": "USERNAME/x", "title": "x"}), encoding="utf-8")

    out = tmp_path / "dist"
    package_dataset.build_packages(dataset, card, tax, meta, out)

    for folder in (out / "kaggle", out / "huggingface"):
        assert (folder / "used_cars_lk.csv").exists()
        assert (folder / "tax_table.csv").exists()
        published = pd.read_csv(folder / "used_cars_lk.csv", dtype=str)
        forbidden = set(published.columns) & package_dataset.FORBIDDEN_COLUMNS
        assert forbidden == set()
        assert package_dataset.phone_like_values(published) == []
    assert (out / "kaggle" / "DATA_CARD.md").exists()
    assert (out / "kaggle" / "dataset-metadata.json").exists()
    hf_readme = (out / "huggingface" / "README.md").read_text(encoding="utf-8")
    assert hf_readme.startswith("---\n")
    assert "# Data card" in hf_readme


def test_package_refuses_text_columns_and_phone_numbers(tmp_path):
    df = _dataset()
    with pytest.raises(ValueError, match="description_clean"):
        package_dataset.check_publishable(df.assign(description_clean="nice car"))
    with pytest.raises(ValueError, match="phone"):
        package_dataset.check_publishable(df.assign(town="call 077 123 4567"))
    package_dataset.check_publishable(df)  # the real columns pass


def test_phone_scan_ignores_hashes_and_numbers():
    df = pd.DataFrame({"listing_id": ["0771234567ab" + "c" * 52], "price_lkr": ["0771234567"]})
    # A hash with digits inside is not a phone number; numeric columns are not scanned.
    assert package_dataset.phone_like_values(df, text_columns=["listing_id"]) == []
    assert package_dataset.phone_like_values(pd.DataFrame({"town": ["+94 77 123 4567"]})) != []


# --- README results block ----------------------------------------------------------------------------------------

README = "# Title\n\nintro\n\n<!-- results:start -->\nold\n<!-- results:end -->\n\nrest\n"


def test_readme_block_pending_without_metrics(tmp_path):
    out = update_readme.fill_block(README, update_readme.results_markdown(tmp_path))
    assert "Results pending" in out
    assert out.startswith("# Title") and out.endswith("rest\n")
    assert "old" not in out


def test_readme_block_from_metrics(tmp_path):
    metric = {"mae_lkr": 512_345.6, "rmse_lkr": 800_000.0, "mape": 0.0812, "median_ape": 0.061, "r2_log": 0.912}
    (tmp_path / "metrics.json").write_text(json.dumps({
        "chosen": "stacking",
        "validation": {"catboost": metric, "stacking": metric},
        "test": metric,
        "intervals": {"coverage": 0.81, "mean_width_lkr": 2_000_000},
    }), encoding="utf-8")
    (tmp_path / "metrics_baselines.json").write_text(json.dumps({"validation": {"linear": metric}}), encoding="utf-8")
    block = update_readme.results_markdown(tmp_path)
    assert "stacking" in block and "linear" in block and "catboost" in block
    assert "512,346" in block
    assert "8.1%" in block
    assert "0.912" in block
    assert "coverage" in block
    assert "pending" not in block.lower()


def test_readme_without_markers_raises():
    with pytest.raises(ValueError):
        update_readme.fill_block("# no markers\n", "x")


# --- source ZIP --------------------------------------------------------------------------------------------------


def test_zip_skips_secrets_and_brief():
    from scripts import make_zip

    kept = make_zip.select(["README.md", "src/config.py", ".env", "kaggle.json", "Assessment_Guidelines.pdf"])
    assert kept == ["README.md", "src/config.py"]


def test_card_states_model_coverage_from_the_data(tax_table):
    expected = ["Toyota Vitz", "Toyota Aqua", "Honda Fit"]
    card = data_card.render_card(_dataset(), SUMMARY, tax_table, expected_models=expected)
    assert "2 of the 3 models" in card
    assert "Honda Fit" in card  # named as not covered
