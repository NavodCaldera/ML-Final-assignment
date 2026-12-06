"""Project scope (DECISIONS D58): keep only cars made in MIN_YOM or later; plus the sanity rules (D59, D60).

Applied to the final, de-duplicated dataset, after the grouped split, so the split of every kept car is unchanged.
Price outliers are re-flagged afterwards from the in-scope training rows only.

`build_dataset` calls `apply_scope`. Run as a script (`python -m src.data.scope`), it applies the scope to the
published `data/processed/used_cars_lk.csv` and updates `reports/cleaning_summary.json`, for a rebuild that starts
from the published dataset (scripts/rerun_all.sh --from-dataset). Running it again changes nothing.
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import MIN_YOM, PROCESSED_DIR, REPORTS_DIR
from src.data.outliers import flag_price_outliers
from src.data.sanity import apply_sanity

CSV = PROCESSED_DIR / "used_cars_lk.csv"
SUMMARY = REPORTS_DIR / "cleaning_summary.json"


def apply_scope(final: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(cars made in MIN_YOM or later, number of older cars removed)."""
    keep = final["yom"] >= MIN_YOM
    return final[keep].reset_index(drop=True), int((~keep).sum())


def summary_counts(final: pd.DataFrame, key_of_model: dict[str, str] | None = None) -> dict:
    """The summary fields that depend on the final rows."""
    keys = final["model_key"] if "model_key" in final else final["model"].map(key_of_model or {})
    return {
        "final_rows": len(final),
        "rows_per_split": final["split"].value_counts().to_dict(),
        "rows_per_model": keys.value_counts().to_dict(),
        "train_price_outliers_dropped": int((final["price_outlier"] & (final["split"] == "train")).sum()),
        "price_outliers_by_model": final[final["price_outlier"]]["model"].value_counts().to_dict(),
        "excise_available_share": round(float(final["excise_estimate_lkr"].notna().mean()), 3),
    }


def main() -> None:
    df = pd.read_csv(CSV)
    kept, removed = apply_scope(df)
    kept, sanity = apply_sanity(kept)
    if removed == 0 and not any(sanity.values()):
        print(f"scope: every car is made in {MIN_YOM} or later and passes the sanity rules; nothing changed")
        return
    kept["price_outlier"] = flag_price_outliers(kept, kept["split"] == "train")
    kept.to_csv(CSV, index=False)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    old_keys = {k.split("/")[1].replace("-", " "): k for k in summary.get("rows_per_model", {})}
    key_of_model = {m: old_keys.get(m.lower(), m.lower()) for m in kept["model"].unique()}
    if removed:
        summary["scope"] = {"rule": f"year of manufacture >= {MIN_YOM}", "rows_before": len(df), "removed": removed}
    reasons = summary.setdefault("removed_by_reason", {})
    for reason, count in sanity.items():  # counted on the published rows (after de-duplication)
        reasons[reason] = reasons.get(reason, 0) + count
    summary.update(summary_counts(kept, key_of_model))
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"scope: removed {removed} cars made before {MIN_YOM}; sanity rules {sanity}; {len(kept):,} remain")


if __name__ == "__main__":
    main()
