"""Ablation by feature tier and the leakage check (PLAN section 9, Task 8).

Ablation: the same tuned LightGBM (settings from tuning_results.json, monotone constraints kept) scored with
GroupKFold(5) on dup_group on the TRAINING rows only, with
    tier1          car facts (make, model, body, fuel, gear, condition, town, age, mileage, km/year, engine cc)
    tier1+2        + description flags (one owner, agent maintained, accident-free claim, ...)
    tier1+2+3      + excise_estimate_lkr (the tax feature)
This is the evidence for (or against) the "tax-aware" claim; it is reported as it comes out. If the excise column
is empty (tax table not filled), tier 3 adds nothing by construction and the note says so.

Leakage check: on ALL cleaned listings of the train split, duplicates included (used_cars_lk_full.parquet), the same
model is scored with (a) GroupKFold on dup_group and (b) a plain shuffled KFold that lets copies of one car sit on
both sides. The gap shows how much a split that ignores duplicates would flatter the score. It is done inside the
train split so the test set stays scored once (train.py).

Run from the project folder (after tune):
    python -m src.models.ablation
"""

from __future__ import annotations

from src.config import MODELS_DIR
from src.models.evaluate import (
    FULL_PATH,
    features_for,
    load_data,
    load_split,
    price_metrics,
    read_json,
    save_json,
    write_results_md,
)
from src.models.train import tuned_params
from src.models.tune import cv_predictions

TIERS = {"tier1": ("TIER1",), "tier1+2": ("TIER1", "TIER2"), "tier1+2+3": ("TIER1", "TIER2", "TIER3")}


def tier_ablation(params: dict, data) -> dict:
    out = {}
    for name, tiers in TIERS.items():
        X, y, g = load_split("train", tiers=tiers, data=data)
        oof = cv_predictions("lightgbm", params, X, y, g)
        excise = X["excise_estimate_lkr"].notna().mean() if "excise_estimate_lkr" in X else None
        out[name] = {"features": list(X.columns), "cv": price_metrics(y, oof),
                     "excise_available_share": None if excise is None else float(excise)}  # fmt: skip
        print(f"{name:10s} CV RMSE(log) {out[name]['cv']['rmse_log']:.4f}  MAPE {out[name]['cv']['mape']:.3f}")
    return out


def leakage_check(params: dict) -> dict:
    if not FULL_PATH.exists():
        return {"skipped": f"{FULL_PATH.name} not found"}
    full = load_data(FULL_PATH)
    X, y, g = load_split("train", features=features_for(), data=full)
    grouped = price_metrics(y, cv_predictions("lightgbm", params, X, y, g))
    random = price_metrics(y, cv_predictions("lightgbm", params, X, y, None))
    gap = random["rmse_log"] - grouped["rmse_log"]
    return {
        "n_listings": int(len(y)),
        "n_groups": int(g.nunique()),
        "grouped_cv": grouped,
        "random_cv": random,
        "rmse_log_gap_random_minus_grouped": gap,
        "note": (f"Random CV looks better than grouped CV by {-gap:.4f} log-RMSE: copies of one car on both sides "
                 "of a split flatter the score." if gap < 0 else
                 f"Random CV is not better than grouped CV here (gap {gap:+.4f} log-RMSE): with few duplicate "
                 "listings the leak is small."),  # fmt: skip
    }


def main() -> dict:
    params = tuned_params("lightgbm")
    data = load_data()
    tiers = tier_ablation(params, data)
    t2, t3 = tiers["tier1+2"]["cv"]["rmse_log"], tiers["tier1+2+3"]["cv"]["rmse_log"]
    excise_share = tiers["tier1+2+3"]["excise_available_share"]
    if not excise_share:
        note = ("Tier 3 note: excise_estimate_lkr is missing for every train row (tax table not filled), so the "
                "tax feature cannot help; tier1+2+3 differs from tier1+2 only by noise.")  # fmt: skip
    else:
        note = (f"Tier 3 note: adding excise_estimate_lkr changes CV log-RMSE from {t2:.4f} to {t3:.4f} "
                f"({'better' if t3 < t2 else 'not better'}).")  # fmt: skip
    out = {"protocol": "same tuned LightGBM, GroupKFold(5) on dup_group, train rows only", "tiers": tiers,
           "note": note, "leakage_check": leakage_check(params)}  # fmt: skip
    old = read_json(MODELS_DIR / "ablation.json") or {}
    if "skipped" in out["leakage_check"] and "skipped" not in old.get("leakage_check", {"skipped": 1}):
        # the full table is local only (D10); keep the last real check instead of losing it
        out["leakage_check"] = {**old["leakage_check"], "note": "from the last run with the local full table"}
    print(note)
    save_json(out, MODELS_DIR / "ablation.json")
    write_results_md()
    return out


if __name__ == "__main__":
    main()
