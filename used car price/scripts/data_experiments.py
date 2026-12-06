"""Grouped-CV checks of proposed data changes (DECISIONS D62, D63), on the TRAINING split only.

Each variant changes one thing; CatBoost and the monotonic LightGBM use the tuned settings in
models/tuning_results.json. The change in MAPE against the base is given with a 95% paired bootstrap interval over
cars: a change is adopted only when the interval excludes zero in its favour. Writes models/data_experiments.json.

Run from the project folder (about 3 minutes):  python scripts/data_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.models.preprocess as prep  # noqa: E402
from src.config import MODELS_DIR, PROCESSED_DIR, REFERENCE_DIR, TIER1, TIER2, TIER3  # noqa: E402
from src.features.generation import add_generation, load_generations  # noqa: E402
from src.features.tax import REFERENCE_AGE_YEARS, excise_estimate, load_tax_table  # noqa: E402
from src.models.evaluate import price_metrics  # noqa: E402
from src.models.tune import cv_predictions  # noqa: E402

BASE = TIER1 + TIER2 + TIER3


def run(df: pd.DataFrame, feats: list[str], tuning: dict, extra_cat=()) -> dict:
    added = [c for c in extra_cat if c not in prep.CAT_FEATURES]
    prep.CAT_FEATURES.extend(added)
    try:
        t = df[(df["split"] == "train") & ~df["price_outlier"].astype(bool)].reset_index(drop=True)
        y = t["log_price"].to_numpy(float)
        out = {}
        for name in ("catboost", "lightgbm"):
            oof = cv_predictions(name, tuning[name]["best_params"], t[feats], pd.Series(y), t["dup_group"])
            out[name] = (price_metrics(y, oof), np.abs(np.exp(oof) - np.exp(y)) / np.exp(y))
        return out
    finally:
        for c in added:
            prep.CAT_FEATURES.remove(c)


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "used_cars_lk.csv")
    tuning = json.loads((MODELS_DIR / "tuning_results.json").read_text())
    tax = load_tax_table()

    gens = pd.concat([load_generations(), pd.read_csv(REFERENCE_DIR / "generations_candidate.csv")], ignore_index=True)
    with_gen = df.copy()
    with_gen["generation"] = add_generation(with_gen, gens)

    mode = df[df["split"] == "train"].groupby("model")["engine_cc"].agg(lambda s: s.mode().iloc[0])
    filled = df.copy()
    miss = filled["engine_cc"].isna()
    filled.loc[miss, "engine_cc"] = filled.loc[miss, "model"].map(mode)
    filled.loc[miss, "excise_estimate_lkr"] = [
        np.nan if (e := excise_estimate(f, REFERENCE_AGE_YEARS, c, None, tax)) is None else float(e)
        for f, c in zip(filled.loc[miss, "fuel_type"], filled.loc[miss, "engine_cc"], strict=True)
    ]
    flagged = df.copy()
    flagged["mileage_missing"] = flagged["mileage_km"].isna().astype(float)

    variants = {
        "base (no town)": (df, BASE, ()),
        "+ town": (df, BASE + ["town"], ("town",)),
        "+ generations for 8 more models": (with_gen, BASE, ()),
        "+ source website": (df, BASE + ["source"], ("source",)),
        "+ engine size filled with the model's mode": (filled, BASE, ()),
        "+ missing-mileage flag": (flagged, BASE + ["mileage_missing"], ()),
    }
    results = {k: run(d, f, tuning, c) for k, (d, f, c) in variants.items()}
    base = results["base (no town)"]
    rng = np.random.default_rng(0)
    report = {"protocol": "GroupKFold(5) on dup_group, train split, outliers dropped; tuned settings", "variants": {}}
    for k, res in results.items():
        report["variants"][k] = {}
        for m, (metrics, ape) in res.items():
            b = base[m][1]
            idx = rng.integers(0, len(ape), (1000, len(ape)))
            diff = ape[idx].mean(axis=1) - b[idx].mean(axis=1)
            lo, hi = np.percentile(diff, [2.5, 97.5]) * 100
            report["variants"][k][m] = {"mape_pct": round(metrics["mape"] * 100, 3),
                                        "rmse_log": round(metrics["rmse_log"], 5),
                                        "delta_mape_ci95_pct": [round(lo, 3), round(hi, 3)]}
            print(f"{k:45s} {m:9s} MAPE {metrics['mape'] * 100:.2f}%  log-RMSE {metrics['rmse_log']:.4f}  "
                  f"dMAPE CI [{lo:+.2f}, {hi:+.2f}]")
    (MODELS_DIR / "data_experiments.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
