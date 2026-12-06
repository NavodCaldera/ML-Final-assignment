"""Sanity rules from manufacturer facts, applied to every split (DECISIONS D59, D60).

D59  A year after the model's last production year is a typo (e.g. a "2026" Lancer at Rs. 775,000): the row is
     dropped, because neither the year nor the age-based features can be trusted.
D60  An engine size that no version of the model has (e.g. a 1,000 cc Aqua) is set to missing and the row is kept;
     the excise estimate, which is computed from engine size, becomes missing with it.
D61  A fuel type the model was never sold with (an "electric" Axio or Premio) is set to missing; the row is kept.

The rules come from data/reference/model_rules.csv, not from the prices, so they can be applied before the split
and to the test set without using anything learned from the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import REFERENCE_DIR

RULES_PATH = REFERENCE_DIR / "model_rules.csv"


def load_rules(path=RULES_PATH) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", dtype={"model": str, "valid_cc": str, "valid_fuel": str})


def _ranges(text: str) -> list[tuple[float, float]]:
    return [tuple(float(x) for x in part.split("-")) for part in str(text).split(";") if part]


def cc_is_valid(model: str, cc: float, rules: pd.DataFrame) -> bool:
    """True when cc is missing, the model has no rule, or cc lies in one of the model's engine ranges."""
    if pd.isna(cc):
        return True
    row = rules[rules["model"] == model]
    if row.empty or pd.isna(row["valid_cc"].iloc[0]):
        return True
    return any(lo <= cc <= hi for lo, hi in _ranges(row["valid_cc"].iloc[0]))


def apply_sanity(df: pd.DataFrame, rules: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """(rows that pass, {reason: count}). Needs columns model, yom, engine_cc, fuel_type."""
    rules = load_rules() if rules is None else rules
    df = df.copy()
    last = df["model"].map(rules.set_index("model")["last_yom"])
    too_new = (df["yom"] > last).fillna(False)
    bad_cc = ~np.array([cc_is_valid(m, c, rules) for m, c in zip(df["model"], df["engine_cc"], strict=True)])
    df.loc[bad_cc, "engine_cc"] = np.nan
    if "excise_estimate_lkr" in df.columns:
        df.loc[bad_cc, "excise_estimate_lkr"] = np.nan
    allowed = df["model"].map(rules.set_index("model")["valid_fuel"])
    fuels = df["fuel_type"] if "fuel_type" in df.columns else pd.Series(np.nan, index=df.index)
    bad_fuel = np.array([isinstance(ok, str) and isinstance(f, str) and f not in ok.split(";")
                         for f, ok in zip(fuels, allowed, strict=True)])
    if bad_fuel.any():
        df.loc[bad_fuel, "fuel_type"] = np.nan
    if "excise_estimate_lkr" in df.columns:
        df.loc[bad_fuel, "excise_estimate_lkr"] = np.nan
    reasons = {"yom_after_production_end": int(too_new.sum()), "engine_cc_not_valid_for_model": int(bad_cc.sum()),
               "fuel_not_valid_for_model": int(bad_fuel.sum())}
    return df[~too_new].reset_index(drop=True), reasons
