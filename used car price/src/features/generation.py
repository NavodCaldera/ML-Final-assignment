"""Model generation from make, model and year of manufacture (DECISIONS D51).

One model name such as "Corolla" covers cars from the 1980s to today that are priced like different cars. The
generation feature lets the trees split them. It depends only on make, model and year, so the app can compute it
from the same inputs as the model, and it is a row-by-row lookup (nothing is learned from the data).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.config import REFERENCE_DIR

GENERATIONS_PATH = REFERENCE_DIR / "generations.csv"


@lru_cache(maxsize=2)
def load_generations(path: Path = GENERATIONS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def generation_of(make, model, yom, table: pd.DataFrame | None = None) -> str:
    """'<Model> <generation>' when the table lists the model and year; otherwise the model name itself."""
    table = load_generations() if table is None else table
    name = str(model)
    if pd.isna(yom):
        return name
    hit = table[
        (table["make"].str.lower() == str(make).lower())
        & (table["model"].str.lower() == name.lower())
        & (table["yom_from"] <= yom)
        & (table["yom_to"] >= yom)
    ]
    return f"{name} {hit.iloc[0]['generation']}" if len(hit) else name


def add_generation(df: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.Series:
    table = load_generations() if table is None else table
    return pd.Series(
        [generation_of(mk, md, y, table) for mk, md, y in zip(df["make"], df["model"], df["yom"], strict=True)],
        index=df.index,
        name="generation",
    )
