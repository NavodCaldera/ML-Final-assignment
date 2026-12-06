"""Flag listings whose price is far from similar cars (DECISIONS D52).

Some ads carry prices that do not describe the car: parts cars, swap offers, monthly lease amounts, typos. The rule
is learned from TRAIN rows only and then applied to every row:

    peer group = model + generation + 3-year band of yom (falls back to model + generation, then model, when the
                 group has fewer than MIN_PEERS train rows)
    robust z   = |log_price - median| / (1.4826 * MAD) of the peer group's train rows
    outlier    = robust z > Z_MAX and the price is more than MIN_GAP (in log space) away from the median

Training drops the flagged train rows only (src.models.evaluate.load_split); validation and test rows are never
removed, so every reported score is on the untouched data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z_MAX = 3.5
MIN_GAP = 0.4  # about -33 % / +49 % from the peer median
MIN_PEERS = 8


def _keys(df: pd.DataFrame) -> list[pd.Series]:
    band = (df["yom"] // 3).astype("Int64").astype(str)
    gen = df["generation"].astype(str)
    return [gen + "|" + band, gen, df["model"].astype(str)]


def flag_price_outliers(df: pd.DataFrame, train_mask: pd.Series) -> pd.Series:
    """Boolean Series: True for rows whose price is an outlier among their peers (stats from train rows)."""
    y = df["log_price"].astype(float)
    med = pd.Series(np.nan, index=df.index)
    mad = pd.Series(np.nan, index=df.index)
    for key in _keys(df):
        stats = y[train_mask].groupby(key[train_mask]).agg(
            n="size", med="median", mad=lambda s: float(np.median(np.abs(s - s.median())))
        )
        stats = stats[stats["n"] >= MIN_PEERS]
        todo = med.isna()
        med[todo] = key[todo].map(stats["med"])
        mad[todo] = key[todo].map(stats["mad"])
    gap = (y - med).abs()
    z = gap / (1.4826 * mad.clip(lower=0.02))
    return ((z > Z_MAX) & (gap > MIN_GAP)).fillna(False).rename("price_outlier")
