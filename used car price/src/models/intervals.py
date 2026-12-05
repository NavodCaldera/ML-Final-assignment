"""Price ranges: LightGBM quantile models (alpha 0.10 / 0.50 / 0.90) widened by a CQR offset (PLAN section 8).

Artifact contract (models/quantile_models.joblib), shared with the app:
    {"q10": model, "q50": model, "q90": model, "cqr_offset": float}
Each model takes the raw feature frame (columns from models/feature_list.json; categoricals as strings, unknown
numbers as NaN) and predicts log price. cqr_offset is in log space: q10 moves down by it and q90 up by it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = {"q10": 0.10, "q50": 0.50, "q90": 0.90}


def predict_range(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """q10 / q50 / q90 in LKR, one row per car, sorted so q10 <= q50 <= q90 (quantile models can cross)."""
    offset = float(models.get("cqr_offset", 0.0))
    logs = np.column_stack([
        np.asarray(models["q10"].predict(X), dtype=float) - offset,
        np.asarray(models["q50"].predict(X), dtype=float),
        np.asarray(models["q90"].predict(X), dtype=float) + offset,
    ])
    return pd.DataFrame(np.exp(np.sort(logs, axis=1)), columns=list(QUANTILES), index=X.index)
