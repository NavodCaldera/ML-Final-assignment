"""Score the model the app actually shows (the q50 of models/quantile_models.joblib) on the test set.

Report-only (DECISIONS D65, D66): the app's central price is the chosen CatBoost, but predict_range sorts
q10 <= q50 <= q90, so for a few cars the value shown is a range end. This scores exactly what the app shows and
adds those test metrics as metrics.json["app_model"]["test"]; nothing is chosen or changed from it.

Run from the project folder (after src.models.intervals):  python scripts/app_model_score.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402

from src.config import MODELS_DIR  # noqa: E402
from src.models.evaluate import load_split, price_metrics  # noqa: E402
from src.models.intervals import predict_range  # noqa: E402


def main() -> None:
    models = joblib.load(MODELS_DIR / "quantile_models.joblib")
    X, y, _ = load_split("test")
    q50 = predict_range(models, X)["q50"].to_numpy(float)  # what the app shows (after the q10 <= q50 <= q90 sort)
    path = MODELS_DIR / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics["app_model"] = {
        "test": price_metrics(np.asarray(y, float), np.log(q50)),
        "model": "q50 as shown by the app (quantile_models.joblib, after sorting q10 <= q50 <= q90)",
    }
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    t = metrics["app_model"]["test"]
    print(f"app model (q50) test: MAPE {t['mape']:.4f}  median APE {t['median_ape']:.4f}  R2(log) {t['r2_log']:.3f}")


if __name__ == "__main__":
    main()
