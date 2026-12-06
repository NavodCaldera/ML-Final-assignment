"""Experiment: one model for every car model vs one shared model (DECISIONS D55).

For each car model, a voting ensemble (tuned CatBoost + LightGBM) is trained on that car model's TRAIN rows only and
compared with the shared voting ensemble trained on all TRAIN rows. Both are scored on VALIDATION only, so the test
split stays untouched (CLAUDE.md rule 4). "hybrid" uses, for each car model, whichever of the two did better on
validation; picking on the same split that scores it flatters it slightly, which the report says.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.models.evaluate import features_for, load_data, load_split, price_metrics, save_json
from src.models.train import build_candidate

OUT = MODELS_DIR / "per_model.json"


def main() -> dict:
    data = load_data()
    feats = features_for()
    Xtr, ytr, _ = load_split("train", data=data)
    Xva, yva, _ = load_split("validation", data=data)

    shared = build_candidate("voting", feats).fit(Xtr, ytr)
    pred_shared = pd.Series(shared.predict(Xva), index=Xva.index)
    pred_own = pred_shared.copy()

    rows = {}
    for car in sorted(Xva["model"].unique()):
        tr, va = Xtr["model"] == car, Xva["model"] == car
        own = build_candidate("voting", feats).fit(Xtr[tr], ytr[tr])
        pred_own[va] = own.predict(Xva[va])
        s = price_metrics(yva[va], pred_shared[va])
        o = price_metrics(yva[va], pred_own[va])
        rows[car] = {
            "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "mape_shared": s["mape"], "mape_own": o["mape"],
            "rmse_log_shared": s["rmse_log"], "rmse_log_own": o["rmse_log"],
            "better": "own" if o["rmse_log"] < s["rmse_log"] else "shared",
        }
        print(f"{car:10s} train {tr.sum():4d} shared {s['mape']:.3f} own {o['mape']:.3f}  -> {rows[car]['better']}")

    use_own = Xva["model"].map(lambda c: rows[c]["better"] == "own")
    pred_hybrid = pd.Series(np.where(use_own, pred_own, pred_shared), index=Xva.index)
    result = {
        "per_car_model": rows,
        "validation": {
            "shared": price_metrics(yva, pred_shared),
            "own_per_car_model": price_metrics(yva, pred_own),
            "hybrid": price_metrics(yva, pred_hybrid),
        },
    }
    for k, v in result["validation"].items():
        print(f"{k:18s} val MAPE {v['mape']:.3f}  RMSE(log) {v['rmse_log']:.4f}")
    save_json(result, OUT)
    return result


if __name__ == "__main__":
    main()
