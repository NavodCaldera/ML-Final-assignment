"""Price ranges: q10 / q50 / q90 models widened by a CQR offset (PLAN section 8).

Since D66 the app follows the model chosen on validation: when that is CatBoost, q50 is the chosen CatBoost
(models/final_model.joblib, refitted on train + validation) and q10 / q90 are CatBoost quantile models with the
tuned CatBoost settings, fitted on train. Otherwise the LightGBM family below is used.

Artifact contract (models/quantile_models.joblib), shared with the app:
    {"q10": model, "q50": model, "q90": model, "cqr_offset": float, "cqr_offsets": {model name: float}}
Each model is a Pipeline(prep -> CatBoost or LightGBM regressor) that takes the raw feature frame (columns from
models/feature_list.json; categoricals as strings, unknown numbers as NaN) and predicts log price. q10 / q90 use the
quantile objective; q50 is the monotonic LightGBM (see fit_quantile_models). cqr_offset is in log space: q10 moves
down by it and q90 up by it. cqr_offsets (optional, D53) holds one offset per car model ("Mondrian" CQR), so a
model whose prices are hard to predict gets wider ranges and an easy one narrower; models with fewer than
MIN_CALIBRATION validation cars use the global offset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = {"q10": 0.10, "q50": 0.50, "q90": 0.90}
MIN_CALIBRATION = 40


def _offsets(models: dict, X: pd.DataFrame) -> np.ndarray:
    """Offset per row: the car model's own CQR offset when there is one, else the global offset."""
    glob = float(models.get("cqr_offset", 0.0))
    per = models.get("cqr_offsets") or {}
    if not per or "model" not in X.columns:
        return np.full(len(X), glob)
    return X["model"].astype(str).map(per).fillna(glob).to_numpy(dtype=float)


def predict_range(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """q10 / q50 / q90 in LKR, one row per car, sorted so q10 <= q50 <= q90 (quantile models can cross)."""
    offset = _offsets(models, X)
    logs = np.column_stack([
        np.asarray(models["q10"].predict(X), dtype=float) - offset,
        np.asarray(models["q50"].predict(X), dtype=float),
        np.asarray(models["q90"].predict(X), dtype=float) + offset,
    ])
    return pd.DataFrame(np.exp(np.sort(logs, axis=1)), columns=list(QUANTILES), index=X.index)


ALPHA = 0.20  # 80 % range: q10 to q90


def cqr_offset(y_cal, lo, hi, alpha: float = ALPHA) -> float:
    """Conformalised quantile regression offset (Romano et al., 2019), in log space.

    Conformity score per calibration car: E = max(lo - y, y - hi) (> 0 when the car falls outside its range).
    The offset is the k-th smallest score with k = ceil((n + 1) * (1 - alpha)); widening every range by it gives
    at least 1 - alpha coverage on new cars from the same distribution. A negative offset shrinks ranges that were
    too wide.
    """
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y_cal, lo, hi))
    scores = np.sort(np.maximum(lo - y, y - hi))
    k = min(len(scores), int(np.ceil((len(scores) + 1) * (1 - alpha))))
    return float(scores[k - 1])


def fit_quantile_models(params: dict, X: pd.DataFrame, y, family: str = "lightgbm", q50=None) -> dict:
    """{"q10", "q50", "q90"}: pipelines (raw features in, log price out).

    family="catboost" (D66): q10 / q90 are CatBoost models with the quantile loss (alpha 0.1 / 0.9) and the tuned
    CatBoost settings; q50 is the given fitted model (the chosen CatBoost), or a CatBoost on L2 loss fitted here.
    family="lightgbm": q10 / q90 use LightGBM's quantile objective. LightGBM does not allow monotone constraints with
    the quantile objective, so these two are unconstrained; q50 is the monotonic LightGBM (L2 loss on log price;
    +1 excise / yom, -1 mileage / age, D7).
    predict_range sorts the three, so they never cross.
    """
    from src.models.preprocess import make_model

    base = {k: v for k, v in params.items() if k not in ("objective", "alpha", "loss_function")}
    feats = list(X.columns)
    quantile, point = ("catboost_quantile", "catboost") if family == "catboost" else ("lightgbm_quantile", "lightgbm")
    return {
        "q10": make_model(quantile, {**base, "alpha": QUANTILES["q10"]}, feats).fit(X, y),
        "q50": q50 if q50 is not None else make_model(point, base, feats).fit(X, y),
        "q90": make_model(quantile, {**base, "alpha": QUANTILES["q90"]}, feats).fit(X, y),
    }


def coverage_and_width(models: dict, X: pd.DataFrame, log_y) -> dict:
    """Share of cars whose price lies inside [q10, q90] and the mean width of that range in LKR."""
    rng = predict_range(models, X)
    price = np.exp(np.asarray(log_y, dtype=float))
    inside = (price >= rng["q10"].to_numpy()) & (price <= rng["q90"].to_numpy())
    return {"coverage": float(inside.mean()), "mean_width_lkr": float((rng["q90"] - rng["q10"]).mean()),
            "n": int(len(price))}  # fmt: skip


def main() -> dict:
    """Fit q10 / q50 / q90 on train, calibrate the CQR offset on validation, report coverage on test.

    The quantile models stay fitted on train only (not refit on train + validation): the validation rows are the
    CQR calibration set, and the coverage guarantee needs them unseen by the models.
    """
    import joblib

    from src.config import MODELS_DIR
    from src.models.evaluate import features_for, load_data, load_split, read_json, save_json
    from src.models.train import tuned_params

    data = load_data()
    feats = read_json(MODELS_DIR / "feature_list.json") or features_for()
    X_tr, y_tr, _ = load_split("train", features=feats, data=data)
    X_val, y_val, _ = load_split("validation", features=feats, data=data)
    X_te, y_te, _ = load_split("test", features=feats, data=data)

    chosen = (read_json(MODELS_DIR / "metrics.json") or {}).get("chosen")
    family = "catboost" if chosen == "catboost" else "lightgbm"
    final = MODELS_DIR / "final_model.joblib"
    q50 = joblib.load(final) if family == "catboost" and final.exists() else None
    models = fit_quantile_models(tuned_params(family), X_tr, y_tr, family=family, q50=q50)
    models["family"] = family
    lo = models["q10"].predict(X_val)
    hi = models["q90"].predict(X_val)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    offset = cqr_offset(y_val, lo, hi)
    before = coverage_and_width({**models, "cqr_offset": 0.0}, X_te, y_te)
    models["cqr_offset"] = offset
    global_only = coverage_and_width(models, X_te, y_te)
    car = X_val["model"].astype(str).to_numpy()
    models["cqr_offsets"] = {
        m: cqr_offset(y_val[car == m], lo[car == m], hi[car == m])
        for m in np.unique(car) if (car == m).sum() >= MIN_CALIBRATION
    }
    after = coverage_and_width(models, X_te, y_te)
    per_model = {}
    for m in sorted(X_te["model"].astype(str).unique()):
        rows = (X_te["model"].astype(str) == m).to_numpy()
        cg = coverage_and_width({**models, "cqr_offsets": {}}, X_te[rows], y_te[rows])
        cm = coverage_and_width(models, X_te[rows], y_te[rows])
        per_model[m] = {"n": cm["n"], "coverage_global": cg["coverage"], "coverage_mondrian": cm["coverage"],
                        "mean_width_lkr": cm["mean_width_lkr"], "offset": models["cqr_offsets"].get(m, offset)}

    intervals = {
        "coverage": after["coverage"], "mean_width_lkr": after["mean_width_lkr"], "target": 1 - ALPHA,
        "n_test": after["n"], "cqr_offset": offset, "coverage_before_cqr": before["coverage"],
        "mean_width_lkr_before_cqr": before["mean_width_lkr"], "n_calibration": int(len(y_val)),
        "coverage_global_offset": global_only["coverage"],
        "mean_width_lkr_global_offset": global_only["mean_width_lkr"],
        "per_model": per_model,
        "family": family,
        "method": (("q10 / q90: CatBoost quantile loss (alpha 0.1 / 0.9), tuned CatBoost settings, fitted on train; "
                    "q50: the chosen CatBoost (final_model.joblib, train + validation, D66); ")
                   if family == "catboost" else
                   ("q10 / q90: LightGBM quantile objective (alpha 0.1 / 0.9, unconstrained: LightGBM forbids "
                    "monotone constraints with it); q50: monotonic LightGBM (L2 on log price); tuned LightGBM "
                    "settings; fitted on train; "))
                  + "CQR offset per car model (Mondrian, D53; global offset for models with < "
                  f"{MIN_CALIBRATION} validation cars) from validation; coverage on test",
    }  # fmt: skip
    joblib.dump(models, MODELS_DIR / "quantile_models.joblib")
    metrics = read_json(MODELS_DIR / "metrics.json") or {}
    metrics["intervals"] = intervals
    save_json(metrics, MODELS_DIR / "metrics.json")
    print(f"80% range on test: coverage {after['coverage']:.3f} (before CQR {before['coverage']:.3f}), "
          f"mean width Rs. {after['mean_width_lkr']:,.0f}, global offset {offset:+.4f}; "
          f"global-only coverage {global_only['coverage']:.3f}")  # fmt: skip
    return intervals


if __name__ == "__main__":
    main()
