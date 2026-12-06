import numpy as np
import pandas as pd

from src.models.intervals import predict_range


class _Const:
    def __init__(self, value: float):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_predict_range_sorted():
    # q10 model predicts above q90 (quantile crossing): the output must still be sorted.
    models = {"q10": _Const(np.log(6e6)), "q50": _Const(np.log(5e6)), "q90": _Const(np.log(4e6)), "cqr_offset": 0.0}
    out = predict_range(models, pd.DataFrame({"a": [1, 2]}))
    assert list(out.columns) == ["q10", "q50", "q90"]
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()


def test_predict_range_applies_cqr_offset_in_log_space():
    models = {"q10": _Const(np.log(4e6)), "q50": _Const(np.log(5e6)), "q90": _Const(np.log(6e6)), "cqr_offset": 0.1}
    row = predict_range(models, pd.DataFrame({"a": [1]})).iloc[0]
    assert np.isclose(row["q10"], 4e6 * np.exp(-0.1))
    assert np.isclose(row["q50"], 5e6)
    assert np.isclose(row["q90"], 6e6 * np.exp(0.1))


def test_cqr_offset_is_conformal_quantile():
    from src.models.intervals import cqr_offset

    y = np.zeros(9)
    hi = -np.arange(1, 10) / 10  # y sits above q90 by 0.1 ... 0.9
    lo = hi - 5
    # k = ceil((n + 1) * (1 - alpha)) = ceil(10 * 0.8) = 8 -> the 8th smallest score
    assert np.isclose(cqr_offset(y, lo, hi, alpha=0.2), 0.8)
    # intervals that are too wide give a negative offset (they shrink)
    assert cqr_offset(np.zeros(9), np.full(9, -1.0), np.full(9, 1.0), alpha=0.2) < 0


def test_quantile_pipelines_follow_artifact_contract():
    from src.models.intervals import fit_quantile_models

    rng = np.random.default_rng(42)
    n = 200
    X = pd.DataFrame({
        "model": rng.choice(["Vitz", "Aqua"], n),
        "town": rng.choice(["Colombo", "Kandy"], n),
        "age": rng.integers(1, 15, n).astype(float),
        "mileage_km": rng.uniform(1e4, 2e5, n),
        "excise_estimate_lkr": np.nan,
    })
    y = pd.Series(16 - 0.05 * X["age"] + rng.normal(0, 0.1, n))
    models = fit_quantile_models({"n_estimators": 50, "min_child_samples": 5}, X, y)
    models["cqr_offset"] = 0.05
    assert set(models) == {"q10", "q50", "q90", "cqr_offset"}
    prep = models["q50"].named_steps["prep"].transform(X.head(3))
    assert list(prep.columns) == list(X.columns)
    assert isinstance(prep["model"].dtype, pd.CategoricalDtype)
    assert models["q90"].named_steps["model"].get_params()["alpha"] == 0.9
    assert models["q10"].named_steps["model"].get_params()["objective"] == "quantile"
    # q50 is the monotonic model: predictions never fall as excise rises
    q50 = models["q50"].named_steps["model"].get_params()["monotone_constraints"]
    assert q50[list(X.columns).index("excise_estimate_lkr")] == 1 and q50[list(X.columns).index("age")] == -1
    raw = X.head(2).copy()
    raw.loc[raw.index[0], "model"] = "Prius"  # unseen category is allowed
    out = predict_range(models, raw)
    assert (out["q10"] <= out["q90"]).all() and (out > 1e5).all().all()


def test_catboost_family_uses_given_q50_and_quantile_loss():
    from src.models.intervals import fit_quantile_models

    rng = np.random.default_rng(1)
    n = 150
    X = pd.DataFrame({
        "model": rng.choice(["Vitz", "Aqua"], n),
        "age": rng.integers(1, 15, n).astype(float),
        "mileage_km": rng.uniform(1e4, 2e5, n),
    })
    y = pd.Series(16 - 0.05 * X["age"] + rng.normal(0, 0.1, n))
    central = _Const(np.log(5e6))
    models = fit_quantile_models({"iterations": 30, "depth": 3}, X, y, family="catboost", q50=central)
    assert models["q50"] is central
    assert models["q10"].named_steps["model"].get_params()["loss_function"] == "Quantile:alpha=0.1"
    assert models["q90"].named_steps["model"].get_params()["loss_function"] == "Quantile:alpha=0.9"
    out = predict_range({**models, "cqr_offset": 0.0}, X.head(3))
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()
