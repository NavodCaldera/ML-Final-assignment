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
