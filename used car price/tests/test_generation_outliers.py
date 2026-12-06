import numpy as np
import pandas as pd

from src.data.outliers import flag_price_outliers
from src.features.generation import generation_of
from src.models.intervals import predict_range


def test_generation_lookup_and_fallback():
    assert generation_of("Toyota", "Corolla", 2004) == "Corolla E120 (121)"
    assert generation_of("Toyota", "Corolla", 2008) == "Corolla E140 (141)"
    assert generation_of("Mitsubishi", "Lancer", 2003) == "Lancer CS (Cedia)"
    assert generation_of("Toyota", "Vitz", 2015) == "Vitz"  # not in the table: model name
    assert generation_of("Toyota", "Corolla", np.nan) == "Corolla"


def _cars(prices, split="train"):
    return pd.DataFrame({"model": "Vitz", "generation": "Vitz", "yom": 2015,
                         "log_price": np.log(prices), "split": split})


def test_outlier_flags_far_prices_using_train_stats_only():
    prices = [6.0e6, 6.1e6, 5.9e6, 6.2e6, 5.8e6, 6.05e6, 5.95e6, 6.15e6, 6.0e6, 1.0e6]
    df = _cars(prices)
    flags = flag_price_outliers(df, df["split"] == "train")
    assert flags.tolist() == [False] * 9 + [True]
    # a test row is flagged against train stats, never used to compute them
    df2 = pd.concat([df.iloc[:9], _cars([20e6], split="test")], ignore_index=True)
    assert flag_price_outliers(df2, df2["split"] == "train").iloc[-1]


def test_outlier_needs_enough_peers():
    df = _cars([6e6, 6e6, 1e6])
    assert not flag_price_outliers(df, df["split"] == "train").any()


class _Const:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


def test_per_model_offsets_widen_only_that_model():
    models = {"q10": _Const(15.0), "q50": _Const(15.5), "q90": _Const(16.0), "cqr_offset": 0.0,
              "cqr_offsets": {"Lancer": 0.5}}
    X = pd.DataFrame({"model": ["Lancer", "Vitz"]})
    r = predict_range(models, X)
    assert np.isclose(r.loc[0, "q10"], np.exp(14.5)) and np.isclose(r.loc[1, "q10"], np.exp(15.0))
