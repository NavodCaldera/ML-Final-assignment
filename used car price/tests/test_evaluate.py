import numpy as np
import pandas as pd
import pytest

from src.models.baselines import MedianLookupBaseline, make_linear_baseline, make_tree_baseline
from src.models.evaluate import load_split, price_metrics


def test_price_metrics_perfect():
    y = np.log([1e6, 2e6, 5e6])
    m = price_metrics(y, y)
    assert m["mape"] == 0
    assert m["mae_lkr"] == 0
    assert m["r2_log"] == 1


def test_price_metrics_known():
    m = price_metrics(np.array([np.log(1e6)]), np.array([np.log(1.1e6)]))
    assert m["mape"] == pytest.approx(0.10, abs=1e-9)
    assert m["median_ape"] == pytest.approx(0.10, abs=1e-9)
    assert m["mae_lkr"] == pytest.approx(1e5, rel=1e-9)
    assert set(m) >= {"mae_lkr", "rmse_lkr", "mape", "median_ape", "r2_log"}


def test_median_lookup_backoff():
    X = pd.DataFrame({"model": ["Vitz", "Vitz", "Vitz", "Aqua"], "yom": [2015, 2015, 2018, 2014]})
    y = pd.Series([15.0, 15.2, 15.6, 16.0])
    base = MedianLookupBaseline(year_col="yom").fit(X, y)
    pred = base.predict(pd.DataFrame({"model": ["Vitz", "Vitz", "Civic"], "yom": [2015, 2010, 2015]}))
    assert pred[0] == pytest.approx(15.1)  # (model, yom) median
    assert pred[1] == pytest.approx(15.2)  # unseen yom -> model median of 15.0, 15.2, 15.6
    assert pred[2] == pytest.approx(np.median(y))  # unseen model -> global median


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "model": rng.choice(["Vitz", "Aqua"], n),
        "town": rng.choice(["Colombo", "Kandy", "Galle"], n),
        "age": rng.integers(1, 15, n).astype(float),
        "mileage_km": rng.uniform(1e4, 2e5, n),
        "excise_estimate_lkr": np.nan,  # all-NaN column (tax table still empty)
    })
    y = pd.Series(16 - 0.05 * X["age"] + rng.normal(0, 0.05, n))
    return X, y


@pytest.mark.parametrize("factory", [make_linear_baseline, make_tree_baseline])
def test_baselines_handle_all_nan_and_unseen(factory):
    X, y = _frame()
    model = factory().fit(X, y)
    new = X.head(3).copy()
    new.loc[new.index[0], "model"] = "Prius"  # unseen category
    new.loc[new.index[1], "town"] = "Jaffna"
    new.loc[new.index[2], "mileage_km"] = np.nan
    pred = model.predict(new)
    assert pred.shape == (3,) and np.isfinite(pred).all()


def test_load_split(tmp_path):
    df = pd.DataFrame({
        "make": ["Toyota"] * 4, "model": ["Vitz"] * 4, "age": [1, 2, 3, 4], "log_price": [15.0, 15.1, 15.2, 15.3],
        "dup_group": [0, 1, 2, 3], "split": ["train", "train", "validation", "test"],
    })
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    X, y, g = load_split("train", features=["make", "model", "age"], path=path)
    assert list(X.columns) == ["make", "model", "age"] and len(X) == 2
    assert list(y) == [15.0, 15.1] and list(g) == [0, 1]
    X2, _, _ = load_split("train+validation", features=["age"], path=path)
    assert len(X2) == 3
