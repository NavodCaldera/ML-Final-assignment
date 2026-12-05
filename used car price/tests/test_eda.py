import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src import eda  # noqa: E402


def _tiny(n: int = 12, excise=np.nan) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    price = rng.uniform(3e6, 9e6, n)
    return pd.DataFrame({
        "make": "Toyota", "model": "Vitz", "fuel_type": ["petrol"] * (n - 1) + ["hybrid"],
        "age": rng.integers(5, 20, n), "mileage_km": [np.nan] + list(rng.uniform(2e4, 2e5, n - 1)),
        "excise_estimate_lkr": excise, "price_lkr": price, "log_price": np.log(price), "split": "train",
        **{f: rng.integers(0, 2, n) for f in eda.FLAG_COLUMNS}, "owners_n": 0,
    })


@pytest.mark.parametrize("excise", [np.nan, 2.5e6])
def test_all_figures_save_on_tiny_data(tmp_path, excise):
    df = _tiny(excise=excise)
    for fn in (eda.fig_missingness, eda.fig_target_distribution, eda.fig_price_vs_age_by_fuel,
               eda.fig_price_vs_mileage, eda.fig_price_by_model, eda.fig_excise_vs_log_price, eda.fig_text_flags):
        fn(df, out_dir=tmp_path)
    for name in eda.REQUIRED_FIGURES:
        assert (tmp_path / f"eda_{name}.png").exists()


def test_flag_summary_uplift_sign():
    df = _tiny(40)
    df["one_owner"] = (df["price_lkr"] > df["price_lkr"].median()).astype(int)
    row = eda.flag_summary(df).set_index("flag").loc["one_owner"]
    assert row["median_uplift"] > 0
