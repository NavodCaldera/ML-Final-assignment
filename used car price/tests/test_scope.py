import pandas as pd

from src.config import MIN_YOM
from src.data.scope import apply_scope


def test_apply_scope_keeps_only_cars_from_min_yom():
    df = pd.DataFrame({"yom": [MIN_YOM - 1, MIN_YOM, MIN_YOM + 10], "split": ["train", "test", "train"]})
    kept, removed = apply_scope(df)
    assert removed == 1
    assert kept["yom"].min() == MIN_YOM
    assert list(kept["split"]) == ["test", "train"]  # the split of every kept car is unchanged


def test_apply_scope_is_a_no_op_when_already_in_scope():
    df = pd.DataFrame({"yom": [MIN_YOM, MIN_YOM + 5], "split": ["train", "validation"]})
    kept, removed = apply_scope(df)
    assert removed == 0 and len(kept) == 2
