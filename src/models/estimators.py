"""Small adapters that let third-party models work with scikit-learn's tools.

CatBoostRegressor keeps a copy of its `cat_features` list instead of the list it was given. scikit-learn's
clone() makes fresh, unfitted copies of each member for VotingRegressor and for the stacking class. clone() checks
that every parameter it passes in is stored unchanged, sees a different list object and raises an error. The
subclass below tells clone() how to copy a CatBoost model: build a new, unfitted one with the same parameters.
Nothing else changes, because training, prediction and SHAP values are CatBoost's own.
"""

from __future__ import annotations

from catboost import CatBoostRegressor


class SklearnCatBoostRegressor(CatBoostRegressor):
    """CatBoostRegressor that scikit-learn's clone() can copy (see the module docstring)."""

    def __sklearn_clone__(self):
        return type(self)(**self.get_params())
