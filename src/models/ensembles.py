"""Stacking and voting ensembles built from the tuned tree models.

Why ensembles: boosted trees (LightGBM, CatBoost, XGBoost) reduce BIAS by adding trees that fix the previous trees'
errors, while a random forest reduces VARIANCE by averaging de-correlated trees (bagging). Their errors are only
partly correlated, so combining them usually beats each one alone (the course's bagging variance formula:
the gain grows as the correlation between members falls).

    voting    a fixed weighted average of the members' predictions (equal or performance-based weights).
    stacking  a second-level model (RidgeCV) LEARNS how much to trust each member, from predictions the members
              made on years they had not seen.

Why a custom stacking class: sklearn's StackingRegressor makes its out-of-fold predictions with K-fold
cross-validation over all rows, which would let a member trained on 2010 predict 2005. Here the out-of-fold
predictions come from expanding-window year folds (train on years < Y, predict year Y), so the meta-model only
ever learns from honest "predict the future" errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import RidgeCV

from src.models.features import year_folds


class TimeSeriesStackingRegressor(BaseEstimator, RegressorMixin):
    """Stacking with out-of-fold predictions from expanding-window year folds.

    fit():
      1. For each of the last `n_folds` years Y: fit every member on years < Y and predict year Y.
         These out-of-fold (OOF) predictions are what each member would have said without seeing Y.
      2. Fit the meta-model (RidgeCV: linear regression with an L2 penalty chosen by internal CV) on the OOF
         predictions -> one weight per member plus an intercept.
      3. Refit every member on ALL the rows given, for use at prediction time.
    predict(): meta-model(members' predictions) = intercept + sum(weight_k * prediction_k).
    """

    def __init__(self, estimators, final_estimator=None, n_folds: int = 6, year_column: str = "season_year"):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_folds = n_folds
        self.year_column = year_column

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = np.asarray(y, dtype=float)
        folds = year_folds(X[self.year_column], self.n_folds)
        oof_rows = np.concatenate([val for _, val in folds])
        oof = np.zeros((len(oof_rows), len(self.estimators)))
        start = 0
        for train_idx, val_idx in folds:
            for j, (_, est) in enumerate(self.estimators):
                member = clone(est).fit(X.iloc[train_idx], y[train_idx])
                oof[start : start + len(val_idx), j] = member.predict(X.iloc[val_idx])
            start += len(val_idx)

        meta = self.final_estimator if self.final_estimator is not None else RidgeCV(alphas=np.logspace(-3, 4, 15))
        self.final_estimator_ = clone(meta).fit(oof, y[oof_rows])
        self.oof_predictions_ = pd.DataFrame(oof, columns=self.member_names, index=oof_rows)
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        return self

    @property
    def member_names(self) -> list[str]:
        return [name for name, _ in self.estimators]

    def member_predictions(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([est.predict(X) for est in self.estimators_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.final_estimator_.predict(self.member_predictions(X))

    def combination(self) -> tuple[float, dict[str, float]]:
        """(intercept, {member: weight}) of the fitted meta-model, for reports and for SHAP."""
        coef = np.ravel(self.final_estimator_.coef_)
        return float(self.final_estimator_.intercept_), dict(zip(self.member_names, coef.tolist(), strict=True))


def make_voting(estimators, weights=None) -> VotingRegressor:
    """Weighted average of the members (weights=None -> equal weights)."""
    return VotingRegressor(estimators=estimators, weights=weights)


def inverse_mse_weights(cv_rmse: dict[str, float]) -> list[float]:
    """Performance-based voting weights: w_k proportional to 1 / RMSE_k^2 (normalised to sum to 1).

    The RMSEs come from cross-validation on the TRAINING years (the tuning folds), not from the validation set,
    so the validation set stays an honest place to compare the equal- and performance-weighted versions.
    """
    inv = {k: 1.0 / v**2 for k, v in cv_rmse.items()}
    total = sum(inv.values())
    return [inv[k] / total for k in cv_rmse]
