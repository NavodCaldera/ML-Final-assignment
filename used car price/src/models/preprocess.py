"""Pipeline building blocks that get pickled into models/*.joblib.

Everything a saved model needs at prediction time lives here, and this module imports only packages listed in
requirements.txt (pandas, numpy, scikit-learn, LightGBM, CatBoost), so the Streamlit app can load the models without
Optuna or the training scripts.

    CarPreprocessor          raw feature frame -> clean frame with the same columns. Learned on training rows only
                             (DECISIONS D20): rare towns -> "other", the category list of every categorical column.
    SklearnCatBoostRegressor CatBoostRegressor that scikit-learn's clone() can copy (copied from the paddy project).
    GroupStackingRegressor   stacking with out-of-fold predictions from GroupKFold on dup_group and a non-negative
                             ridge meta-model.
    monotone_vector / make_model   the CatBoost and monotonic LightGBM pipelines used by tuning, training,
                             the ablation and the quantile models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline

from src.config import CAT_FEATURES, RANDOM_STATE

OTHER = "other"  # rare or unseen towns
MISSING = "missing"  # missing categorical value in "string" output mode
RARE_MIN_COUNT = 20  # towns with fewer training rows than this become "other" (D14)

# LightGBM monotone constraints (D7): price rises with these ...
MONOTONE_UP = ("excise_estimate_lkr", "yom")
# ... and falls with these.
MONOTONE_DOWN = ("mileage_km", "age")


def _as_text(s: pd.Series) -> pd.Series:
    """Categorical values as stripped strings (object dtype); missing / empty -> NaN."""
    out = s.astype(object).map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    return out.where(out != "", np.nan).astype(object)


class CarPreprocessor(BaseEstimator, TransformerMixin):
    """Raw features -> model-ready DataFrame with the SAME column names and order.

    output="category": categoricals become pandas `category` dtype with the categories fixed at fit time (unseen
        values -> NaN, i.e. "missing" for LightGBM). Used by LightGBM and SHAP.
    output="string": categoricals stay strings, missing -> "missing". Used by CatBoost and the one-hot baselines.
    Numeric columns become float (unparseable -> NaN). Columns listed in `rare_features` keep only values seen at
    least `min_count` times in the training rows; everything else (rare or unseen) becomes "other".
    """

    def __init__(self, cat_features=None, rare_features=("town",), min_count: int = RARE_MIN_COUNT,
                 output: str = "category"):  # fmt: skip
        self.cat_features = cat_features
        self.rare_features = rare_features
        self.min_count = min_count
        self.output = output

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        cats = CAT_FEATURES if self.cat_features is None else self.cat_features
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.cat_features_ = [c for c in X.columns if c in set(cats)]
        self.keep_: dict[str, list[str]] = {}
        self.categories_: dict[str, list[str]] = {}
        for col in self.cat_features_:
            s = _as_text(X[col])
            if col in self.rare_features:
                counts = s.value_counts()
                self.keep_[col] = sorted(counts[counts >= self.min_count].index)
                s = self._group_rare(col, s)
            values = set(s.dropna())
            if col in self.rare_features:
                values.add(OTHER)
            self.categories_[col] = sorted(values)
        return self

    def _group_rare(self, col: str, s: pd.Series) -> pd.Series:
        return s.where(s.isna() | s.isin(self.keep_[col]), OTHER).astype(object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X)
        missing = [c for c in self.feature_names_in_ if c not in X.columns]
        if missing:
            raise KeyError(f"missing feature columns: {missing}")
        out = {}
        for col in self.feature_names_in_:
            if col in self.categories_:
                s = _as_text(X[col])
                if col in self.keep_:
                    s = self._group_rare(col, s)
                if self.output == "category":
                    s = s.where(s.isin(self.categories_[col]), np.nan)  # unseen value -> missing
                    out[col] = pd.Series(pd.Categorical(s, categories=self.categories_[col]), index=X.index)
                else:
                    out[col] = s.fillna(MISSING).astype(object)
            else:
                out[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class SklearnCatBoostRegressor(CatBoostRegressor):
    """CatBoostRegressor that scikit-learn's clone() can copy.

    CatBoost stores a copy of `cat_features`, so clone()'s "parameters unchanged" check fails inside VotingRegressor
    and stacking. This tells clone() to build a fresh, unfitted model with the same parameters instead.
    """

    def __sklearn_clone__(self):
        return type(self)(**self.get_params())


def monotone_vector(feature_names: list[str]) -> list[int]:
    """LightGBM monotone_constraints in feature order: +1 excise / yom, -1 mileage / age, 0 otherwise."""
    return [1 if f in MONOTONE_UP else -1 if f in MONOTONE_DOWN else 0 for f in feature_names]


def make_model(name: str, params: dict, feature_names: list[str], n_jobs: int = 4) -> Pipeline:
    """Pipeline(prep -> model) taking the raw feature frame (columns = feature_names) and predicting log price.

    name: "catboost", "lightgbm" (L2 loss), "lightgbm_quantile" or "catboost_quantile" (params must hold "alpha").
    """
    cats = [f for f in feature_names if f in CAT_FEATURES]
    if name == "lightgbm":
        est = LGBMRegressor(**params, monotone_constraints=monotone_vector(feature_names),
                            monotone_constraints_method="advanced", subsample_freq=1,
                            random_state=RANDOM_STATE, n_jobs=n_jobs, verbose=-1)  # fmt: skip
        return Pipeline([("prep", CarPreprocessor(cat_features=cats, output="category")), ("model", est)])
    if name == "lightgbm_quantile":
        # LightGBM refuses monotone constraints with the quantile objective ("Cannot use monotone_constraints in
        # quantile objective"), so the q10 / q90 models are unconstrained (see intervals.py).
        est = LGBMRegressor(**params, objective="quantile", subsample_freq=1, random_state=RANDOM_STATE,
                            n_jobs=n_jobs, verbose=-1)  # fmt: skip
        return Pipeline([("prep", CarPreprocessor(cat_features=cats, output="category")), ("model", est)])
    if name == "catboost":
        # Speed (measured on the dev data): CatBoost picks the slow "Ordered" boosting for small data and builds
        # categorical combinations up to depth 4. "Plain" boosting, one-hot for categoricals with <= 10 values
        # (fuel, gear, condition, body, make) and pairs of categoricals at most keep a trial to seconds.
        est = SklearnCatBoostRegressor(**params, loss_function="RMSE", cat_features=cats, boosting_type="Plain",
                                       one_hot_max_size=10, max_ctr_complexity=2, random_seed=RANDOM_STATE,
                                       verbose=0, allow_writing_files=False, thread_count=n_jobs)  # fmt: skip
        return Pipeline([("prep", CarPreprocessor(cat_features=cats, output="string")), ("model", est)])
    if name == "catboost_quantile":
        # Same settings as "catboost", quantile loss at level params["alpha"] (the q10 / q90 ends of the price range).
        q = {k: v for k, v in params.items() if k != "alpha"}
        est = SklearnCatBoostRegressor(**q, loss_function=f"Quantile:alpha={params['alpha']}", cat_features=cats,
                                       boosting_type="Plain", one_hot_max_size=10, max_ctr_complexity=2,
                                       random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False,
                                       thread_count=n_jobs)  # fmt: skip
        return Pipeline([("prep", CarPreprocessor(cat_features=cats, output="string")), ("model", est)])
    raise ValueError(f"unknown model {name!r}")


def group_folds(n_rows: int, groups=None, n_splits: int = 5, seed: int = RANDOM_STATE):
    """(train_idx, val_idx) pairs: GroupKFold on groups (shuffled, seeded), or KFold when groups is None."""
    if groups is None:
        k = max(2, min(n_splits, n_rows))
        return list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(n_rows)))
    groups = np.asarray(groups)
    k = max(2, min(n_splits, len(np.unique(groups))))
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(n_rows), groups=groups))


class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    """Stacking whose meta-model learns from out-of-fold predictions made with GroupKFold on dup_group.

    fit(X, y, groups):
      1. for each fold, fit every member on the other folds and predict this fold (out-of-fold predictions);
      2. fit a ridge meta-model with NON-NEGATIVE weights (alpha chosen by 5-fold CV) on those predictions,
         so a member can be down-weighted to 0 but never get a negative weight;
      3. refit every member on all rows.
    predict: intercept + sum_k weight_k * member_k(X).
    """

    def __init__(self, estimators, n_splits: int = 5, alphas=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0)):
        self.estimators = estimators
        self.n_splits = n_splits
        self.alphas = alphas

    @property
    def member_names(self) -> list[str]:
        return [name for name, _ in self.estimators]

    def fit(self, X: pd.DataFrame, y, groups=None):
        y = np.asarray(y, dtype=float)
        oof = np.zeros((len(y), len(self.estimators)))
        for train_idx, val_idx in group_folds(len(y), groups, self.n_splits):
            for j, (_, est) in enumerate(self.estimators):
                oof[val_idx, j] = clone(est).fit(X.iloc[train_idx], y[train_idx]).predict(X.iloc[val_idx])
        n_cv = max(2, min(5, len(y)))
        search = GridSearchCV(Ridge(positive=True), {"alpha": list(self.alphas)}, cv=n_cv,
                              scoring="neg_mean_squared_error")  # fmt: skip
        self.final_estimator_ = search.fit(oof, y).best_estimator_
        self.oof_predictions_ = pd.DataFrame(oof, columns=self.member_names)
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        return self

    def member_predictions(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([est.predict(X) for est in self.estimators_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.final_estimator_.predict(self.member_predictions(X))

    def combination(self) -> tuple[float, dict[str, float]]:
        """(intercept, {member: weight}) of the meta-model, for reports and SHAP."""
        coef = np.ravel(self.final_estimator_.coef_)
        return float(self.final_estimator_.intercept_), dict(zip(self.member_names, coef.tolist(), strict=True))
