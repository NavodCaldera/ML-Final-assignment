"""Model inputs: the feature list, how features are encoded for each kind of model, the time split and the
expanding-window cross-validation folds.

Every model is an sklearn Pipeline that starts from the raw dataset columns, so the saved model can be given a
plain DataFrame row (for example from the app) and do all its own preprocessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    DISTRICT_NAMES,
    MODEL_START_YEAR,
    NUMERIC_FEATURES,
    PIPELINE_FEATURES,
    SEASONS,
    TARGET,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
)

# Every model sees the features in exactly this order (SHAP values from different models can then be added up).
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + PIPELINE_FEATURES

# Fixed category lists, so a single app row is encoded exactly like the training data.
CATEGORY_LEVELS = {"district": DISTRICT_NAMES, "season": SEASONS, "agro_zone": ["Wet", "Intermediate", "Dry"]}


# ----------------------------------------------------------------------------------------------------------------
# Data and splits
# ----------------------------------------------------------------------------------------------------------------
def load_model_data(path=DATASET_PATH) -> pd.DataFrame:
    """Rows used for modelling: season_year >= MODEL_START_YEAR and a known yield (the target is never imputed)."""
    df = pd.read_csv(path)
    keep = (df["season_year"] >= MODEL_START_YEAR) & df[TARGET].notna()
    return df[keep].reset_index(drop=True)


def time_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / validation / test by season_year, never by random shuffling.

    A random split would let the model see 2022 while being tested on 2021, which a real forecaster never can.
    """
    year = df["season_year"]
    return {
        "train": df[year <= TRAIN_END_YEAR].reset_index(drop=True),
        "val": df[(year > TRAIN_END_YEAR) & (year <= VAL_END_YEAR)].reset_index(drop=True),
        "test": df[year > VAL_END_YEAR].reset_index(drop=True),
    }


def year_folds(years: pd.Series | np.ndarray, n_folds: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window cross-validation by year.

    For each of the last `n_folds` years Y: train on every row with season_year < Y, validate on season_year == Y.
    Each fold therefore only ever predicts the future from the past, like the real use of the model.
    """
    years = np.asarray(years)
    unique = np.sort(np.unique(years))
    folds = []
    for y in unique[-n_folds:]:
        train_idx = np.flatnonzero(years < y)
        val_idx = np.flatnonzero(years == y)
        folds.append((train_idx, val_idx))
    return folds


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataset frame into model input (all raw columns; pipelines pick their features) and target."""
    return df.drop(columns=[TARGET]), df[TARGET]


# ----------------------------------------------------------------------------------------------------------------
# Transformers
# ----------------------------------------------------------------------------------------------------------------
class RainAnomaly(BaseEstimator, TransformerMixin):
    """Adds rain_anomaly_pct: the season's rainfall compared with that district's usual rainfall for the season.

    "Usual" (the climatology) is the mean seasonal rainfall per district and season, computed in fit() from the
    TRAINING rows only. Computing it from all years would leak information about the test years into training.
    A district-season with no training rainfall falls back to the season's mean over all districts.

    transform() also selects and orders the model features (ALL_FEATURES).
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.climatology_ = X.groupby(["district", "season"])["rain_total_mm"].mean()
        self.season_mean_ = X.groupby("season")["rain_total_mm"].mean()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        keys = pd.MultiIndex.from_arrays([out["district"], out["season"]])
        normal = self.climatology_.reindex(keys).to_numpy(dtype=float)
        fallback = out["season"].map(self.season_mean_).to_numpy(dtype=float)
        normal = np.where(np.isnan(normal), fallback, normal)
        out["rain_anomaly_pct"] = 100.0 * (out["rain_total_mm"].to_numpy(dtype=float) - normal) / normal
        return out[ALL_FEATURES]


class CategoryEncoder(BaseEstimator, TransformerMixin):
    """Encodes district / season / agro_zone in the form each tree library expects.

    mode="category": pandas categorical dtype (LightGBM and XGBoost split on categories natively)
    mode="codes":    integer codes as floats (sklearn trees; an unknown category becomes NaN)
    mode="string":   plain strings (CatBoost encodes them itself; with one_hot_max_size=30 it one-hot encodes
                     these small categories)
    One column stays one column in every mode, so SHAP values line up across models.
    """

    def __init__(self, mode: str = "category"):
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in {"category", "codes", "string"}:
            raise ValueError(f"unknown mode {self.mode!r}")
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Always "fitted": the category levels are fixed in src/config.py, so fit() learns nothing.

        scikit-learn checks this before a sliced pipeline (pipeline[:-1], used for SHAP) may transform data.
        """
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in CATEGORICAL_FEATURES:
            cat = pd.Categorical(out[col].astype(str), categories=CATEGORY_LEVELS[col])
            if self.mode == "category":
                out[col] = cat
            elif self.mode == "codes":
                out[col] = np.where(cat.codes < 0, np.nan, cat.codes).astype(float)
            else:
                out[col] = out[col].astype(str)
        return out


def make_tree_pipeline(estimator, mode: str) -> Pipeline:
    """RainAnomaly (+ feature selection) -> category encoding -> tree model."""
    return Pipeline([("features", RainAnomaly()), ("encode", CategoryEncoder(mode)), ("model", estimator)])


def make_linear_pipeline(estimator) -> Pipeline:
    """RainAnomaly -> one-hot categories + median-imputed, standardised numbers -> linear model.

    Linear models need numbers on similar scales and cannot take missing values, unlike the tree libraries.
    The imputer and scaler are fitted on the training rows only (they are inside the pipeline).
    """
    numeric = NUMERIC_FEATURES + PIPELINE_FEATURES
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ]
    )
    return Pipeline([("features", RainAnomaly()), ("preprocess", preprocess), ("model", estimator)])
