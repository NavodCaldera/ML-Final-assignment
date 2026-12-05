"""Metrics, comparison tables and evaluation plots.

Metrics (all on the original scale, kg/ha, so they are easy to read):
    RMSE  root mean squared error: penalises large misses more (a bad drought-year miss counts a lot). Used to
          choose models, because a big miss in food planning is worse than several small ones.
    MAE   mean absolute error: the typical size of a miss in kg/ha; less sensitive to single large errors.
    MAPE  mean absolute percentage error: the typical miss as a % of the true yield (yields are never near 0,
          so the percentage is well defined).
    R2    share of the variance in yield explained (1 - MSE(model) / MSE(predicting the mean)), i.e.
          1 minus the relative squared error from the course slides.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only: no GUI windows (GUI backends also break when Optuna uses threads)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score

from src.plot_style import BLUE, INK, INK_SECONDARY, NEUTRAL, ORANGE, SEASON_COLORS, apply_style


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """RMSE, MAE, MAPE (%) and R2, rounded for reporting."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 1),
        "mape_pct": round(float(100 * mean_absolute_percentage_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
        "n": int(len(y_true)),
    }


def metrics_table(results: dict[str, dict[str, dict]], split: str) -> pd.DataFrame:
    """results[model][split] -> metrics dict; returns one row per model, sorted by RMSE."""
    rows = {name: r[split] for name, r in results.items() if split in r}
    return pd.DataFrame(rows).T.sort_values("rmse")


def to_markdown(df: pd.DataFrame) -> str:
    """Small markdown table writer (avoids an extra dependency)."""
    cols = [df.index.name or "model"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v:g}" if isinstance(v, float) else str(v) for v in row]) + " |")
    return "\n".join(lines)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------------
# Readable model names for figures and tables.
MODEL_LABELS = {
    "naive": "Naive (same season last year)",
    "linear_regression": "Linear regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "voting_equal": "Voting (equal weights)",
    "voting_weighted": "Voting (CV weights)",
    "stacking": "Stacking (4 models)",
    "stacking_without_xgboost": "Stacking (without XGBoost)",
}


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def plot_model_comparison(table: pd.DataFrame, highlight: str, title: str, path: Path,
                          baselines: tuple[str, ...] = ()) -> None:  # fmt: skip
    """Horizontal bars of RMSE per model: the chosen model blue, baselines orange, other candidates grey."""
    apply_style()
    t = table.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(t) + 1.4))
    colors = [BLUE if n == highlight else ORANGE if n in baselines else NEUTRAL for n in t.index]
    bars = ax.barh([label(n) for n in t.index], t["rmse"], color=colors, height=0.6)
    for bar, value in zip(bars, t["rmse"], strict=True):
        ax.text(bar.get_width() + t["rmse"].max() * 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.0f}",
                va="center", fontsize=9, color=INK_SECONDARY)  # fmt: skip
    handles = [Patch(color=BLUE, label="chosen model"), Patch(color=ORANGE, label="baseline"),
               Patch(color=NEUTRAL, label="other tuned model / ensemble")]  # fmt: skip
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncols=3, frameon=False)
    ax.set_xlabel("RMSE (kg/ha), lower is better")
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_pred_vs_actual(df: pd.DataFrame, pred_col: str, title: str, path: Path) -> None:
    """Scatter of predicted vs actual yield coloured by season, with the y = x line (perfect prediction)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 6))
    for season, grp in df.groupby("season"):
        ax.scatter(grp["yield_kg_per_ha"], grp[pred_col], s=18, alpha=0.75, color=SEASON_COLORS[season],
                   label=season, edgecolors="white", linewidths=0.5)  # fmt: skip
    if "fertilizer_policy_shock" in df:  # ring the crisis seasons: they explain most of the large misses
        shock = df[df["fertilizer_policy_shock"] == 1]
        ax.scatter(shock["yield_kg_per_ha"], shock[pred_col], s=46, facecolors="none", edgecolors=INK,
                   linewidths=0.9, label="fertilizer-crisis season")  # fmt: skip
    lo = min(df["yield_kg_per_ha"].min(), df[pred_col].min()) * 0.95
    hi = max(df["yield_kg_per_ha"].max(), df[pred_col].max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=INK_SECONDARY, linewidth=1, linestyle="--", label="perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual yield (kg/ha)")
    ax.set_ylabel("Predicted yield (kg/ha)")
    ax.legend(loc="upper left")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_residuals_by_year(df: pd.DataFrame, pred_col: str, title: str, path: Path) -> None:
    """Residual (actual - predicted) for every district, one column of dots per season; 0 = perfect."""
    apply_style()
    d = df.assign(resid=df["yield_kg_per_ha"] - df[pred_col])
    d["t"] = d["season_year"] + np.where(d["season"] == "Yala", 0.25, -0.25)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for season, grp in d.groupby("season"):
        ax.scatter(grp["t"], grp["resid"], s=14, alpha=0.7, color=SEASON_COLORS[season], label=season)
    med = d.groupby(["season", "t"])["resid"].median().reset_index()
    for season, grp in med.groupby("season"):
        ax.plot(grp["t"], grp["resid"], color=SEASON_COLORS[season], linewidth=1.5, alpha=0.9)
    ax.axhline(0, color=INK_SECONDARY, linewidth=1)
    ax.set_xlabel("Season year (dots: districts, line: median)")
    ax.set_ylabel("Actual - predicted (kg/ha)")
    ax.legend(loc="lower left", ncols=2)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_district_error(df: pd.DataFrame, pred_col: str, title: str, path: Path) -> None:
    """Mean absolute error per district, sorted, so the hardest districts stand out."""
    apply_style()
    mae = (df["yield_kg_per_ha"] - df[pred_col]).abs().groupby(df["district"]).mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(mae.index, mae.values, color=BLUE, height=0.65)
    ax.axvline(mae.mean(), color=ORANGE, linewidth=1.5, linestyle="--", label=f"average {mae.mean():.0f} kg/ha")
    ax.set_xlabel("Mean absolute error (kg/ha)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)
