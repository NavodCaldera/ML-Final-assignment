"""Plotting helpers for the EDA notebook (notebooks/01_eda.ipynb).

Every function takes a DataFrame of TRAIN rows only, draws one figure and saves it as
`reports/figures/eda_<name>.png`. The functions must not crash on small or odd data (one model, a few rows,
an all-missing excise column), because the dataset grows between runs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter

from src.config import FIGURES_DIR, PROCESSED_DIR, TIER2

DATASET_PATH = PROCESSED_DIR / "used_cars_lk.csv"
DPI = 150

# Categorical slots (fixed order, never cycled). Scatter plots use at most three, the rest fold into "other".
SERIES = ["#257de0", "#f47230", "#00b894"]
OTHER = "#9c9c9c"
NEUTRAL = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
FLAG_COLUMNS = [c for c in TIER2 if c != "owners_n"]  # owners_n is a count, the rest are 0/1 claims


def style() -> None:
    """Quiet, readable defaults shared by every EDA figure."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def load(path: Path = DATASET_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def train_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"] == "train"].copy()


def _save(fig: plt.Figure, name: str, out_dir: Path | None) -> Path:
    out_dir = Path(out_dir) if out_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eda_{name}.png"
    fig.savefig(path)
    return path


def _millions_axis(ax: plt.Axes, axis: str = "y", log: bool = True) -> None:
    """Price axis in Rs. millions; log scale with 1-2-5 ticks when the range allows it."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    if log:
        (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
        target.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        target.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
        target.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _no_data(ax: plt.Axes, message: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color=TEXT_2, wrap=True,
            transform=ax.transAxes)


def _price_m(df: pd.DataFrame) -> pd.Series:
    return df["price_lkr"] / 1e6


def _fuel_groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str]]:
    """Up to three most common fuel types get a colour; anything else folds into 'other' (grey)."""
    fuel = df["fuel_type"].fillna("unknown")
    order = fuel.value_counts().index.tolist()
    keep = order[:3] if len(order) <= 3 else order[:2]  # with >3 types: two named + "other"
    groups = [(f, df[fuel == f], SERIES[i]) for i, f in enumerate(keep)]
    rest = df[~fuel.isin(keep)]
    if len(rest):
        groups.append(("other", rest, OTHER))
    return groups


# --------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------
def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()})
    out["missing_pct"] = (100 * out["missing"] / max(len(df), 1)).round(1)
    return out


def split_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Listings per model and split (counts only; no target values from validation/test are used)."""
    table = pd.crosstab(df["make"] + " " + df["model"], df["split"], margins=True, margins_name="total")
    cols = [c for c in ["train", "validation", "test", "total"] if c in table.columns]
    return table[cols].sort_values("total", ascending=False)


def flag_summary(train: pd.DataFrame) -> pd.DataFrame:
    """Share of train listings with each seller claim, and the raw median price difference (with vs without)."""
    rows = []
    for flag in FLAG_COLUMNS:
        if flag not in train:
            continue
        on = train[flag].fillna(0).astype(int) == 1
        n_on, n_off = int(on.sum()), int((~on).sum())
        uplift = np.nan
        if n_on and n_off:
            uplift = float(np.exp(train.loc[on, "log_price"].median() - train.loc[~on, "log_price"].median()) - 1)
        rows.append({"flag": flag, "n_with": n_on, "share": n_on / max(len(train), 1), "median_uplift": uplift})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------------------
def fig_missingness(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    miss = train.isna().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, max(3.0, 0.24 * len(miss) + 1)))
    colors = [NEUTRAL if v > 0 else GRID for v in miss.values]
    ax.barh(miss.index, miss.values, color=colors, height=0.7)
    for i, v in enumerate(miss.values):
        if v > 0:
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Share of train listings with the value missing")
    ax.set_title(f"Missing values per column (train, n = {len(train):,})")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, "missingness", out_dir)
    return fig


def fig_target_distribution(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = min(40, max(5, len(train) // 5))
    a.hist(_price_m(train), bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.8)
    a.set_xlabel("Asking price (Rs. M)")
    a.set_ylabel("Listings")
    a.set_title("Asking price")
    b.hist(train["log_price"], bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.8)
    b.set_xlabel("log(price in Rs.)  - the model target")
    b.set_title("Log asking price")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Target distribution (train, n = {len(train):,})", fontweight="bold")
    fig.tight_layout()
    _save(fig, "target_distribution", out_dir)
    return fig


def fig_price_vs_age_by_fuel(train: pd.DataFrame, out_dir: Path | None = None, seed: int = 0) -> plt.Figure:
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, part, color in _fuel_groups(train):
        jitter = rng.uniform(-0.25, 0.25, len(part))  # age is whole years; jitter only to separate points
        ax.scatter(part["age"] + jitter, _price_m(part), s=18, alpha=0.6, color=color,
                   edgecolor="white", linewidth=0.4, label=f"{label} (n = {len(part):,})")
        med = part.groupby("age")["price_lkr"].median() / 1e6
        if len(med) >= 2:
            ax.plot(med.index, med.values, color=color, linewidth=2)
    _millions_axis(ax)
    ax.set_xlabel("Age in years (scrape year - year of manufacture), jittered")
    ax.set_ylabel("Asking price (Rs. M, log scale)")
    ax.set_title("Price vs age by fuel type (lines = median per age)")
    ax.legend(title="Fuel type", loc="upper right")
    _save(fig, "price_vs_age_by_fuel", out_dir)
    return fig


def fig_price_vs_mileage(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    data = train.dropna(subset=["mileage_km"])
    fig, ax = plt.subplots(figsize=(8, 5))
    if data.empty:
        _no_data(ax, "No mileage values in the train split")
    else:
        km = data["mileage_km"] / 1000
        sc = ax.scatter(km, _price_m(data), c=data["age"], cmap="Blues", vmin=data["age"].min() - 3,
                        s=18, alpha=0.8, edgecolor="white", linewidth=0.4)
        fig.colorbar(sc, ax=ax, label="Age (years)", fraction=0.04, pad=0.02)
        if len(data) >= 20:  # median price per mileage decile
            bins = pd.qcut(km, q=min(10, len(data) // 10), duplicates="drop")
            med = data.groupby(bins, observed=True).agg(km=("mileage_km", "median"), price=("price_lkr", "median"))
            ax.plot(med["km"] / 1000, med["price"] / 1e6, color=TEXT, linewidth=2, label="median per mileage decile")
            ax.legend(loc="upper right")
        _millions_axis(ax)
        ax.set_xlabel("Mileage ('000 km)")
        ax.set_ylabel("Asking price (Rs. M, log scale)")
    n_missing = int(train["mileage_km"].isna().sum())
    ax.set_title(f"Price vs mileage, coloured by age (n = {len(data):,}; {n_missing} without mileage)")
    _save(fig, "price_vs_mileage", out_dir)
    return fig


def fig_price_by_model(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    name = train["make"] + " " + train["model"]
    order = train.assign(name=name).groupby("name")["price_lkr"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.42 * len(order) + 1.2)))
    data = [_price_m(train[name == m]).values for m in order]
    ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=True,
               boxprops={"facecolor": "#d6e6f8", "edgecolor": NEUTRAL},
               medianprops={"color": NEUTRAL, "linewidth": 2},
               whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_2, "markeredgecolor": "none"})
    ax.set_yticks(range(1, len(order) + 1), [f"{m}  (n = {len(d)})" for m, d in zip(order, data, strict=True)])
    _millions_axis(ax, axis="x")
    ax.set_xlabel("Asking price (Rs. M, log scale)")
    ax.set_title("Price by model (train), sorted by median")
    ax.grid(axis="y", visible=False)
    _save(fig, "price_by_model", out_dir)
    return fig


def fig_excise_vs_log_price(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    data = train.dropna(subset=["excise_estimate_lkr"]) if "excise_estimate_lkr" in train else train.iloc[0:0]
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(data) < 2:
        _no_data(ax, "Excise estimate not available yet\n(the gazette tax table has no usable rates for these rows)")
        ax.set_title("Excise estimate vs log price")
    else:
        for label, part, color in _fuel_groups(data):
            ax.scatter(part["excise_estimate_lkr"] / 1e6, part["log_price"], s=18, alpha=0.6, color=color,
                       edgecolor="white", linewidth=0.4, label=f"{label} (n = {len(part):,})")
        ax.set_xlabel("Excise estimate if imported today (Rs. M)")
        ax.set_ylabel("log(asking price in Rs.)")
        ax.legend(title="Fuel type")
        share = len(data) / max(len(train), 1)
        ax.set_title(f"Excise estimate vs log price ({share:.0%} of train rows have an estimate)")
    _save(fig, "excise_vs_log_price", out_dir)
    return fig


def fig_text_flags(train: pd.DataFrame, out_dir: Path | None = None) -> plt.Figure:
    summary = flag_summary(train)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    if summary.empty:
        _no_data(a, "No seller-claim flags")
        _no_data(b, "")
    else:
        y = np.arange(len(summary))
        a.barh(y, summary["share"], color=NEUTRAL, height=0.6)
        for i, (s, n) in enumerate(zip(summary["share"], summary["n_with"], strict=True)):
            a.text(s + 0.01, i, f"{s:.0%} (n = {n})", va="center", fontsize=8, color=TEXT)
        a.set_yticks(y, summary["flag"])
        a.set_xlim(0, max(0.3, summary["share"].max() * 1.35))
        a.xaxis.set_major_formatter(PercentFormatter(1.0))
        a.set_title("Share of train listings with the claim")
        upl = summary["median_uplift"].fillna(0)
        colors = [SERIES[0] if v >= 0 else SERIES[1] for v in upl]
        b.barh(y, upl, color=colors, height=0.6)
        b.axvline(0, color=TEXT_2, linewidth=0.8)
        for i, (v, n) in enumerate(zip(summary["median_uplift"], summary["n_with"], strict=True)):
            txt = "n/a" if pd.isna(v) else f"{v:+.0%}" + (" (few rows)" if n < 10 else "")
            x = 0.0 if pd.isna(v) else float(v)
            b.text(x, i, f"  {txt}  ", va="center", ha="right" if x < 0 else "left", fontsize=8, color=TEXT)
        span = max(0.1, float(upl.abs().max()))
        b.set_xlim(min(0.0, float(upl.min())) - 1.0 * span * (upl.min() < 0), max(0.0, float(upl.max())) + 0.6 * span)
        b.xaxis.set_major_formatter(PercentFormatter(1.0))
        b.set_title("Raw median price difference, with vs without\n(not adjusted for age or model)")
        for ax in (a, b):
            ax.grid(axis="y", visible=False)
    fig.suptitle("Seller claims mined from the listing text (unverified)", fontweight="bold")
    fig.tight_layout()
    _save(fig, "text_flags", out_dir)
    return fig


REQUIRED_FIGURES = [
    "price_vs_age_by_fuel", "price_vs_mileage", "price_by_model", "excise_vs_log_price", "missingness",
]
