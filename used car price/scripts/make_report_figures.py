"""Extra report figures drawn from results already saved (no model is fitted or re-scored here).

Reads reports/cleaning_summary.json, models/metrics.json, models/metrics_baselines.json and
models/predictions_test.csv (the chosen model's test predictions, written when the test set was scored once) and
writes reports/figures/eval_*.png and data_funnel.png for the report.

Run from the project folder:  python scripts/make_report_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eda import _millions_axis, style  # noqa: E402

FIG = ROOT / "reports" / "figures"
BLUE, ORANGE, GREY, TEXT_2 = "#257de0", "#f47230", "#9c9c9c", "#666666"
NAMES = {"median_lookup": "Median lookup", "linear_regression": "Linear regression", "decision_tree": "Decision tree",
         "lightgbm": "LightGBM (monotonic)", "catboost": "CatBoost", "voting": "Voting", "stacking": "Stacking"}


def _load(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def data_funnel(c: dict) -> None:
    r = c["removed_by_reason"]
    excluded = r.get("excluded_model_too_few_listings", 0)
    stages = [
        ("Parsed listings", c["parsed_rows"]),
        ("After cleaning", c["clean_rows"]),
        ("After removing duplicates", c["clean_rows"] - c["duplicate_listings_removed"]),
        ("Made 2000 or later", c["scope"]["rows_before"] - c["scope"]["removed"]),
        ("After model rules (final)", c["final_rows"]),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
    labels, vals = zip(*stages, strict=True)
    y = np.arange(len(stages))[::-1]
    a.barh(y, vals, color=[BLUE] * (len(stages) - 1) + [ORANGE], height=0.6)
    for yi, v in zip(y, vals, strict=True):
        a.text(v + 120, yi, f"{v:,}", va="center", fontsize=9, color=TEXT_2)
    a.set_yticks(y, labels)
    a.set_xlim(0, max(vals) * 1.15)
    a.set_title("From scraped listings to the dataset")
    a.grid(axis="y", visible=False)
    reasons = {"Price missing": r.get("price_missing", 0), "Model with too few ads": excluded,
               "Duplicate listing": c["duplicate_listings_removed"], "Made before 2000": c["scope"]["removed"],
               "Year invalid": r.get("yom_invalid", 0), "Brand new (not used)": r.get("brand_new", 0),
               "Price below minimum": r.get("price_below_min", 0), "Impossible mileage": r.get("mileage_impossible", 0),
               "Year after production end": r.get("yom_after_production_end", 0)}
    reasons = dict(sorted(reasons.items(), key=lambda kv: kv[1]))
    yb = np.arange(len(reasons))
    b.barh(yb, list(reasons.values()), color=GREY, height=0.6)
    for yi, v in zip(yb, reasons.values(), strict=True):
        b.text(v + 25, yi, f"{v:,}", va="center", fontsize=9, color=TEXT_2)
    b.set_yticks(yb, list(reasons))
    b.set_xlim(0, max(reasons.values()) * 1.18)
    b.set_title("Rows removed, by reason")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "data_funnel")


def val_comparison(m: dict, base: dict) -> None:
    rows = [(NAMES.get(k, k), v["mape"] * 100, "base") for k, v in base["validation"].items()]
    rows += [(NAMES.get(k, k), v["mape"] * 100, "chosen" if k == m["chosen"] else "model")
             for k, v in m["validation"].items()]
    rows.sort(key=lambda r: -r[1])
    colors = {"base": GREY, "model": BLUE, "chosen": ORANGE}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[colors[r[2]] for r in rows], height=0.6)
    for yi, r in zip(y, rows, strict=True):
        ax.text(r[1] + 0.05, yi, f"{r[1]:.2f} %", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, [r[0] + (" (chosen)" if r[2] == "chosen" else "") for r in rows])
    ax.set_xlabel("Validation MAPE (%), lower is better")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
    ax.set_title(f"Validation error: baselines (grey) vs tuned models, {m['validation'][m['chosen']]['n']} cars")
    ax.grid(axis="y", visible=False)
    _save(fig, "eval_val_comparison")


def pred_vs_actual(p: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    a, q = p["price_lkr"] / 1e6, p["pred_lkr"] / 1e6
    lo, hi = min(a.min(), q.min()) * 0.9, max(a.max(), q.max()) * 1.1
    xs = np.geomspace(lo, hi, 50)
    ax.fill_between(xs, xs * 0.9, xs * 1.1, color=BLUE, alpha=0.08, lw=0, label="within ±10 %")
    ax.plot(xs, xs, color=TEXT_2, lw=1, ls="--", label="perfect prediction")
    ax.scatter(a, q, s=10, color=BLUE, alpha=0.55, lw=0, label=f"test cars (n = {len(p)})")
    _millions_axis(ax, "x")
    _millions_axis(ax, "y")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Asking price (Rs. M, log scale)")
    ax.set_ylabel("Predicted price (Rs. M, log scale)")
    within = float((p["ape"] <= 0.10).mean())
    ax.set_title(f"Test set: predicted vs asking price ({within:.0%} within ±10 %)")
    ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, "eval_pred_vs_actual")


def error_distribution(p: pd.DataFrame) -> None:
    err = (p["pred_lkr"] / p["price_lkr"] - 1) * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    a.hist(err.clip(-30, 30), bins=np.arange(-30, 31, 2), color=BLUE, edgecolor="white", linewidth=1)
    a.axvline(0, color=TEXT_2, lw=1, ls="--")
    a.set_xlabel("Prediction error (%): above 0 = predicted higher than asked (clipped at ±30)")
    a.set_ylabel("Test cars")
    a.set_title(f"Signed error: median {err.median():+.1f} %, no strong bias")
    order = ["< 5M", "5-10M", "10-20M", ">= 20M"]
    bands = [b_ for b_ in order if b_ in set(p["price_band"])]
    data = [(p.loc[p["price_band"] == b_, "ape"] * 100).clip(upper=40) for b_ in bands]
    bp = b.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                   flierprops={"marker": "o", "markersize": 3, "markerfacecolor": GREY, "markeredgecolor": "none"},
                   medianprops={"color": ORANGE, "linewidth": 2})
    for box in bp["boxes"]:
        box.set(facecolor="#dbe9fa", edgecolor=BLUE)
    b.set_yticks(range(1, len(bands) + 1), [f"Rs {b_} (n = {len(d)})" for b_, d in zip(bands, data, strict=True)])
    b.set_xlabel("Absolute error (%), clipped at 40")
    b.set_title("Error by price band (orange = median)")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "eval_error_distribution")


def by_model(m: dict) -> None:
    seg = m["test_segments"]["model"]
    cov = m["intervals"]["per_model"]
    names = sorted(seg, key=lambda k: seg[k]["mape"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(names))
    vals = [seg[k]["mape"] * 100 for k in names]
    a.barh(y, vals, color=[GREY if seg[k]["n"] < 20 else BLUE for k in names], height=0.6)
    for yi, k, v in zip(y, names, vals, strict=True):
        a.text(v + 0.1, yi, f"{v:.1f} %  (n = {seg[k]['n']})", va="center", fontsize=8.5, color=TEXT_2)
    a.set_yticks(y, names)
    a.set_xlim(0, max(vals) * 1.45)
    a.set_xlabel("Test MAPE (%); grey = fewer than 20 test cars, unreliable")
    a.set_title("Test error by car model")
    a.grid(axis="y", visible=False)
    g = [cov.get(k, {}).get("coverage_global", np.nan) * 100 for k in names]
    md = [cov.get(k, {}).get("coverage_mondrian", np.nan) * 100 for k in names]
    for yi, x0, x1 in zip(y, g, md, strict=True):
        b.plot([x0, x1], [yi, yi], color=GREY, lw=1.5)
    b.scatter(g, y, s=36, color=GREY, label="one global offset", zorder=3)
    b.scatter(md, y, s=36, color=ORANGE, label="per-model offset (used)", zorder=3)
    target = m["intervals"]["target"] * 100
    b.axvline(target, color=TEXT_2, lw=1, ls="--")
    b.text(target + 0.5, len(names) - 0.4, f"target {target:.0f} %", fontsize=8.5, color=TEXT_2)
    b.set_xlabel("Share of test cars inside their q10-q90 range (%)")
    b.set_title("Price-range coverage by car model")
    b.legend(loc="lower left", fontsize=8.5)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "eval_by_model")


def main() -> None:
    style()
    m, base = _load("models/metrics.json"), _load("models/metrics_baselines.json")
    preds = pd.read_csv(ROOT / "models" / "predictions_test.csv")
    data_funnel(_load("reports/cleaning_summary.json"))
    val_comparison(m, base)
    pred_vs_actual(preds)
    error_distribution(preds)
    by_model(m)
    print("Wrote data_funnel and eval_* figures to", FIG)


if __name__ == "__main__":
    main()
