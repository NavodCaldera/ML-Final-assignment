"""Data loading, price metrics and the results report shared by every modelling script.

Metrics (PLAN section 9). Models predict log price; errors are reported back in rupees so they are easy to read:
    mae_lkr     mean absolute error in LKR (typical miss in rupees)
    rmse_lkr    root mean squared error in LKR (punishes big misses)
    mape        mean absolute percentage error, as a fraction (0.10 = 10 %)
    median_ape  median absolute percentage error (half the cars are predicted closer than this)
    r2_log      R^2 on log price (share of the variance of log price explained)
    rmse_log    RMSE on log price: the model-selection score (about the typical relative error)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, TARGET

DATA_PATH = PROCESSED_DIR / "used_cars_lk.csv"
FULL_PATH = PROCESSED_DIR / "used_cars_lk_full.parquet"
ALL_TIERS = ("TIER1", "TIER2", "TIER3")


def features_for(tiers=ALL_TIERS) -> list[str]:
    """Feature names of the given tiers (config.TIER1 / TIER2 / TIER3), in tier order."""
    return [f for tier in tiers for f in getattr(config, tier)]


def price_metrics(log_true, log_pred) -> dict[str, float]:
    """Metrics in rupees (after exp) plus R^2 and RMSE on log price."""
    lt, lp = np.asarray(log_true, dtype=float), np.asarray(log_pred, dtype=float)
    t, p = np.exp(lt), np.exp(lp)
    ape = np.abs(p - t) / t
    ss_tot = float(np.sum((lt - lt.mean()) ** 2))
    r2 = 1 - float(np.sum((lt - lp) ** 2)) / ss_tot if len(lt) > 1 and ss_tot > 0 else float("nan")
    return {
        "mae_lkr": float(np.mean(np.abs(p - t))),
        "rmse_lkr": float(np.sqrt(np.mean((p - t) ** 2))),
        "mape": float(np.mean(ape)),
        "median_ape": float(np.median(ape)),
        "r2_log": r2,
        "rmse_log": float(np.sqrt(np.mean((lt - lp) ** 2))),
        "n": int(len(lt)),
    }


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_split(name: str, tiers=ALL_TIERS, features: list[str] | None = None, path: Path = DATA_PATH,
               data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:  # fmt: skip
    """(X, y, groups) for a split ("train", "validation", "test" or e.g. "train+validation").

    X holds the features of `tiers` (or the explicit `features` list), y = log_price, groups = dup_group.
    """
    df = load_data(path) if data is None else data
    rows = df[df["split"].isin(name.split("+"))]
    if "price_outlier" in rows.columns:  # D52: drop flagged TRAIN rows only; validation / test stay untouched
        rows = rows[~(rows["price_outlier"].astype(bool) & (rows["split"] == "train"))]
    rows = rows.reset_index(drop=True)
    cols = features if features is not None else features_for(tiers)
    return rows[cols].copy(), rows[TARGET].astype(float), rows["dup_group"]


def _clean_json(obj):
    """NaN / inf -> None and numpy scalars -> Python, so the JSON stays valid."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(obj), indent=2), encoding="utf-8")


def read_json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def segment_errors(df: pd.DataFrame, by: str, true_col: str = "log_price", pred_col: str = "log_pred") -> dict:
    """{segment: {"n", "mape", "median_ape"}} for per-segment error tables."""
    out = {}
    for key, grp in df.groupby(by, observed=True):
        ape = np.abs(np.exp(grp[pred_col]) - np.exp(grp[true_col])) / np.exp(grp[true_col])
        out[str(key)] = {"n": int(len(grp)), "mape": float(ape.mean()), "median_ape": float(ape.median())}
    return out


# ---------------------------------------------------------------------------------------------------------------
# reports/results.md: written only from the JSON files in models/ (CLAUDE.md hard rule 1)
# ---------------------------------------------------------------------------------------------------------------
def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if kind == "lkr":
        return f"{v:,.0f}"
    if kind == "pct":
        return f"{100 * v:.1f} %"
    return f"{v:.3f}"


_COLS = [("mae_lkr", "MAE (LKR)", "lkr"), ("rmse_lkr", "RMSE (LKR)", "lkr"), ("mape", "MAPE", "pct"),
         ("median_ape", "Median APE", "pct"), ("r2_log", "R² (log)", "num"), ("rmse_log", "RMSE (log)", "num"),
         ("n", "n", "int")]  # fmt: skip


def metrics_table(rows: dict[str, dict]) -> str:
    lines = ["| model | " + " | ".join(c[1] for c in _COLS) + " |", "|---" * (len(_COLS) + 1) + "|"]
    for name, m in rows.items():
        cells = [str(m.get(k)) if kind == "int" else _fmt(m.get(k), kind) for k, _, kind in _COLS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results_md(models_dir: Path = MODELS_DIR, out: Path = REPORTS_DIR / "results.md") -> str:
    """Compose reports/results.md from whatever JSON results exist. Every number is copied from a JSON file."""
    base = read_json(models_dir / "metrics_baselines.json")
    tuning = read_json(models_dir / "tuning_results.json")
    metrics = read_json(models_dir / "metrics.json")
    ablation = read_json(models_dir / "ablation.json")
    parts = ["# Results", "",
             "_Generated by `src/models/evaluate.py::write_results_md` from the JSON files in `models/`. "
             "Do not edit by hand; re-run `python -m src.models.pipeline`._", ""]  # fmt: skip

    if base or metrics:
        rows = {f"{k} (baseline)": v for k, v in (base or {}).get("validation", {}).items()}
        rows.update((metrics or {}).get("validation", {}))
        parts += ["## Validation (fit on train, scored on validation)", "", metrics_table(rows), ""]
        if base and base.get("settings"):
            parts += [f"Baseline settings: `{json.dumps(base['settings'])}`", ""]
    if tuning:
        parts += ["## Tuning (Optuna, GroupKFold(5) on dup_group inside train)", "",
                  "| model | trials | best CV RMSE (log) | seconds |", "|---|---|---|---|"]  # fmt: skip
        for name, t in tuning.items():
            parts.append(f"| {name} | {t.get('n_trials')} | {_fmt(t.get('best_cv_rmse'), 'num')} | "
                         f"{t.get('seconds')} |")  # fmt: skip
        parts.append("")
    if metrics and metrics.get("test"):
        parts += [f"## Test (scored once): chosen model `{metrics.get('chosen')}`, refit on train + validation", "",
                  metrics_table({metrics.get("chosen", "chosen"): metrics["test"]}), ""]  # fmt: skip
        if metrics.get("stacking_weights"):
            parts += [f"Stacking meta-model: `{json.dumps(metrics['stacking_weights'])}`", ""]
        for seg, table in (metrics.get("test_segments") or {}).items():
            parts += [f"Test error by {seg}:", "", "| segment | n | MAPE | median APE |", "|---|---|---|---|"]
            parts += [f"| {k} | {v['n']} | {_fmt(v['mape'], 'pct')} | {_fmt(v['median_ape'], 'pct')} |"
                      for k, v in table.items()]  # fmt: skip
            parts.append("")
    if metrics and metrics.get("intervals"):
        iv = metrics["intervals"]
        parts += ["## Price range (LightGBM q10 / q90 quantile models + monotonic q50, CQR on validation)", "",
                  f"- target coverage: {_fmt(iv.get('target'), 'pct')}",
                  f"- test coverage after CQR: {_fmt(iv.get('coverage'), 'pct')} "
                  f"(before CQR: {_fmt(iv.get('coverage_before_cqr'), 'pct')})",
                  f"- mean range width on test: Rs. {_fmt(iv.get('mean_width_lkr'), 'lkr')}",
                  f"- CQR offset (log space): {_fmt(iv.get('cqr_offset'), 'num')}", ""]  # fmt: skip
    if ablation:
        parts += ["## Ablation (same tuned LightGBM, GroupKFold(5) CV on train)", "",
                  metrics_table({k: v["cv"] for k, v in ablation.get("tiers", {}).items()}), ""]  # fmt: skip
        for k, v in ablation.get("tiers", {}).items():
            parts.append(f"- {k}: {len(v['features'])} features; excise available for "
                         f"{_fmt(v.get('excise_available_share'), 'pct')} of train rows")  # fmt: skip
        if ablation.get("note"):
            parts += ["", ablation["note"]]
        leak = ablation.get("leakage_check")
        if leak:
            parts += ["", "## Leakage check (all cleaned listings incl. duplicates, train split only)", ""]
            if leak.get("skipped"):
                parts.append(f"Skipped: {leak['skipped']}")
            else:
                parts += [metrics_table({"grouped CV (dup_group)": leak["grouped_cv"],
                                         "random CV (duplicates may leak)": leak["random_cv"]}), "",
                          f"{leak['n_listings']} listings in {leak['n_groups']} duplicate groups. "
                          + leak.get("note", "")]  # fmt: skip
        parts.append("")
    text = "\n".join(parts) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text
