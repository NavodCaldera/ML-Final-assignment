"""SHAP explanations of the final model (PLAN section 9, Task 9).

Exact TreeSHAP, in log-price space:
    LightGBM pipeline  LightGBM's own TreeSHAP (predict(..., pred_contrib=True)) on the prep step's output;
                       identical to shap.TreeExplainer(pipe.named_steps["model"]) on that frame.
    CatBoost pipeline  CatBoost's ShapValues.
    voting / stacking  SHAP values are linear in the model, so the ensemble's values are the weighted sum of the
                       members' values (and its base value the weighted sum of the bases, plus the stacking
                       intercept). Efficiency still holds: base + sum(SHAP) = prediction, checked in the tests.
A SHAP value of +0.05 means the feature pushes this car's price up by about exp(0.05) - 1 = 5 %.

`shap_values_for(model, X)` is reused by the app. main() writes reports/figures/shap_*.png and reports/shap_notes.md
for the final model on the test cars (explaining predictions only; no model is changed).

Run from the project folder (after train):
    python -m src.explain.shap_analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor
from sklearn.pipeline import Pipeline

from src.models.preprocess import GroupStackingRegressor


def _pipeline_shap(pipe: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    from catboost import CatBoostRegressor, Pool
    from lightgbm import LGBMRegressor

    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = prep.transform(X)
    if isinstance(model, LGBMRegressor):
        contrib = model.predict(Xt, pred_contrib=True)
    elif isinstance(model, CatBoostRegressor):
        contrib = model.get_feature_importance(Pool(Xt, cat_features=list(prep.cat_features_)), type="ShapValues")
    else:
        raise TypeError(f"no TreeSHAP route for {type(model).__name__}")
    contrib = np.asarray(contrib, dtype=float)
    return contrib[:, :-1], contrib[:, -1]


def _shap_arrays(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(model, Pipeline):
        return _pipeline_shap(model, X)
    if isinstance(model, GroupStackingRegressor):
        intercept, weights = model.combination()
        members = list(zip(model.member_names, model.estimators_, strict=True))
    elif isinstance(model, VotingRegressor):
        names = [name for name, _ in model.estimators]
        raw = model.weights if model.weights is not None else [1.0] * len(names)
        weights = {n: w / sum(raw) for n, w in zip(names, raw, strict=True)}
        intercept, members = 0.0, list(zip(names, model.estimators_, strict=True))
    else:
        raise TypeError(f"cannot explain {type(model).__name__}")
    phi = np.zeros(X.shape)
    base = np.full(len(X), intercept)
    for name, member in members:
        member_phi, member_base = _pipeline_shap(member, X)
        phi += weights[name] * member_phi
        base += weights[name] * member_base
    return phi, base


def shap_values_for(model, X: pd.DataFrame, return_base: bool = False):
    """SHAP contributions in log-price space: DataFrame (index X.index, columns = raw feature names).

    With return_base=True also returns the base values (np.ndarray, one per row); base + row sum = prediction.
    """
    phi, base = _shap_arrays(model, X)
    frame = pd.DataFrame(phi, columns=list(X.columns), index=X.index)
    return (frame, base) if return_base else frame


# ---------------------------------------------------------------------------------------------------------------
# Figures and notes
# ---------------------------------------------------------------------------------------------------------------
def _numeric_view(X: pd.DataFrame) -> pd.DataFrame:
    """Categoricals as integer codes (for beeswarm colouring); numbers unchanged."""
    out = X.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.Categorical(out[col].astype(object)).codes.astype(float)
            out.loc[out[col] < 0, col] = np.nan
    return out.astype(float)


def _save(fig_path) -> None:
    import matplotlib.pyplot as plt

    plt.gcf().savefig(fig_path, bbox_inches="tight", dpi=120)
    plt.close("all")


def main() -> dict:
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR
    from src.models.evaluate import features_for, load_split, read_json, save_json

    model = joblib.load(MODELS_DIR / "final_model.joblib")
    metrics = read_json(MODELS_DIR / "metrics.json") or {}
    feats = read_json(MODELS_DIR / "feature_list.json") or features_for()
    X, y, _ = load_split("test", features=feats)
    phi, base = shap_values_for(model, X, return_base=True)
    pred = base + phi.sum(axis=1).to_numpy()
    gap = float(np.max(np.abs(pred - model.predict(X))))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    numeric = _numeric_view(X)
    exp_num = shap.Explanation(values=phi.to_numpy(), base_values=base, data=numeric.to_numpy(), feature_names=feats)
    shap.plots.bar(exp_num, max_display=15, show=False)
    plt.title("Mean |SHAP| on test cars (log price)")
    _save(FIGURES_DIR / "shap_bar.png")
    shap.plots.beeswarm(exp_num, max_display=15, show=False)
    plt.title("SHAP values on test cars (log price; categoricals coloured by code)")
    _save(FIGURES_DIR / "shap_beeswarm.png")

    resid = y.to_numpy() - pred  # > 0: the model under-estimates the asking price
    price = np.exp(y.to_numpy())
    cases = {
        "typical": int(np.argmin(np.abs(price - np.median(price)))),
        "under": int(np.argmax(resid)),
        "over": int(np.argmin(resid)),
    }
    raw = X.astype(object).where(X.notna(), "n/a")
    for name, i in cases.items():
        e = shap.Explanation(values=phi.to_numpy()[i], base_values=base[i], data=raw.to_numpy()[i], feature_names=feats)
        shap.plots.waterfall(e, max_display=12, show=False)
        plt.title(f"{name}: asking Rs. {price[i]:,.0f}, predicted Rs. {np.exp(pred[i]):,.0f}")
        _save(FIGURES_DIR / f"shap_waterfall_{name}.png")

    excise_ok = "excise_estimate_lkr" in feats and X["excise_estimate_lkr"].notna().sum() >= 2
    if excise_ok:
        j = feats.index("excise_estimate_lkr")
        shap.plots.scatter(exp_num[:, j], show=False)
        plt.title("SHAP dependence: excise_estimate_lkr")
        _save(FIGURES_DIR / "shap_dependence_excise.png")
    else:
        stale = FIGURES_DIR / "shap_dependence_excise.png"
        if stale.exists():
            stale.unlink()

    mean_abs = phi.abs().mean().sort_values(ascending=False)
    summary = {
        "model": metrics.get("chosen", type(model).__name__), "n_test": int(len(X)),
        "efficiency_max_gap": gap, "mean_base_value": float(np.mean(base)),
        "mean_abs_shap": {k: float(v) for k, v in mean_abs.items()},
        "cases": {k: {"row": i, "asking_lkr": float(price[i]), "predicted_lkr": float(np.exp(pred[i])),
                      "top": {f: float(phi.iloc[i][f]) for f in phi.iloc[i].abs().nlargest(5).index}}
                  for k, i in cases.items()},
        "excise_dependence_plot": bool(excise_ok),
    }  # fmt: skip
    save_json(summary, MODELS_DIR / "shap_summary.json")

    lines = ["# SHAP notes", "",
             "_Generated by `src/explain/shap_analysis.py` from the final model and the test cars. Values are in "
             "log-price space: +0.05 is about +5 % on the price._", "",
             f"- Model explained: `{summary['model']}`, {summary['n_test']} test cars.",
             f"- Efficiency check (base + sum of SHAP = prediction): max gap {gap:.2e}.",
             f"- Mean base value: {summary['mean_base_value']:.4f} (Rs. {np.exp(summary['mean_base_value']):,.0f}).",
             "", "## Global importance (mean |SHAP|)", "", "| feature | mean abs SHAP |", "|---|---|"]  # fmt: skip
    lines += [f"| {k} | {v:.4f} |" for k, v in mean_abs.items()]
    lines += ["", "## Local cases (figures `shap_waterfall_*.png`)", ""]
    for k, c in summary["cases"].items():
        top = ", ".join(f"{f} {v:+.3f}" for f, v in c["top"].items())
        lines.append(f"- **{k}**: asking Rs. {c['asking_lkr']:,.0f}, predicted Rs. {c['predicted_lkr']:,.0f}; "
                     f"largest contributions: {top}")  # fmt: skip
    lines += ["", "## Tax feature", ""]
    lines.append("`shap_dependence_excise.png` shows how the excise estimate moves the prediction."
                 if excise_ok else
                 "No dependence plot: `excise_estimate_lkr` is missing for (almost) every test car, so its SHAP "
                 "value is 0 and the tax effect cannot be shown yet.")  # fmt: skip
    (REPORTS_DIR / "shap_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SHAP: {len(X)} test cars, efficiency gap {gap:.1e}; top features {list(mean_abs.index[:5])}")
    return summary


if __name__ == "__main__":
    main()
