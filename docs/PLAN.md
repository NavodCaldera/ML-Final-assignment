# Project Plan: PaddyCast LK

CM3720 Machine Learning, individual final assignment. Deadline: **6 December 2026**.

> The first idea (CBSL daily food prices) was replaced by this project on 5 Dec 2026. The reasons are in
> [DECISIONS.md](DECISIONS.md) (D1).

## Goal

Predict the **average paddy yield (kg/ha)** for each Sri Lankan district and season (Maha / Yala). Inputs are seasonal
weather, the irrigation mix, sown extent and past yields. The model is a tuned stacking or voting ensemble of
gradient-boosted trees, explained with SHAP and served in a public Streamlit app.

## How the brief's requirements are met

| Requirement | How it is met |
|---|---|
| Local Sri Lankan dataset | Department of Census and Statistics (DCS) paddy statistics by district and season, plus NASA POWER weather at district points |
| Publish dataset + data card | `data/processed/paddy_district_season.csv` + `DATA_CARD.md`, uploaded to Kaggle and Hugging Face |
| Complex model, simple baselines | Stacking and voting ensembles of LightGBM / CatBoost / XGBoost / Random Forest; naive, Linear Regression and Decision Tree baselines |
| Tuning documented | Optuna with expanding-window, year-based cross-validation; search spaces and best parameters saved |
| Suitable metrics vs baseline | RMSE, MAE, MAPE, R² on a time-based validation and test split |
| Application | Streamlit app: inputs, then predicted yield, estimated production, history chart, SHAP explanation, what-if |
| Public deployment | Streamlit Community Cloud (Hugging Face Spaces as a backup) |
| GitHub repo | This repo: code, requirements, README, regular small commits |

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | Project setup | done |
| 1 | DCS paddy statistics: download, parse, harmonise, validate | done |
| 2 | NASA POWER monthly weather, aggregated per district and season | done |
| 3 | Merge, feature engineering, data card, Kaggle / HF metadata, tests | done |
| 4 | EDA notebook | done |
| 5 | Baselines (naive, Linear Regression, Decision Tree) | done |
| 6 | Optuna tuning, stacking and voting ensembles, final model | done |
| 7 | SHAP global and local explanations | done |
| 8 | Streamlit app + tests | done |
| 9 | Deployment preparation | todo |
| 10 | README, report and slides outlines, source ZIP script | todo |

## Rules followed throughout

- Time-based splits only. Post-harvest columns (harvested extent, production) are never features.
- No fabricated or simulated data: if a source is missing, the gap stays as missing.
- Fixed random seed (42), one command per stage, ruff and pytest before each commit.
- Small commits with clear messages, pushed after each phase.
