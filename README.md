# PaddyCast LK

**Explainable district-level paddy yield prediction for Sri Lanka using a stacked ensemble**
CM3720 Machine Learning: individual final assignment.

> **Status: work in progress.** The project skeleton is in place; the data pipeline is being built.
> The plan is in [docs/PLAN.md](docs/PLAN.md), and every design decision and its reason is in
> [docs/DECISIONS.md](docs/DECISIONS.md).

PaddyCast LK predicts the **average paddy yield (kg per hectare)** of each Sri Lankan district for a Maha or Yala season.
It uses the season's weather, the district's irrigation mix and sown extent, and its past yields. Rice is the staple
food, so an early estimate of the harvest helps with food-security and import planning.

## Repository layout

```
src/config.py        districts, coordinates, agro-zones, season windows, paths
src/data/            download + parse DCS paddy tables, NASA POWER weather, build + validate the dataset
src/models/          baselines, Optuna tuning, stacking / voting ensembles, training, evaluation
src/explain/         SHAP analysis
app/                 Streamlit app
data/raw/            downloaded source files (small, kept for provenance)
data/interim/        parsed per-source tables
data/processed/      final published dataset
models/              trained model + metadata
notebooks/           EDA and model comparison
reports/             figures, report and slides outlines
tests/               pytest checks
```

Setup and run instructions, results and links will be added as each phase is finished.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data: see DATA_CARD.md (to be added) for source terms and attribution.
