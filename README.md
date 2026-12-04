# Sri Lanka Daily Food Price Forecaster

**CM3720 Machine Learning — Final Assignment (individual)**

> **Status: work in progress.** Planning and research are done; data collection is next.
> See [docs/PLAN.md](docs/PLAN.md) for the full plan and task list.

## Problem

Food prices in Sri Lanka, vegetables especially, can change sharply from one week to the next with weather, harvests
and supply. Households, farmers, traders and small food businesses all have to plan around these changes. This project
forecasts the price of a food commodity at a given market a few days ahead, and shows how confident the forecast is
and what drives it.

## Data

The dataset is collected from the **Central Bank of Sri Lanka (CBSL) Daily Price Reports**, published as a PDF on each
working day. They list wholesale and retail prices of rice, vegetables, other staples, fish and fruit at markets such as
Pettah and Dambulla. Scripts download the reports and extract the tables into a tidy CSV. Details are in
[docs/data_source_notes.md](docs/data_source_notes.md).

## Approach

- **Model**: gradient-boosted tree ensembles (LightGBM, CatBoost), tuned with Optuna. Compared against naive
  persistence, seasonal naive and Linear/Ridge regression baselines.
- **Validation**: chronological train / validation / test split; the test year is used once.
- **Metrics**: MAE, RMSE, MAPE, MASE and R², with prediction intervals and SHAP explanations.
- **App**: Streamlit, deployed on Hugging Face Spaces.

How the project follows the course material: [docs/course_notes.md](docs/course_notes.md).

## Links

| Item | Link |
|---|---|
| Dataset (Hugging Face) | *to be added* |
| Deployed app (Hugging Face Space) | *to be added* |
| Report | *to be added* |

## Repository layout (planned)

```
scripts/   01_download_reports.py, 02_parse_reports.py
src/       feature engineering, training, evaluation
app/       Streamlit application
data/      processed/ (published CSV); raw/ PDFs are not committed
models/    trained model files + metadata
docs/      plan, notes, data card, report, slides
```

Setup and run instructions will be added with the code.

## Acknowledgements

Price data: Central Bank of Sri Lanka, Daily Price Reports (https://www.cbsl.gov.lk).
