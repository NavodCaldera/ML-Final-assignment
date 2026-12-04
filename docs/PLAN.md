# Project Plan — Sri Lanka Daily Food Price Forecaster

CM3720 Machine Learning, individual final assignment. Deadline: **6 December 2026**.

## 1. Goal

Collect a Sri Lankan dataset of daily food prices from the Central Bank of Sri Lanka (CBSL) Daily Price Reports. Train an
ensemble model that forecasts a commodity's price at a market a few days ahead, and deploy it as a public web app.

The brief's requirements and how this project meets them:

| Requirement (brief §) | How this project meets it |
|---|---|
| 2.1 Local Sri Lankan dataset | Daily wholesale/retail food prices collected from CBSL Daily Price Reports |
| 2.2 Publish dataset + data card | CSV + `DATA_CARD.md` in this repo, mirrored on Hugging Face Datasets |
| 2.3 Complex model + baseline | LightGBM / CatBoost (+ voting ensemble); baselines: naive persistence, seasonal naive, Linear/Ridge |
| 2.4 ML application | Streamlit app: choose commodity, market, horizon → forecast, interval, explanation |
| 2.5 Deployment (minimum) | Hugging Face Space (Docker SDK), public URL |
| 2.6 GitHub repo | This repo: code, `requirements.txt`, README, regular commits |
| 3 Deliverables | Report (PDF), source ZIP, 5-minute slides (PDF), all links in report + README |

## 2. Data pipeline

1. **`scripts/01_download_reports.py`**: walks working days from 2018 to the present and tries the known URL patterns
   (see `docs/data_source_notes.md`). It is resumable, waits 1 s between requests, sends a browser User-Agent, saves
   PDFs to `data/raw/pdf/` (gitignored), and writes `data/raw/manifest.csv` (date, url, HTTP status, bytes, sha256).
2. **`scripts/02_parse_reports.py`**: extracts the tables (pdftotext / pdfplumber), using one parser per layout period,
   detected from the header text. It checks its output with asserts and logs parse coverage.
3. **Output**: `data/processed/cbsl_daily_food_prices.csv`, a long-format table with one row per date × commodity ×
   market × price type.

   | column | type | description |
   |---|---|---|
   | date | date | report date |
   | category | str | rice / vegetables / other / fish / fruit |
   | commodity | str | e.g. beans, carrot, big onion |
   | unit | str | e.g. Rs/kg |
   | market | str | e.g. Pettah, Dambulla |
   | price_type | str | wholesale / retail |
   | price_lkr | float | price in Sri Lankan rupees |

4. **`DATA_CARD.md`**: source, number of records, columns, collection method, known limitations. The dataset is published
   in this repo and on Hugging Face Datasets.

## 3. Modelling

- **Task**: for each commodity × market × price_type series, forecast the price *h* trading days ahead, with
  h ∈ {1, 7}. A single global model uses the horizon as a feature.
- **Target**: log-return log(p_{t+h}) − log(p_t), so series with different price levels are comparable. Forecasts are
  converted back to Rs/kg for the metrics.
- **Features**: price lags (1, 2, 3, 5, 7, 14, 28), rolling mean/std/min/max (7/14/28), calendar (weekday, month,
  week of year), Sri Lankan public and Poya holidays, cross-market spread (e.g. Dambulla vs Pettah), and commodity,
  market and price type as categoricals.
- **Validation** (chronological, no shuffling): train ≤ 2024, validation 2025 for tuning and early stopping, test 2026,
  used once.
- **Baselines**: naive persistence (p_{t+h} = p_t), seasonal naive (same weekday last week), Linear/Ridge regression on
  the same features.
- **Main models**: LightGBM and CatBoost; a voting ensemble of the two if time allows.
- **Tuning**: Optuna (TPE search) over expanding-window cross-validation on the training years.
- **Metrics**: MAE (Rs/kg), RMSE, MAPE, MASE (relative to naive), R², broken down by commodity and horizon. A paired
  test on errors checks model vs baseline.
- **Uncertainty**: split-conformal prediction intervals from validation residuals.
- **Explainability**: SHAP TreeExplainer, with a beeswarm (global) and a waterfall (single forecast).

## 4. Application and deployment

- Streamlit app with three tabs:
  - **Forecast**: choose commodity, market, price type and horizon, then see the forecast, its prediction interval,
    a history chart and a SHAP explanation.
  - **Enter your own prices**: type recent prices, get a forecast.
  - **Model performance**: evaluation summary vs baselines.
- Deployed as a Hugging Face Space (Docker SDK, port 7860). Dependencies are pinned and the model files and processed
  CSV are bundled, so nothing is downloaded at runtime.

## 5. Report, slides, submission

- Report: Markdown → HTML → PDF with headless Microsoft Edge. Sections: problem, dataset, preprocessing, model
  selection and tuning, evaluation, app and deployment, limitations, future work, links.
- Slides: 16:9 HTML → PDF, built the same way, for a 5-minute talk with a live demo.
- Source ZIP of the repository.

## 6. Task list

| # | Task | Depends on | Status |
|---|---|---|---|
| 0 | Read brief, seniors' slides, labs; choose dataset | none | done |
| 1 | Repo setup, plan, research notes | 0 | done |
| 2 | Check PDF layout on sample reports (2018 / 2022 / 2026) | 1 | todo |
| 3 | Downloader script; full download (runs in the background) | 2 | todo |
| 4 | Parser, tidy CSV, data card | 2, 3 | todo |
| 5 | Publish dataset (GitHub + Hugging Face) | 4 | todo |
| 6 | Features, baselines, LightGBM/CatBoost, tuning, evaluation, SHAP | 4 | todo |
| 7 | Streamlit app | 6 | todo |
| 8 | Hugging Face Space deployment | 7 | todo |
| 9 | Report, slides, ZIP | 6, 8 | todo |

Work is committed in small steps with clear messages and pushed regularly.

## 7. Open items

- Hugging Face login, needed for the dataset and the Space: run `hf auth login` with a write token.
- Check CBSL's terms for reuse and attribution before publishing the compiled dataset.
- Confirm the PDF table layout and the URL naming periods on sample reports.

## 8. If time runs short (drop in this order)

1. Voting ensemble (keep LightGBM + CatBoost).
2. Optuna. Fall back to a small randomized search.
3. Multiple horizons. Keep h = 7 only.
4. Older years of data. Start from 2021.
